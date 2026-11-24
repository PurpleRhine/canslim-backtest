"""Backtest – ohne Claude, ohne Lookahead.

Ablauf je Handelstag t:
    1. Orders vom Vorabend am Tag t ausführen (SimBroker: Verkäufe zur Eröffnung, Limit-Käufe, Stops im
       Tagesverlauf – wie Alpaca).
    2. Nach Börsenschluss t (nur Daten <= t):
         - Marktzustand
         - an Screening-Tagen (Standard Mo + Do): Industriegruppen und Watchlist neu aufbauen
         - trading.manager.manage_day: DIESELBE Positionsverwaltung wie im Live-Betrieb (Fondsregeln
           A1–F2: Verkaufsregeln, Trimmen, Cash-Quote, Kill-Switch, Nachkäufe, Käufe, Tausch, Rückkauf)
Fundamentaldaten kommen über fundamentals_fn(symbol, as_of), die nur Werte mit filed <= as_of
liefern darf (siehe data/edgar.py).

Bekannte Grenzen (bitte im Kopf behalten):
    * Survivorship Bias: Das Ergebnis ist nur so gut wie das Universum. Enthält es keine delisteten
      Aktien, ist der Backtest zu optimistisch.
    * Indikatoren werden vorab berechnet; sie sind rollierend und damit kausal.
"""

from __future__ import annotations

import gc
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from canslim.backtest.simbroker import SimBroker
from canslim.config import P
from canslim.market.direction import compute_market_timeline, direction_indexes
from canslim.screen.groups import group_table
from canslim.screen.screener import FundamentalsFn, Prepared, screen_universe
from canslim.screen.technicals import add_indicators, rs_line, rs_ratings
from canslim.trading.manager import Portfolio, bear_signal_on, index_brake_on, manage_day
from canslim.trading.etf import etf_cfg, is_etf, manage_day_etf, watch_timings

log = logging.getLogger(__name__)


def eligible_symbols(stocks: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> set[str]:
    """Vorfilter: Aktien, die im Zeitraum an mindestens einem Tag Mindestpreis und Liquidität (Universums-
    filter, damals gehandelte Werte) erfüllen. Nur sie können je gescreent oder gekauft werden; Aktien, die
    nie handelbar waren, ändern also kein Ergebnis – das RS-Ranking läuft trotzdem über alle Aktien."""
    u, impl = P("canslim_params", "universe", default={}), P("implementation", "universe", default={})
    min_price = impl.get("min_price_usd") or min(u.get("min_price_nasdaq", 15), u.get("min_price_nyse", 20))
    min_dollar = impl.get("min_avg_dollar_volume", 5_000_000)
    min_shares = impl.get("min_avg_volume_shares", 300_000)
    out = set()
    lo = start - pd.Timedelta(days=90)
    for sym, b in stocks.items():
        w = b.loc[lo:end]
        if len(w) < 50:
            continue
        price = w["close_raw"] if "close_raw" in w else w["close"]
        shares = (w["volume_raw"] if "volume_raw" in w else w["volume"]).rolling(50, min_periods=50).mean()
        dollar = (w["close"] * w["volume"]).rolling(50, min_periods=50).mean()
        if bool(((price >= min_price) & (shares >= min_shares) & (dollar >= min_dollar)).any()):
            out.add(sym)
    return out


@dataclass
class BacktestConfig:
    start: pd.Timestamp
    end: pd.Timestamp
    initial_equity: float = 100_000.0
    screen_weekdays: tuple[int, ...] = (0, 3)    # Mo, Do
    # Slippage je Ausführung in Basispunkten aus implementation.portfolio.slippage_bps (Regelwerk §12);
    # beim Anlegen gelesen, damit `--set implementation.portfolio.slippage_bps=…` wirkt
    slippage_bps: float = field(default_factory=lambda: float(
        P("implementation", "portfolio", "slippage_bps", default=10.0)))
    index_symbols: tuple[str, ...] = ("SPY", "QQQ", "DIA")
    min_tier: tuple[str, ...] = ("A", "B")
    allow_missing_must: bool = False             # True nur für Demo-Läufe ohne Fundamentaldaten
    compact: bool = True                         # Indikatoren als float32 (halber Speicher bei langen Läufen)
    # Delisting (C12b): gehaltene Position am letzten Schlusskurs schließen (Grund DELIST), sobald ein Handelstag
    # ohne Kurs kommt und danach keine Kurse mehr folgen. Nur mit source: sharadar (Alpaca: bisheriges Verhalten,
    # die Position bliebe eingefroren zum letzten Kurs bewertet)
    close_delisted: bool = False
    # nur diese Symbole gelten als delistet (Sharadar TICKERS isdelisted == "Y"); None = jede endende Kursreihe
    delisted_symbols: frozenset | None = None


DELIST_REASON = "DELIST"


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    screens: dict[pd.Timestamp, pd.DataFrame] = field(default_factory=dict)
    market_states: pd.Series | None = None
    journal: list[dict] = field(default_factory=list)   # Ereignisse von manage_day je Tag (wie data/journal.jsonl)
    cash: pd.Series | None = None                        # Cash je Tag (Investitionsquote)
    positions: pd.Series | None = None                   # Anzahl Positionen je Tag
    universe: dict = field(default_factory=dict)         # Größen: Aktien gesamt / handelbar (Vorfilter)
    market_events: list[dict] = field(default_factory=list)  # FTD, Distribution Days, Korrekturen

    def stats(self) -> dict:
        eq = self.equity.dropna()
        if len(eq) < 2:
            return {}
        years = (eq.index[-1] - eq.index[0]).days / 365.25
        cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
        dd = (eq / eq.cummax() - 1).min()
        t = self.trades
        closed = t[t["exit_date"].notna()] if len(t) else t
        wins = closed[closed["return_pct"] > 0] if len(closed) else closed
        losses = closed[closed["return_pct"] <= 0] if len(closed) else closed
        return {
            "start": eq.index[0].date().isoformat(), "end": eq.index[-1].date().isoformat(),
            "final_equity": round(float(eq.iloc[-1]), 2),
            "total_return_pct": round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 2),
            "cagr_pct": round(cagr * 100, 2) if pd.notna(cagr) else None,
            "max_drawdown_pct": round(dd * 100, 2),
            "trades": int(len(closed)),
            "hit_rate_pct": round(len(wins) / len(closed) * 100, 1) if len(closed) else None,
            "avg_win_pct": round(wins["return_pct"].mean(), 2) if len(wins) else None,
            "avg_loss_pct": round(losses["return_pct"].mean(), 2) if len(losses) else None,
        }


# Was vom Screen eines Tages bis zum Bericht im Speicher bleibt (report.py, save_backtest, Diagnose). Alles andere
# (checks, should_*, warnings …) fällt sofort weg: bei ~940 Screens × ~350 Zeilen sonst > 1 GB Python-Dicts.
SCREEN_KEEP = ["symbol", "tier", "timing", "score", "rs_rating", "close", "pivot", "pct_from_pivot", "base_type",
               "base_weeks", "base_depth_pct", "breakout_today", "buy_candidate", "group", "group_rank", "group_count",
               "must_failed", "must_missing", "fund_metrics"]
FUND_KEYS = ("eps_q_growth_last", "sales_q_growth_last", "roe_pct", "a01_path", "a05_path")


def rss_gb() -> float | None:
    """Aktueller Arbeitsspeicher des Prozesses in GB (Linux), sonst None."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, ValueError, IndexError):
        return None


def _release_memory() -> None:
    gc.collect()
    try:                                       # glibc gibt freie Blöcke sonst nicht ans System zurück
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _busy_units(units: list[str]) -> list[str]:
    out = []
    for u in units:
        try:
            st = subprocess.run(["systemctl", "is-active", u], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return []
        if st in ("active", "activating", "reloading"):    # oneshot-Dienste stehen während der Arbeit auf activating
            out.append(u)
    return out


def yield_to_live_jobs(poll_s: float = 30.0) -> None:
    """Pause, solange ein Live-Dienst läuft (Umgebungsvariable CANSLIM_YIELD_UNITS, z. B.
    "canslim-screen.service canslim-daily.service"). Der Server hat wenig RAM: Backtest und Live-Screen
    zusammen führten zum Speicherabbruch (oom-kill). Pausiert lagert der Backtest aus, ohne zu bremsen."""
    units = os.environ.get("CANSLIM_YIELD_UNITS", "").split()
    busy = _busy_units(units) if units else []
    if not busy:
        return
    t = time.time()
    _release_memory()
    log.info("Pause: %s läuft (Backtest belegt %.1f GB)", ", ".join(busy), rss_gb() or 0)
    while _busy_units(units):
        time.sleep(poll_s)
    log.info("Weiter nach %.0f min Pause", (time.time() - t) / 60)


def compact_screen(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    out = df[[c for c in SCREEN_KEEP if c in df]].copy()
    if "fund_metrics" in out:
        out["fund_metrics"] = out["fund_metrics"].map(
            lambda m: {k: m[k] for k in FUND_KEYS if k in m} if isinstance(m, dict) else {})
    return out


def run_backtest(bars: dict[str, pd.DataFrame], cfg: BacktestConfig,
                 fundamentals_fn: FundamentalsFn | None = None,
                 exchanges: dict[str, str] | None = None,
                 sic_map: dict[str, dict] | None = None,
                 direction_bars: dict[str, pd.DataFrame] | None = None) -> BacktestResult:
    """sic_map: Symbol -> {sic, name} für die Industriegruppen (G-02/G-05, A6); None -> G-Regeln nicht geprüft.
    direction_bars: fertige Index-Kurse für die Marktrichtung (wie direction_indexes, C14 market_source: alpaca);
    None -> wie bisher aus ``bars`` und ``exchanges``."""
    t0 = time.time()
    idx_syms = [s for s in cfg.index_symbols if s in bars]
    if not idx_syms:
        raise ValueError("Mindestens ein Index-Proxy (z. B. SPY) wird benötigt.")
    warmup = P("implementation", "market", "warmup_days", default=120)
    if len(bars[idx_syms[0]].loc[: cfg.start]) < warmup:
        log.warning("Weniger als %d Handelstage Index-Historie vor %s: Marktzustand startet in "
                    "'correction' und braucht erst einen FTD.", warmup, cfg.start.date())
    stocks = {s: b for s, b in bars.items() if s not in idx_syms}
    # M1/M2: wie live – S&P 500 und Nasdaq mit dem Börsenvolumen aus der Kursablage (ohne Börsen: ETF-Volumen)
    market = compute_market_timeline(direction_bars if direction_bars is not None
                                     else direction_indexes(bars, exchanges))
    closes = pd.DataFrame({s: b["close"] for s, b in stocks.items()})
    if cfg.compact:
        closes = closes.astype("float32")
    rs = rs_ratings(closes)                                   # RS über ALLE Aktien (wie live)
    if cfg.compact:
        rs = rs.astype("float32")                             # Werte 1–99: float32 reicht
    del closes
    elig = eligible_symbols(stocks, cfg.start, cfg.end)
    log.info("Backtest %s – %s: %d Aktien, davon %d im Zeitraum handelbar", cfg.start.date(), cfg.end.date(),
             len(stocks), len(elig))
    ind = {}
    for s in sorted(elig):
        i = add_indicators(stocks[s])
        ind[s] = i.astype({c: "float32" for c in i.columns if i[c].dtype == "float64"}) if cfg.compact else i
    if cfg.compact:
        # Die Indikator-Tabellen enthalten die Kursspalten schon: die Kurse der handelbaren Aktien auf dieselben
        # Daten zeigen lassen (pandas Copy-on-Write, keine Kopie) statt sie doppelt im Speicher zu halten.
        # Ändert bars des Aufrufers inhaltsgleich (Bericht liest dieselben Werte).
        for s in elig:
            cols = [c for c in stocks[s].columns if c in ind[s].columns]
            if len(cols) == len(stocks[s].columns) and all(stocks[s][c].dtype == ind[s][c].dtype for c in cols):
                stocks[s] = bars[s] = ind[s][cols]
        _release_memory()
    ref_close = bars[idx_syms[0]]["close"]
    rsl = {s: rs_line(stocks[s]["close"], ref_close) for s in elig}
    prep = Prepared(ind, exchanges)            # Universum je Tag, Wochen: einmal statt je Screen
    log.info("Indikatoren fertig nach %.0f s · RAM %.1f GB", time.time() - t0, rss_gb() or 0)

    dates = bars[idx_syms[0]].loc[cfg.start : cfg.end].index
    brake = index_brake_on(ref_close.astype("float64"))      # V12: nur wirksam, wenn der Schalter an ist
    bear = bear_signal_on(ref_close.astype("float64"))       # C6: nur wirksam mit exit.bear_stop_pct
    etf, last_rebalance = is_etf(), None
    n_screens = sum(d.weekday() in cfg.screen_weekdays for d in dates)
    sim = SimBroker(cfg.initial_equity, cfg.slippage_bps)
    pf = Portfolio()
    watch = pd.DataFrame()
    group_of: dict[str, str] = {}
    equity_curve, cash_curve, pos_curve, screens, journal = {}, {}, {}, {}, []
    t_loop, done = time.time(), 0
    # Einzelentscheidungen stehen im Journal des Ergebnisses; im Log nur Fortschritt (sonst Millionen Zeilen)
    mlog = logging.getLogger("canslim.trading.manager")
    old_level = mlog.level
    mlog.setLevel(logging.WARNING)

    def bar(sym: str, d: pd.Timestamp):
        b = ind.get(sym)
        return b.loc[d] if b is not None and d in b.index else None

    for d in dates:
        sim.open_day(d, lambda s: bar(s, d))                              # Orders vom Vorabend
        if cfg.close_delisted:
            for s in [s for s in sim.held if s in ind and len(ind[s]) and ind[s].index[-1] < d
                      and (cfg.delisted_symbols is None or s in cfg.delisted_symbols)]:
                sim.force_close(s, d, float(ind[s]["close"].iloc[-1]), DELIST_REASON)
                pf.pending_sells[s] = DELIST_REASON                       # Grund im Journal (reconcile)
        sim.mark({s: float(ind[s].at[d, "close"]) for s in sim.held if s in ind and d in ind[s].index})
        equity_curve[d], cash_curve[d], pos_curve[d] = sim.equity(), sim.cash(), len(sim.held)
        state = market.state_on(d).value

        if d.weekday() in cfg.screen_weekdays:
            yield_to_live_jobs()
            groups = group_table(d, ind, sic_map, exchanges, prepared=prep) if sic_map else None
            res = screen_universe(d, ind, rs, state, fundamentals_fn, rsl, exchanges,
                                  allow_missing_must=cfg.allow_missing_must, groups=groups, prepared=prep)
            screens[d] = compact_screen(res)
            if groups is not None:
                group_of = dict(groups.members)
            watch = res if res.empty else res[res["tier"].isin(cfg.min_tier) & res["timing"].isin(
                watch_timings()) & res["pivot"].notna()]
            done += 1
            if done % 25 == 0 or done == n_screens:
                el = time.time() - t_loop
                log.info("Screen %d/%d (%s) · Equity %.0f · %.0f min vergangen, noch ~%.0f min · RAM %.1f GB", done,
                         n_screens, d.date(), equity_curve[d], el / 60, el / done * (n_screens - done) / 60,
                         rss_gb() or 0)

        syms = set(sim.held) | set(pf.positions) | set(pf.pending_buys) | set(pf.exits) | set(pf.swap_buys)
        if not watch.empty:
            syms |= set(watch["symbol"])
        daily = {s: ind[s].loc[:d] for s in syms if s in ind}
        rs_today = rs.loc[d] if d in rs.index else None
        if etf:                                   # Strategie Mini-ETF (§12.2): wöchentlicher Termin
            week = d.isocalendar()[:2]
            rebalance = (d.weekday() in cfg.screen_weekdays and week != last_rebalance
                         and d.weekday() >= int(etf_cfg().get("rebalance_weekday", 0)))
            if rebalance:
                last_rebalance = week
            events = manage_day_etf(pf, sim, daily, watch, d, ref_close, group_of, rebalance=rebalance,
                                    index_brake=bool(brake.get(d, False)))
        else:
            events = manage_day(pf, sim, state, daily, watch, d, rs_today, group_of, weekly_fn=prep.weekly_upto,
                                index_brake=bool(brake.get(d, False)), bear_signal=bool(bear.get(d, False)))
        if events:
            journal.append({"date": d, "events": events})

    mlog.setLevel(old_level)
    trades = sim.trades + sim.open_trades(dates[-1])
    log.info("Backtest fertig nach %.0f min", (time.time() - t0) / 60)
    return BacktestResult(pd.Series(equity_curve, name="equity"), pd.DataFrame(trades), screens,
                          market.states.loc[cfg.start : cfg.end], journal,
                          pd.Series(cash_curve, name="cash"), pd.Series(pos_curve, name="positions"),
                          {"stocks": len(stocks), "eligible": len(elig)},
                          [e for e in market.events if cfg.start <= e["date"] <= cfg.end])

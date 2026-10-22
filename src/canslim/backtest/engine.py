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

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from canslim.backtest.simbroker import SimBroker
from canslim.config import P
from canslim.market.direction import compute_market_timeline, direction_indexes
from canslim.screen.groups import group_table
from canslim.screen.screener import FundamentalsFn, screen_universe
from canslim.screen.technicals import add_indicators, rs_line, rs_ratings
from canslim.trading.manager import Portfolio, manage_day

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
    slippage_bps: float = 10.0
    index_symbols: tuple[str, ...] = ("SPY", "QQQ", "DIA")
    min_tier: tuple[str, ...] = ("A", "B")
    allow_missing_must: bool = False             # True nur für Demo-Läufe ohne Fundamentaldaten
    compact: bool = True                         # Indikatoren als float32 (halber Speicher bei langen Läufen)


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


def run_backtest(bars: dict[str, pd.DataFrame], cfg: BacktestConfig,
                 fundamentals_fn: FundamentalsFn | None = None,
                 exchanges: dict[str, str] | None = None,
                 sic_map: dict[str, dict] | None = None) -> BacktestResult:
    """sic_map: Symbol -> {sic, name} für die Industriegruppen (G-02/G-05, A6); None -> G-Regeln nicht geprüft."""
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
    market = compute_market_timeline(direction_indexes(bars, exchanges))
    closes = pd.DataFrame({s: b["close"] for s, b in stocks.items()})
    if cfg.compact:
        closes = closes.astype("float32")
    rs = rs_ratings(closes)                                   # RS über ALLE Aktien (wie live)
    del closes
    elig = eligible_symbols(stocks, cfg.start, cfg.end)
    log.info("Backtest %s – %s: %d Aktien, davon %d im Zeitraum handelbar", cfg.start.date(), cfg.end.date(),
             len(stocks), len(elig))
    ind = {}
    for s in sorted(elig):
        i = add_indicators(stocks[s])
        ind[s] = i.astype({c: "float32" for c in i.columns if i[c].dtype == "float64"}) if cfg.compact else i
    ref_close = bars[idx_syms[0]]["close"]
    rsl = {s: rs_line(stocks[s]["close"], ref_close) for s in elig}
    log.info("Indikatoren fertig nach %.0f s", time.time() - t0)

    dates = bars[idx_syms[0]].loc[cfg.start : cfg.end].index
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
        sim.mark({s: float(ind[s].at[d, "close"]) for s in sim.held if s in ind and d in ind[s].index})
        equity_curve[d], cash_curve[d], pos_curve[d] = sim.equity(), sim.cash(), len(sim.held)
        state = market.state_on(d).value

        if d.weekday() in cfg.screen_weekdays:
            groups = group_table(d, ind, sic_map, exchanges) if sic_map else None
            res = screen_universe(d, ind, rs, state, fundamentals_fn, rsl, exchanges,
                                  allow_missing_must=cfg.allow_missing_must, groups=groups)
            screens[d] = res
            if groups is not None:
                group_of = dict(groups.members)
            watch = res if res.empty else res[res["tier"].isin(cfg.min_tier) & res["timing"].isin(
                ["near_pivot", "building"]) & res["pivot"].notna()]
            done += 1
            if done % 25 == 0 or done == n_screens:
                el = time.time() - t_loop
                log.info("Screen %d/%d (%s) · Equity %.0f · %.0f min vergangen, noch ~%.0f min", done, n_screens,
                         d.date(), equity_curve[d], el / 60, el / done * (n_screens - done) / 60)

        syms = set(sim.held) | set(pf.positions) | set(pf.pending_buys) | set(pf.exits) | set(pf.swap_buys)
        if not watch.empty:
            syms |= set(watch["symbol"])
        daily = {s: ind[s].loc[:d] for s in syms if s in ind}
        rs_today = rs.loc[d] if d in rs.index else None
        events = manage_day(pf, sim, state, daily, watch, d, rs_today, group_of)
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

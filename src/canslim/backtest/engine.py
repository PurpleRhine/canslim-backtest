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
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from canslim.backtest.simbroker import SimBroker
from canslim.config import P
from canslim.market.direction import compute_market_timeline
from canslim.screen.groups import group_table
from canslim.screen.screener import FundamentalsFn, screen_universe
from canslim.screen.technicals import add_indicators, rs_line, rs_ratings
from canslim.trading.manager import Portfolio, manage_day

log = logging.getLogger(__name__)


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


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    screens: dict[pd.Timestamp, pd.DataFrame] = field(default_factory=dict)
    market_states: pd.Series | None = None
    journal: list[dict] = field(default_factory=list)   # Ereignisse von manage_day je Tag (wie data/journal.jsonl)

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
    idx_syms = [s for s in cfg.index_symbols if s in bars]
    if not idx_syms:
        raise ValueError("Mindestens ein Index-Proxy (z. B. SPY) wird benötigt.")
    warmup = P("implementation", "market", "warmup_days", default=120)
    if len(bars[idx_syms[0]].loc[: cfg.start]) < warmup:
        log.warning("Weniger als %d Handelstage Index-Historie vor %s: Marktzustand startet in "
                    "'correction' und braucht erst einen FTD.", warmup, cfg.start.date())
    stocks = {s: b for s, b in bars.items() if s not in idx_syms}
    market = compute_market_timeline({s: bars[s] for s in idx_syms})
    ind = {s: add_indicators(b) for s, b in stocks.items()}
    closes = pd.DataFrame({s: b["close"] for s, b in stocks.items()})
    rs = rs_ratings(closes)
    ref_close = bars[idx_syms[0]]["close"]
    rsl = {s: rs_line(b["close"], ref_close) for s, b in stocks.items()}

    dates = bars[idx_syms[0]].loc[cfg.start : cfg.end].index
    sim = SimBroker(cfg.initial_equity, cfg.slippage_bps)
    pf = Portfolio()
    watch = pd.DataFrame()
    group_of: dict[str, str] = {}
    equity_curve, screens, journal = {}, {}, []

    def bar(sym: str, d: pd.Timestamp):
        b = stocks.get(sym)
        return b.loc[d] if b is not None and d in b.index else None

    for d in dates:
        sim.open_day(d, lambda s: bar(s, d))                              # Orders vom Vorabend
        sim.mark({s: float(stocks[s].at[d, "close"]) for s in sim.held if d in stocks[s].index})
        equity_curve[d] = sim.equity()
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

        syms = set(sim.held) | set(pf.positions) | set(pf.pending_buys) | set(pf.exits) | set(pf.swap_buys)
        if not watch.empty:
            syms |= set(watch["symbol"])
        daily = {s: ind[s].loc[:d] for s in syms if s in ind}
        rs_today = rs.loc[d] if d in rs.index else None
        events = manage_day(pf, sim, state, daily, watch, d, rs_today, group_of)
        if events:
            journal.append({"date": d, "events": events})

    trades = sim.trades + sim.open_trades(dates[-1])
    return BacktestResult(pd.Series(equity_curve, name="equity"), pd.DataFrame(trades), screens,
                          market.states.loc[cfg.start : cfg.end], journal)

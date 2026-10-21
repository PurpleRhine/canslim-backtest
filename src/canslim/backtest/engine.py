"""Backtest – ohne Claude, ohne Lookahead.

Ablauf je Handelstag t:
    1. Offene Orders von t-1 zum Eröffnungskurs von t ausführen (+ Slippage).
    2. Intraday-Stops: Tief <= Stop -> Ausführung zu min(Open, Stop).
    3. Nach Börsenschluss t (nur Daten <= t):
         - Marktzustand
         - an Screening-Tagen (Standard Mo + Do): Watchlist neu aufbauen
         - Watchlist: Breakout heute? -> Kauforder für t+1 (nur im confirmed_uptrend, BUY-01)
         - Positionen: Exit-Signale -> Verkaufsorder für t+1; Pyramiding (nur im confirmed_uptrend)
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

from canslim.config import P
from canslim.market.direction import compute_market_timeline
from canslim.screen import bases as B
from canslim.screen.groups import group_table
from canslim.screen.screener import FundamentalsFn, screen_universe
from canslim.screen.technicals import add_indicators, rs_line, rs_ratings, weekly
from canslim.trading.risk import (PYRAMID_TRANCHES, Position, evaluate_exit, initial_stop,
                                  max_positions, pyramid_signal)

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
    """sic_map: Symbol -> {sic, name} für die Industriegruppen (G-02/G-05); None -> G-Regeln nicht geprüft."""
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
    cash, slip = cfg.initial_equity, cfg.slippage_bps / 10_000
    positions: dict[str, Position] = {}
    pending: list[dict] = []
    watch: dict[str, float] = {}       # symbol -> pivot
    trades: list[dict] = []
    open_trade: dict[str, dict] = {}
    equity_curve, screens = {}, {}

    def px(sym, d, col):
        b = stocks[sym]
        return float(b.at[d, col]) if d in b.index else np.nan

    for d in dates:
        # ---------- 1. Orders vom Vortag zum Open
        for o in pending:
            sym, op = o["symbol"], px(o["symbol"], d, "open")
            if np.isnan(op):
                continue
            if o["side"] == "buy":
                if o.get("max_price") and op > o["max_price"]:
                    continue  # Gap zu weit über Pivot -> nicht chasen (BUY-04)
                fill = op * (1 + slip)
                qty = np.floor(min(o["value"], cash) / fill)
                if qty <= 0:
                    continue
                cash -= qty * fill
                if sym in positions:
                    p = positions[sym]
                    p.entry_price = (p.entry_price * p.shares + fill * qty) / (p.shares + qty)
                    p.shares += qty
                    p.adds += 1
                else:
                    positions[sym] = Position(sym, d, fill, qty, pivot=o.get("pivot"),
                                              stop=initial_stop(fill))
                    open_trade[sym] = {"symbol": sym, "entry_date": d, "first_fill": fill, "reason_in": o["reason"]}
            else:
                p = positions.pop(sym, None)
                if p:
                    fill = op * (1 - slip)
                    cash += p.shares * fill
                    trades.append({**open_trade.pop(sym), "exit_date": d, "avg_entry": p.entry_price,
                                   "exit_price": fill, "shares": p.shares, "reason_out": o["reason"],
                                   "return_pct": (fill / p.entry_price - 1) * 100})
        pending = []

        # ---------- 2. Intraday-Stops
        for sym in list(positions):
            p, lo, op = positions[sym], px(sym, d, "low"), px(sym, d, "open")
            if not np.isnan(lo) and p.stop and lo <= p.stop:
                fill = min(op, p.stop) * (1 - slip)
                cash += p.shares * fill
                positions.pop(sym)
                trades.append({**open_trade.pop(sym), "exit_date": d, "avg_entry": p.entry_price,
                               "exit_price": fill, "shares": p.shares, "reason_out": "LOSS-01_stop_intraday",
                               "return_pct": (fill / p.entry_price - 1) * 100})

        # ---------- 3. Nach Schluss
        state = market.state_on(d).value
        confirmed = state == "confirmed_uptrend"
        equity = cash + sum(p.shares * px(s, d, "close") for s, p in positions.items()
                            if not np.isnan(px(s, d, "close")))
        equity_curve[d] = equity

        if d.weekday() in cfg.screen_weekdays:
            groups = group_table(d, ind, sic_map, exchanges) if sic_map else None
            res = screen_universe(d, ind, rs, state, fundamentals_fn, rsl, exchanges,
                                  allow_missing_must=cfg.allow_missing_must, groups=groups)
            screens[d] = res
            watch = {} if res.empty else {
                r.symbol: r.pivot for r in res.itertuples()
                if r.tier in cfg.min_tier and r.timing in ("near_pivot", "building") and r.pivot}

        n_max = max_positions(equity)
        if confirmed:                                       # BUY-01, M-06
            for sym, pivot in watch.items():
                if sym in positions or len(positions) + sum(o["side"] == "buy" for o in pending) >= n_max:
                    continue
                day = ind[sym].loc[:d]
                if len(day) and day.index[-1] == d and B.breakout_signal(day, pivot):
                    pending.append({"symbol": sym, "side": "buy", "value": equity / n_max * PYRAMID_TRANCHES[0],
                                    "pivot": pivot, "max_price": pivot * 1.05, "reason": "breakout"})

        for sym, p in positions.items():
            day = ind[sym].loc[:d]
            if not len(day) or day.index[-1] != d:
                continue
            rs_val = rs.at[d, sym] if d in rs.index and sym in rs.columns else None
            reason, _ = evaluate_exit(p, day, weekly(day[["open", "high", "low", "close", "volume"]]), state, rs_val)
            if reason:
                pending.append({"symbol": sym, "side": "sell", "reason": reason})
            elif confirmed and pyramid_signal(p, float(day["close"].iloc[-1])):
                tranche = PYRAMID_TRANCHES[min(p.adds + 1, len(PYRAMID_TRANCHES) - 1)]
                pending.append({"symbol": sym, "side": "buy", "value": equity / n_max * tranche,
                                "pivot": p.pivot, "max_price": (p.pivot or p.entry_price) * 1.05,
                                "reason": f"pyramid_{p.adds + 1}"})

    # offene Positionen zum Schluss bewerten (nicht verkaufen)
    for sym, p in positions.items():
        last = stocks[sym].loc[: dates[-1], "close"].iloc[-1]
        trades.append({**open_trade[sym], "exit_date": None, "avg_entry": p.entry_price, "exit_price": last,
                       "shares": p.shares, "reason_out": "open", "return_pct": (last / p.entry_price - 1) * 100})
    return BacktestResult(pd.Series(equity_curve, name="equity"), pd.DataFrame(trades), screens,
                          market.states.loc[cfg.start : cfg.end])

"""Tägliche Positionsverwaltung nach Börsenschluss (Regelwerk §6, §7, §10).

Ablauf von manage_day():
    1. Abgleich mit dem Broker: ausgeführte Käufe übernehmen, verschwundene Positionen (Stop
       ausgelöst, Verkauf ausgeführt) schließen, nicht ausgeführte Kauforders verfallen lassen.
    2. Je Position: evaluate_exit() mit dem Marktzustand -> Verkauf, sonst Stop-Order setzen bzw.
       anheben (LOSS-01, LOSS-03, LOSS-10) und ggf. nachkaufen (BUY-07).
    3. Neue Käufe nur im confirmed_uptrend (BUY-01): Breakout aus der Watchlist des letzten Screens,
       Limit = Pivot + 5 % (BUY-04), freie Plätze nach PF-01.
Orders gehen nach Börsenschluss raus und werden zur nächsten Eröffnung ausgeführt.
Der Zustand liegt in data/portfolio.json (store.load_portfolio / save_portfolio).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import pandas as pd

from canslim.config import P
from canslim.screen.bases import breakout_signal
from canslim.screen.technicals import weekly
from canslim.trading.broker import Broker
from canslim.trading.risk import (PYRAMID_TRANCHES, Position, evaluate_exit, initial_stop, max_positions,
                                  pyramid_signal)

log = logging.getLogger(__name__)


@dataclass
class Portfolio:
    positions: dict[str, Position] = field(default_factory=dict)
    pending_buys: dict[str, dict] = field(default_factory=dict)   # Symbol -> {qty, pivot, date, reason}


def _event(events: list[dict], kind: str, symbol: str, **kw) -> None:
    events.append({"type": kind, "symbol": symbol, **kw})
    log.info("%s %s %s", kind, symbol, kw)


def reconcile(pf: Portfolio, held: dict[str, dict], today: pd.Timestamp, events: list[dict]) -> None:
    """Gleicht den gespeicherten Zustand mit den Positionen beim Broker ab."""
    for sym, h in held.items():
        pos = pf.positions.get(sym)
        if pos is None:
            pending = pf.pending_buys.pop(sym, None)
            if pending:   # Kauforder vom Vortag ausgeführt
                entry_date = pd.Timestamp(pending["date"]) + pd.offsets.BDay(1)
                pos = Position(sym, entry_date, h["avg_entry_price"], h["qty"], pivot=pending.get("pivot"))
                _event(events, "buy_filled", sym, qty=h["qty"], price=h["avg_entry_price"])
            else:         # von Hand gekauft: übernehmen, Regeln gelten ab heute
                pos = Position(sym, today, h["avg_entry_price"], h["qty"])
                pos.notes.append(f"{today.date()}: extern eröffnete Position übernommen")
                _event(events, "position_adopted", sym, qty=h["qty"], price=h["avg_entry_price"])
            pos.stop = initial_stop(pos.entry_price)   # LOSS-01/07: Stop ab Einstand
            pf.positions[sym] = pos
        elif abs(h["qty"] - pos.shares) > 1e-9:
            if h["qty"] > pos.shares:
                pos.adds += 1
                pf.pending_buys.pop(sym, None)
                _event(events, "add_filled", sym, qty=h["qty"] - pos.shares)
            pos.shares, pos.entry_price = h["qty"], h["avg_entry_price"]
            pos.stop_sent = None                       # Stop muss die neue Stückzahl abdecken
    for sym in [s for s in pf.positions if s not in held]:
        pos = pf.positions.pop(sym)
        _event(events, "position_closed", sym, entry=pos.entry_price, since=pos.entry_date.date().isoformat())
    for sym in [s for s, o in pf.pending_buys.items() if pd.Timestamp(o["date"]) < today]:
        pf.pending_buys.pop(sym)                       # DAY-Limit-Order nicht ausgeführt -> verfallen
        _event(events, "buy_expired", sym)


def manage_day(pf: Portfolio, broker: Broker, market_state: str, daily: dict[str, pd.DataFrame],
               watchlist: pd.DataFrame | None, today: pd.Timestamp,
               rs_ratings: dict[str, float] | None = None) -> list[dict]:
    """daily: Indikator-DataFrames (technicals.add_indicators) bis einschließlich heute.
    watchlist: letzter Screen (Spalten symbol, tier, timing, pivot).
    rs_ratings: RS Rating je Symbol aus dem letzten Screen (WEAK-06); None -> nicht geprüft."""
    rs_ratings = rs_ratings or {}
    events: list[dict] = []
    reconcile(pf, broker.positions(), today, events)
    equity, cash = broker.equity(), broker.cash()
    n_max = max_positions(equity)
    confirmed = market_state == "confirmed_uptrend"
    chase = P("canslim_params", "entry", "max_chase_above_pivot_pct", default=5) / 100

    # --- 2. bestehende Positionen
    for sym in list(pf.positions):
        pos, ind = pf.positions[sym], daily.get(sym)
        if ind is None or ind.empty or ind.index[-1] != today:
            _event(events, "no_data", sym)
            continue
        reason, warnings = evaluate_exit(pos, ind, weekly(ind[["open", "high", "low", "close", "volume"]]),
                                         market_state, rs_ratings.get(sym))
        for w in warnings:
            _event(events, "warning", sym, signal=w)
        if reason:
            broker.sell(sym, None, reason)
            _event(events, "sell", sym, reason=reason, close=float(ind["close"].iloc[-1]))
            continue
        if pos.stop is not None and pos.stop != pos.stop_sent:
            broker.set_stop(sym, pos.shares, pos.stop)
            _event(events, "stop_set", sym, stop=round(pos.stop, 2), previous=pos.stop_sent)
            pos.stop_sent = pos.stop
        close = float(ind["close"].iloc[-1])
        if confirmed and sym not in pf.pending_buys and pyramid_signal(pos, close):
            tranche = PYRAMID_TRANCHES[min(pos.adds + 1, len(PYRAMID_TRANCHES) - 1)]
            qty = math.floor(min(equity / n_max * tranche, cash) / close)
            if qty > 0:
                limit = (pos.pivot or pos.entry_price) * (1 + chase)
                broker.buy(sym, qty, f"pyramid_{pos.adds + 1}", limit_price=limit)
                pf.pending_buys[sym] = {"qty": qty, "pivot": pos.pivot, "date": today.date().isoformat(),
                                        "reason": f"pyramid_{pos.adds + 1}"}
                cash -= qty * close
                _event(events, "buy_order", sym, qty=qty, limit=round(limit, 2), reason=f"pyramid_{pos.adds + 1}")

    # --- 3. neue Käufe (BUY-01: nur im bestätigten Aufwärtstrend)
    if not confirmed or watchlist is None or watchlist.empty:
        return events
    cands = watchlist[watchlist["tier"].isin(["A", "B"]) & watchlist["timing"].isin(["near_pivot", "building"])]
    for row in cands.itertuples():
        if len(pf.positions) + len([s for s in pf.pending_buys if s not in pf.positions]) >= n_max:
            break                                       # PF-01/PF-02: feste Obergrenze
        sym, pivot, ind = row.symbol, row.pivot, daily.get(row.symbol)
        if sym in pf.positions or sym in pf.pending_buys or ind is None or ind.empty or ind.index[-1] != today:
            continue
        if not pd.notna(pivot) or not breakout_signal(ind, float(pivot)):
            continue
        close = float(ind["close"].iloc[-1])
        qty = math.floor(min(equity / n_max * PYRAMID_TRANCHES[0], cash) / close)
        if qty <= 0:
            _event(events, "skipped_no_cash", sym)
            continue
        limit = float(pivot) * (1 + chase)
        broker.buy(sym, qty, "breakout", limit_price=limit)
        pf.pending_buys[sym] = {"qty": qty, "pivot": float(pivot), "date": today.date().isoformat(),
                                "reason": "breakout"}
        cash -= qty * close
        _event(events, "buy_order", sym, qty=qty, limit=round(limit, 2), reason="breakout",
               planned_stop=round(initial_stop(min(close, limit)), 2))   # LOSS-07: Stop vor dem Kauf
    return events

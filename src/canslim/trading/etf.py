"""Strategie „Mini-ETF“ (implementation.strategy: etf, Regelwerk §12.2) – Alternative zur Fondsverwaltung in
manager.manage_day.

Idee: Aus den wöchentlichen Kaufempfehlungen (die obersten Aktien der Watchlist) entsteht ein breiteres Depot mit
festen Plätzen, gleich gewichtet beim Kauf. Es wird laufend erneuert, lässt große Gewinner aber laufen:

    täglich      ETF-01 Trailing Stop: Schluss mehr als 30 % unter dem höchsten Schluss seit Kauf -> raus
                 (gilt ab Kauf, also auch als Verlustgrenze −30 %). Bewusst auf Schlusskurs-Basis, nicht intraday.
    wöchentlich  (Rebalancing-Tag, Standard Montag)
                 ETF-02 Nachzügler: nach der Bewährungszeit (13 Wochen) mehr als 15 Punkte hinter dem SPY seit Kauf
                        -> raus. Vorher nicht: frühe Rücksetzer sind normal (v5: Tausch nach Verlust schadet).
                 Kauf: freie Plätze mit den obersten Watchlist-Aktien füllen (Rangfolge wie A4: Tier A vor B, dann
                       RS, dann Gruppenrang), höchstens n je Woche, je Gruppe höchstens m, nach einem Verkauf erst
                       nach einer Sperrfrist wieder. Größe = Konto / Plätze. Schalter: auch Aktien über der
                       Kaufzone (include_extended) und Market- statt Limit-Order (limit_above_close_pct: null).
                 Notbremse (V12, Schalter): keine Käufe, solange SPY unter fallender 200-Tage-Linie.
    nie          Gewinner trimmen oder nachkaufen (große Gewinner laufen lassen; v6: ohne Nachkäufe besser).

Orders wie manage_day: nach Börsenschluss, Ausführung zur nächsten Eröffnung (Verkäufe vor Käufen). Erlöse der
heutigen Verkäufe zählen für die Käufe mit (Verkauf und Kauf zur selben Eröffnung, beim Broker zuerst der Verkauf).
"""

from __future__ import annotations

import math

import pandas as pd

from canslim.config import P
from canslim.trading.broker import Broker
from canslim.trading.manager import Portfolio, _event, _num, _order, reconcile

TRAIL = "ETF-01_trailing"
LAGGARD = "ETF-02_laggard"


def etf_cfg() -> dict:
    return P("implementation", "etf", default={}) or {}


def is_etf() -> bool:
    return P("implementation", "strategy", default="canslim") == "etf"


def watch_timings() -> list[str]:
    """Timing-Zustände der Watchlist: Buch nahe Pivot / Basis im Aufbau; im Mini-ETF mit include_extended auch
    Aktien, die die Kaufzone übersprungen haben (> 5 % über dem Pivot) – sie fallen dann nicht heraus."""
    t = ["near_pivot", "building"]
    return t + ["extended"] if is_etf() and etf_cfg().get("include_extended", False) else t


def manage_day_etf(pf: Portfolio, broker: Broker, daily: dict[str, pd.DataFrame], watchlist: pd.DataFrame | None,
                   today: pd.Timestamp, index_close: pd.Series | None = None, groups: dict[str, str] | None = None,
                   rebalance: bool = False, index_brake: bool = False) -> list[dict]:
    """daily: Indikator-DataFrames bis heute (Spalte close genügt). watchlist: letzter Screen (symbol, tier, timing,
    rs_rating, group_rank, group). index_close: SPY-Schlusskurse (für ETF-02). rebalance: heute Wochen-Termin."""
    cfg = etf_cfg()
    groups = dict(groups or {})
    if watchlist is not None and not watchlist.empty and "group" in watchlist:
        groups.update({s: g for s, g in zip(watchlist["symbol"], watchlist["group"]) if isinstance(g, str)})
    events: list[dict] = []
    reconcile(pf, broker.positions(), today, events)
    equity, cash = broker.equity(), broker.cash()
    if equity <= 0:
        _event(events, "no_equity", "-")
        return events

    def close_of(sym: str) -> float | None:
        ind = daily.get(sym)
        if ind is None or ind.empty or ind.index[-1] != today:
            return None
        return float(ind["close"].iloc[-1])

    def spy_ret(since: pd.Timestamp) -> float | None:
        if index_close is None:
            return None
        s = index_close.loc[:today]
        before = s.loc[:since]
        if s.empty or before.empty:
            return None
        return (float(s.iloc[-1]) / float(before.iloc[-1]) - 1) * 100

    # --- täglich: Trailing Stop (ETF-01)
    trail = float(cfg.get("trailing_stop_pct", 30))
    proceeds = 0.0
    for sym in list(pf.positions):
        pos, close = pf.positions[sym], close_of(sym)
        if close is None:
            _event(events, "no_data", sym)
            continue
        since = daily[sym]["close"].loc[pos.entry_date:]                # höchster Schluss seit Kauf (auch nach Neustart)
        pos.max_close = max(pos.max_close or pos.entry_price, float(since.max()) if len(since) else close, close)
        drop = (1 - close / pos.max_close) * 100
        if drop >= trail and _order(events, sym, broker.sell, sym, None, TRAIL):
            pf.pending_sells[sym] = TRAIL
            proceeds += pos.shares * close
            _event(events, "sell", sym, reason=TRAIL, close=close, peak=round(pos.max_close, 2),
                   drop_pct=round(drop, 1), gain_pct=round((close / pos.entry_price - 1) * 100, 1), rule="ETF-01")
    if not rebalance:
        return events

    # --- wöchentlich: Nachzügler (ETF-02)
    probation = pd.Timedelta(weeks=int(cfg.get("probation_weeks", 13)))
    lag = cfg.get("laggard_vs_spy_pct", 15)
    for sym in list(pf.positions):
        pos, close = pf.positions[sym], close_of(sym)
        if lag is None or sym in pf.pending_sells or close is None or today - pos.entry_date < probation:
            continue
        gain, bench = (close / pos.entry_price - 1) * 100, spy_ret(pos.entry_date)
        if bench is not None and gain - bench < -float(lag) and _order(events, sym, broker.sell, sym, None, LAGGARD):
            pf.pending_sells[sym] = LAGGARD
            proceeds += pos.shares * close
            _event(events, "sell", sym, reason=LAGGARD, gain_pct=round(gain, 1), spy_pct=round(bench, 1),
                   rule="ETF-02")

    # --- wöchentlich: freie Plätze mit den obersten Watchlist-Aktien füllen
    if index_brake and P("implementation", "entry", "index_brake", default=False):
        if watchlist is not None and not watchlist.empty:
            _event(events, "buys_blocked", "-", rule="V12", note="SPY unter fallender 200-Tage-Linie")
        return events
    if watchlist is None or watchlist.empty:
        return events
    slots = int(cfg.get("positions", 15))
    held = [s for s in pf.positions if s not in pf.pending_sells] + [s for s in pf.pending_buys if s not in pf.positions]
    free = slots - len(held)
    if free <= 0:
        return events
    w = watchlist[watchlist["tier"].isin(["A", "B"]) & watchlist["timing"].isin(watch_timings())]
    ranked = sorted(w.to_dict("records"), key=lambda r: (r["tier"] != "A", -_num(r.get("rs_rating"), 0),
                                                        _num(r.get("group_rank"), 10_000)))
    top = ranked[: int(cfg.get("top_n", 10))]                     # nur die Kaufempfehlungen ganz oben
    cooldown = pd.Timedelta(weeks=int(cfg.get("reentry_cooldown_weeks", 4)))
    max_group = int(cfg.get("max_per_group", 3))
    lim_pct = cfg.get("limit_above_close_pct", 3)                 # None: Market-Order, kauft auch nach Kurslücke
    up = 1 + float(3 if lim_pct is None else lim_pct) / 100        # ohne Limit: Größe mit 3 % Reserve rechnen
    reserved = sum(o["qty"] * o.get("limit", 0) for o in pf.pending_buys.values())
    available = max(0.0, cash + proceeds * 0.98 - reserved)       # 2 % Puffer für Kurslücken zur Eröffnung
    target = equity / slots
    new = 0
    for row in top:
        if new >= min(free, int(cfg.get("max_new_per_week", 3))):
            break
        sym, close = row["symbol"], close_of(row["symbol"])
        if sym in pf.positions or sym in pf.pending_buys or close is None:
            continue
        ex = pf.exits.get(sym)
        if ex and today - pd.Timestamp(ex["date"]) < cooldown:
            continue
        g = groups.get(sym)
        in_group = sum(1 for s in held if g is not None
                       and (groups.get(s) or pf.pending_buys.get(s, {}).get("group")) == g)
        if g is not None and in_group >= max_group:
            _event(events, "skipped_group_limit", sym, group=g, rule="ETF")
            continue
        size = min(target, available)
        limit = close * up
        qty = math.floor(size / limit)
        if size < target * 0.5 or qty <= 0:
            _event(events, "skipped_no_cash", sym, cash=round(available, 2))
            break
        if _order(events, sym, broker.buy, sym, qty, "etf", limit_price=None if lim_pct is None else limit):
            pivot = row.get("pivot")
            pf.pending_buys[sym] = {"qty": qty, "pivot": float(pivot) if pd.notna(pivot) else None,
                                    "date": today.date().isoformat(), "reason": "etf", "limit": limit, "group": g}
            pf.exits.pop(sym, None)
            held.append(sym)
            available -= qty * limit
            new += 1
            _event(events, "buy_order", sym, qty=qty, limit=None if lim_pct is None else round(limit, 2),
                   reason="etf", rule="ETF", rank=ranked.index(row) + 1, timing=row.get("timing"),
                   pct_from_pivot=row.get("pct_from_pivot"), pct_of_equity=round(qty * limit / equity * 100, 1))
    return events

"""Tägliche Positionsverwaltung nach Börsenschluss – die Fondsregeln (Regelwerk §6, §7, §10, §12.1 „Portfolio“).

manage_day() arbeitet die Regeln in fester Reihenfolge ab (F1); alle Orders gehen nach Börsenschluss raus
und werden zur nächsten Eröffnung ausgeführt:
    1. Abgleich mit dem Broker: ausgeführte Käufe übernehmen, verschwundene Positionen schließen (Grund
       merken für E2), nicht ausgeführte Kauforders verfallen lassen.
    2. Kill-Switch (C3): Höchststand des Kontos nachführen; bei −25 % keine Käufe mehr bis `canslim resume`
       (oder automatisch, sobald der Markt nach einer Schwächephase wieder bestätigt ist – V6, Schalter).
    3. Je Position: Verkaufsregeln (evaluate_exit) -> Verkauf; sonst Trimmen über 60 % (B2) und
       Stop-Order setzen/anheben (LOSS-01, LOSS-03, LOSS-10).
    4. Cash-Quote in der Korrektur (D2, abschaltbar – V5): mindestens 25 % Cash, schwächste ungeschützte zuerst.
    5. Ab hier nur ohne Kill-Switch und in den erlaubten Marktzuständen (BUY-01: confirmed_uptrend; V2):
       Nachkäufe (A3, nicht über 30 %, B3), dann Käufe nach Rangfolge (A4): Tausch-Käufe vom Vortag (E1),
       Rückkäufe (E2), dann je nach implementation.entry.mode Breakouts der Watchlist (Buch) oder die
       Watchlist-Aktien selbst (V1: Kauf am Tag nach dem Screen, ohne Ausbruch/Volumen).
       Je Gruppe höchstens 2 Positionen (A6), höchstens 5 Positionen (A2), Erstkauf 20 % (A1).
       Fehlt einem Tier-A-Breakout der Platz oder das Geld: Tausch gegen eine Position ohne Bewegung (E1).
Geld aus Verkäufen zählt erst, wenn es da ist (F1): Käufe nutzen nur das aktuelle Cash minus bereits
reservierte Kauforders – so entsteht nie ein Kredit. Jede Entscheidung landet mit Regel-ID im Journal (F2).
Der Zustand liegt in data/portfolio.json (store.load_portfolio / save_portfolio). Der Backtest ruft dieselbe
Funktion mit einem simulierten Broker auf (backtest/simbroker.py).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from canslim.config import P
from canslim.screen.bases import buy_zone_signal
from canslim.screen.technicals import weekly
from canslim.trading.broker import Broker
from canslim.trading.risk import (BEAR_STOP_REASON, Position, bear_stop_active, buy_pct, evaluate_exit, initial_stop,
                                  max_positions, pyramid_signal)

log = logging.getLogger(__name__)
STOP_EXITS = ("LOSS", "stop")   # Ausstiege, nach denen ein Rückkauf (E2) erlaubt ist


@dataclass
class Portfolio:
    positions: dict[str, Position] = field(default_factory=dict)
    pending_buys: dict[str, dict] = field(default_factory=dict)   # Symbol -> {qty, pivot, date, reason, group, limit}
    pending_sells: dict[str, str] = field(default_factory=dict)   # Symbol -> Grund (Verkauf zur nächsten Eröffnung)
    exits: dict[str, dict] = field(default_factory=dict)          # Symbol -> {date, reason} letzter Ausstieg (E2)
    swap_buys: dict[str, dict] = field(default_factory=dict)      # Symbol -> {pivot, date, tier, rs, group} (E1)
    equity_peak: float | None = None                              # C3
    halted: bool = False                                          # C3: Kill-Switch aktiv
    halt_saw_weak: bool = False                                   # V6: seit dem Kill-Switch war der Markt schwach
    watch_seen: dict[str, str] = field(default_factory=dict)      # V11: Symbol -> letzter Tag auf der Watchlist


def _event(events: list[dict], kind: str, symbol: str, **kw) -> None:
    events.append({"type": kind, "symbol": symbol, **kw})
    log.info("%s %s %s", kind, symbol, kw)


def _order(events: list[dict], symbol: str, fn, *args, **kw) -> bool:
    """Order an den Broker; ein Fehler (z. B. Alpaca lehnt ab) stoppt nicht den ganzen Lauf."""
    try:
        fn(*args, **kw)
        return True
    except Exception as e:  # noqa: BLE001
        _event(events, "order_error", symbol, error=f"{type(e).__name__}: {e}"[:300])
        return False


def reconcile(pf: Portfolio, held: dict[str, dict], today: pd.Timestamp, events: list[dict]) -> None:
    """Gleicht den gespeicherten Zustand mit den Positionen beim Broker ab."""
    for sym, h in held.items():
        pos = pf.positions.get(sym)
        if pos is None:
            pending = pf.pending_buys.pop(sym, None)
            if pending:   # Kauforder vom Vortag ausgeführt
                entry_date = pd.Timestamp(pending["date"]) + pd.offsets.BDay(1)
                pos = Position(sym, entry_date, h["avg_entry_price"], h["qty"], pivot=pending.get("pivot"),
                               entry_reason=pending.get("reason", "breakout"))
                _event(events, "buy_filled", sym, qty=h["qty"], price=h["avg_entry_price"], reason=pos.entry_reason)
            else:         # von Hand gekauft: übernehmen, Regeln gelten ab heute
                pos = Position(sym, today, h["avg_entry_price"], h["qty"], entry_reason="adopted")
                pos.notes.append(f"{today.date()}: extern eröffnete Position übernommen")
                _event(events, "position_adopted", sym, qty=h["qty"], price=h["avg_entry_price"])
            pos.stop = initial_stop(pos.entry_price)   # LOSS-01/07: Stop ab Einstand
            pf.positions[sym] = pos
            pf.exits.pop(sym, None)
        elif abs(h["qty"] - pos.shares) > 1e-9:
            added = h["qty"] > pos.shares
            if added:
                pos.adds += 1
                pf.pending_buys.pop(sym, None)
                _event(events, "add_filled", sym, qty=h["qty"] - pos.shares)
            else:
                _event(events, "trim_filled", sym, qty=pos.shares - h["qty"],
                       reason=pf.pending_sells.get(sym, "unbekannt"))
            pos.shares, pos.entry_price = h["qty"], h["avg_entry_price"]
            if added and pos.stop is not None and pos.stop < pos.entry_price:
                # Nachkauf: Stop-Abstand gilt ab dem neuen Durchschnittspreis (sonst > 8 % bzw. > 20 % Verlust)
                pos.stop = max(pos.stop, initial_stop(pos.entry_price))
            pos.stop_sent = None                       # Stop muss die neue Stückzahl abdecken
    for sym in [s for s in pf.positions if s not in held]:
        pos = pf.positions.pop(sym)
        reason = pf.pending_sells.get(sym, "stop_at_broker")   # ohne eigene Verkaufsorder: Stop beim Broker
        if reason == "stop_at_broker" and bear_stop_active(pos):
            reason = BEAR_STOP_REASON                  # C6
        elif reason == "stop_at_broker" and pos.stop is not None and pos.stop >= pos.entry_price:
            reason = "LOSS-10_breakeven_stop"
        pf.exits[sym] = {"date": today.date().isoformat(), "reason": reason}
        _event(events, "position_closed", sym, entry=pos.entry_price, since=pos.entry_date.date().isoformat(),
               reason=reason)
    pf.pending_sells.clear()                           # offene Verkäufe sind ausgeführt oder werden neu bewertet
    for sym in [s for s, o in pf.pending_buys.items() if pd.Timestamp(o["date"]) < today]:
        pf.pending_buys.pop(sym)                       # DAY-Limit-Order nicht ausgeführt -> verfallen
        _event(events, "buy_expired", sym)
    window = pd.Timedelta(weeks=int(P("implementation", "portfolio", "reentry_weeks", default=4)) + 1)
    for sym in [s for s, e in pf.exits.items() if today - pd.Timestamp(e["date"]) > window]:
        pf.exits.pop(sym)


CUP_TYPES = ("cup_no_handle", "cup_with_handle")


def _pct_rank(x: pd.Series, higher_better: bool = True) -> pd.Series:
    """Perzentil-Rang 0–1 ((Rang-1)/(n-1), Gleichstand = mittlerer Rang); fehlender Wert oder n<2 -> 0,5."""
    x = pd.to_numeric(x, errors="coerce").astype("float64")
    x = x if higher_better else -x
    n = int(x.notna().sum())
    if n < 2:
        return pd.Series(0.5, index=x.index)
    return ((x.rank(method="average") - 1) / (n - 1)).fillna(0.5)


def winner_score(df: pd.DataFrame) -> pd.Series:
    """C5 / Fahrplan 5 (winner_v1): Mittel der Perzentil-Ränge aus 5 Merkmalen, gleich gewichtet (Regelwerk §12.1):
    RS-Rating hoch, Base-Tiefe hoch, Abstand zum Pivot niedrig, Cup (mit/ohne Henkel) = 1 vor Flat Base und
    anderen = 0, Timing building = 1 vor near_pivot = 0. Fehlende Werte -> 0,5 für das Merkmal."""
    if df.empty:
        return pd.Series(dtype="float64", index=df.index)
    col = lambda c: df[c] if c in df else pd.Series(np.nan, index=df.index)   # noqa: E731
    base = col("base_type").map(lambda t: np.nan if t is None or (isinstance(t, float) and math.isnan(t))
                                else float(t in CUP_TYPES))
    timing = col("timing").map({"building": 1.0, "near_pivot": 0.0})
    parts = [_pct_rank(col("rs_rating")), _pct_rank(col("base_depth_pct")),
             _pct_rank(col("pct_from_pivot"), higher_better=False), _pct_rank(base), _pct_rank(timing)]
    return sum(parts) / len(parts)


def _rank_order() -> str:
    return P("implementation", "ranking", default={}).get("order", "default") or "default"


def _num(x, default: float) -> float:
    try:
        return default if x is None or pd.isna(x) else float(x)
    except (TypeError, ValueError):
        return default


def _weight(pos: Position, close: float, equity: float) -> float:
    return pos.shares * close / equity * 100 if equity > 0 else 0.0


def _is_protected(pos: Position) -> bool:
    """D2: Gewinner mit Breakeven-Schutz (Stop >= Einstand, LOSS-10) bleiben in der Korrektur drin."""
    return pos.stop is not None and pos.stop >= pos.entry_price


def _reentry_signal(ind: pd.DataFrame, min_vol_pct: float) -> bool:
    """E2 (HOLD-03): heute Schluss über der 50-Tage-Linie (≈ 10-Wochen-Linie), gestern noch darunter, Volumen über Ø."""
    if len(ind) < 2 or pd.isna(ind["sma50"].iloc[-1]) or pd.isna(ind["sma50"].iloc[-2]):
        return False
    t, y = ind.iloc[-1], ind.iloc[-2]
    vol = t.get("vol_pct_vs_avg")
    return bool(t["close"] > t["sma50"] and y["close"] <= y["sma50"] and pd.notna(vol) and vol > min_vol_pct)


def below_falling_sma(close: pd.Series, n: int, k: int) -> pd.Series:
    """Je Tag: Schluss unter der n-Tage-Linie und diese tiefer als vor k Handelstagen (nur Kurse bis zum Tag)."""
    sma = close.rolling(n).mean()
    return (close < sma) & (sma < sma.shift(k))


def index_brake_on(close: pd.Series) -> pd.Series:
    """V12 Notbremse je Tag: Schluss unter der n-Tage-Linie und diese tiefer als vor slope_days Handelstagen."""
    cfg = P("implementation", "entry", default={})
    return below_falling_sma(close, int(cfg.get("index_brake_sma_days", 200)),
                             int(cfg.get("index_brake_slope_days", 20)))


def bear_signal_on(close: pd.Series) -> pd.Series:
    """C6 Bärenmarkt-Signal je Tag (für den Bärenmarkt-Stop), gleiche Logik wie V12 mit eigenen Schaltern."""
    cfg = P("implementation", "exit", default={})
    return below_falling_sma(close, int(cfg.get("bear_signal_sma_days", 200)),
                             int(cfg.get("bear_signal_slope_days", 20)))


def _set_stop(events: list[dict], broker: Broker, pos: Position, qty, **kw) -> bool:
    """Stop-Order an den Broker; ein Bärenmarkt-Stop (C6) wird beim simulierten Broker mit eigenem Grund markiert."""
    ok = _order(events, pos.symbol, broker.set_stop, pos.symbol, qty, pos.stop, **kw)
    label = getattr(broker, "label_stop", None)     # nur SimBroker; Alpaca-Schnittstelle bleibt unverändert
    if ok and label is not None and bear_stop_active(pos):
        label(pos.symbol, BEAR_STOP_REASON)
    return ok


def manage_day(pf: Portfolio, broker: Broker, market_state: str, daily: dict[str, pd.DataFrame],
               watchlist: pd.DataFrame | None, today: pd.Timestamp,
               rs_ratings: dict[str, float] | None = None,
               groups: dict[str, str] | None = None, weekly_fn=None, index_brake: bool = False,
               bear_signal: bool = False) -> list[dict]:
    """daily: Indikator-DataFrames (technicals.add_indicators) bis einschließlich heute.
    watchlist: letzter Screen (Spalten symbol, tier, timing, pivot; optional rs_rating, group, group_rank).
    rs_ratings: RS Rating je Symbol aus dem letzten Screen (WEAK-06); None -> nicht geprüft.
    groups: Symbol -> Industriegruppe (A6); None -> keine Gruppengrenze prüfbar.
    weekly_fn(symbol, daily) -> Wochenbalken bis heute; None -> technicals.weekly (Backtest: vorberechnet, schneller).
    index_brake: Notbremse heute aktiv (index_brake_on, V12) -> keine Käufe.
    bear_signal: Bärenmarkt-Signal heute (bear_signal_on, C6) -> Stops anheben, falls exit.bear_stop_pct gesetzt."""
    cfg = P("implementation", "portfolio", default={})
    rs_ratings = {} if rs_ratings is None else rs_ratings      # dict oder pandas Series (Backtest)
    groups = dict(groups or {})
    if watchlist is not None and not watchlist.empty and "group" in watchlist:
        groups.update({s: g for s, g in zip(watchlist["symbol"], watchlist["group"]) if isinstance(g, str)})
    events: list[dict] = []
    reconcile(pf, broker.positions(), today, events)
    equity, cash = broker.equity(), broker.cash()
    if equity <= 0:
        _event(events, "no_equity", "-")
        return events
    chase = P("canslim_params", "entry", "max_chase_above_pivot_pct", default=5) / 100

    def close_of(sym: str) -> float | None:
        ind = daily.get(sym)
        if ind is None or ind.empty or ind.index[-1] != today:
            return None
        return float(ind["close"].iloc[-1])

    # --- 2. Kill-Switch (C3)
    pf.equity_peak = max(pf.equity_peak or equity, equity)
    dd_limit = float(cfg.get("kill_switch_drawdown_pct", 25))
    if not pf.halted and equity <= pf.equity_peak * (1 - dd_limit / 100):
        pf.halted = True
        _event(events, "kill_switch", "-", equity=round(equity, 2), peak=round(pf.equity_peak, 2),
               rule="C3", note="keine Käufe mehr, bis `canslim resume`")
    if pf.halted and P("implementation", "portfolio", "kill_switch_auto_resume", default=False):   # V6
        if market_state != "confirmed_uptrend":
            pf.halt_saw_weak = True
        elif pf.halt_saw_weak:
            pf.halted, pf.halt_saw_weak, pf.equity_peak = False, False, equity
            _event(events, "kill_switch_resumed", "-", equity=round(equity, 2), rule="C3",
                   note="Markt wieder bestätigt – Käufe erlaubt, Höchststand neu ab heute")

    # --- 3. Bestehende Positionen: Verkaufsregeln, Trimmen, Stops
    proceeds = 0.0                       # erwarteter Erlös heutiger Verkäufe (nur für die Cash-Quote D2)
    trimmed: set[str] = set()
    for sym in list(pf.positions):
        pos, ind = pf.positions[sym], daily.get(sym)
        close = close_of(sym)
        if close is None:
            _event(events, "no_data", sym)
            continue
        wk = weekly_fn(sym, ind) if weekly_fn else weekly(ind[["open", "high", "low", "close", "volume"]])
        reason, warnings = evaluate_exit(pos, ind, wk,
                                         market_state, rs_ratings.get(sym), bear_signal=bear_signal)
        for w in warnings:
            _event(events, "warning", sym, signal=w)
        if reason:
            if _order(events, sym, broker.sell, sym, None, reason):
                pf.pending_sells[sym] = reason
                proceeds += pos.shares * close
                _event(events, "sell", sym, reason=reason, close=close)
            continue
        weight = _weight(pos, close, equity)
        if weight > float(cfg.get("max_weight_pct", 60)):                       # B2
            keep = math.floor(equity * float(cfg.get("trim_to_pct", 50)) / 100 / close)
            qty = int(pos.shares - keep)
            if qty > 0 and _order(events, sym, broker.sell, sym, qty, "B2_trim"):
                pf.pending_sells[sym] = "B2_trim"
                proceeds += qty * close
                trimmed.add(sym)
                _event(events, "trim", sym, qty=qty, weight_pct=round(weight, 1),
                       target_pct=cfg.get("trim_to_pct", 50), rule="B2")
                # Stop für die verbleibenden Stücke neu – ohne die eben eingestellte Verkaufsorder zu stornieren
                if pos.stop is not None and _set_stop(events, broker, pos, keep, cancel_existing=False):
                    pos.stop_sent = pos.stop
                continue
        if pos.stop is not None and pos.stop != pos.stop_sent:
            if _set_stop(events, broker, pos, pos.shares):
                _event(events, "stop_set", sym, stop=round(pos.stop, 2), previous=pos.stop_sent,
                       **({"rule": "C6"} if bear_stop_active(pos) else {}))
                pos.stop_sent = pos.stop

    # --- 4. Cash-Quote in der Korrektur (D2)
    if market_state == "correction" and cfg.get("correction_cash_quota", True):
        min_cash = float(P("canslim_params", "portfolio", "cash_on_top_signal_min_pct", default=25))
        projected = cash + proceeds
        cands = []
        for sym, pos in pf.positions.items():
            close = close_of(sym)
            if sym in pf.pending_sells or close is None or _is_protected(pos):
                continue
            cands.append((close / pos.entry_price - 1, sym, close))
        for gain, sym, close in sorted(cands):                                   # Verlierer zuerst
            if projected >= equity * min_cash / 100:
                break
            pos = pf.positions[sym]
            if _order(events, sym, broker.sell, sym, None, "D2_cash_quota"):
                pf.pending_sells[sym] = "D2_cash_quota"
                projected += pos.shares * close
                _event(events, "sell", sym, reason="D2_cash_quota", close=close, gain_pct=round(gain * 100, 1),
                       rule="D2")
        if projected < equity * min_cash / 100:
            _event(events, "cash_quota_open", "-", cash_pct=round(projected / equity * 100, 1),
                   note="restliche Positionen mit Breakeven-Schutz bleiben", rule="D2")

    # --- 5. Käufe: nur ohne Kill-Switch und in den erlaubten Marktzuständen (C3, BUY-01, V2)
    new_on_list = _remember_watchlist(pf, watchlist, today)                     # V11: neu auf der Watchlist
    entry_cfg = P("implementation", "entry", default={})
    brake = index_brake and entry_cfg.get("index_brake", False)
    if pf.halted or brake or market_state not in entry_cfg.get("market_states", ["confirmed_uptrend"]):
        if pf.halted and (pf.swap_buys or (watchlist is not None and not watchlist.empty)):
            _event(events, "buys_blocked", "-", rule="C3")
        elif brake and (pf.swap_buys or (watchlist is not None and not watchlist.empty)):
            _event(events, "buys_blocked", "-", rule="V12", note="SPY unter fallender 200-Tage-Linie")
        pf.swap_buys.clear()
        return events

    reserved = sum(o["qty"] * o.get("limit", 0) for o in pf.pending_buys.values())
    available = max(0.0, cash - reserved)         # F1: Erlöse von heute zählen erst morgen
    n_max = max_positions(equity)
    min_buy = equity * float(cfg.get("min_buy_pct", 10)) / 100

    # Nachkäufe (A3, B3)
    for sym, pos in pf.positions.items():
        close = close_of(sym)
        if close is None or sym in pf.pending_sells or sym in pf.pending_buys or sym in trimmed:
            continue
        if _weight(pos, close, equity) >= float(cfg.get("no_add_above_pct", 30)) or not pyramid_signal(pos, close):
            continue
        limit = (pos.pivot or pos.entry_price) * (1 + chase)
        qty = math.floor(min(equity * buy_pct(pos.adds) / 100, available) / limit)
        if qty <= 0:
            continue
        reason = f"pyramid_{pos.adds + 1}"
        if _order(events, sym, broker.buy, sym, qty, reason, limit_price=limit):
            pf.pending_buys[sym] = {"qty": qty, "pivot": pos.pivot, "date": today.date().isoformat(),
                                    "reason": reason, "limit": limit, "group": groups.get(sym)}
            available -= qty * limit
            _event(events, "buy_order", sym, qty=qty, limit=round(limit, 2), reason=reason, rule="A3")

    # Kandidaten in fester Rangfolge (A4): Tausch-Käufe, Rückkäufe, dann Breakouts
    cands: list[dict] = []
    for sym, sw in list(pf.swap_buys.items()):                                   # E1 / V11, Tag 2
        if sw.get("mode") == "watchlist":                                        # V11: ohne Kaufzone, wie V1
            close = close_of(sym)
            if close is not None:
                up_w = 1 + float(entry_cfg.get("watchlist_limit_above_close_pct", 3)) / 100
                cands.append({"symbol": sym, "pivot": sw.get("pivot"), "limit": close * up_w, "reason": "swap",
                              "tier": sw.get("tier", "B"), "rule": "V11"})
            else:
                _event(events, "swap_buy_dropped", sym, close=close, rule="V11")
            continue
        close, piv = close_of(sym), float(sw["pivot"])
        if close is not None and piv < close <= piv * (1 + chase):
            cands.append({"symbol": sym, "pivot": piv, "limit": piv * (1 + chase), "reason": "swap",
                          "tier": sw.get("tier", "A"), "rule": "E1"})
        else:
            _event(events, "swap_buy_dropped", sym, close=close, pivot=piv, rule="E1")
    pf.swap_buys.clear()
    reentry_window = pd.Timedelta(weeks=int(cfg.get("reentry_weeks", 4)))
    for sym, ex in pf.exits.items():                                             # E2
        ind = daily.get(sym)
        if (sym in pf.positions or not str(ex.get("reason", "")).startswith(STOP_EXITS) or ind is None
                or close_of(sym) is None or today - pd.Timestamp(ex["date"]) > reentry_window):
            continue
        if _reentry_signal(ind, float(cfg.get("reentry_min_volume_pct", 0))):
            close = close_of(sym)
            cands.append({"symbol": sym, "pivot": None, "reason": "reentry", "tier": "-", "rule": "E2",
                          "limit": close * (1 + float(cfg.get("reentry_limit_above_close_pct", 3)) / 100)})
    breakouts = []
    watch_mode = entry_cfg.get("mode", "breakout") == "watchlist"
    winner = _rank_order() == "winner_v1"          # C5: Punktwert vor dem bisherigen Schlüssel (Tie-Break)
    if watch_mode and watchlist is not None and not watchlist.empty:            # V1: Watchlist direkt kaufen
        w = watchlist[watchlist["tier"].isin(["A", "B"]) & watchlist["timing"].isin(["near_pivot", "building"])]
        up = 1 + float(entry_cfg.get("watchlist_limit_above_close_pct", 3)) / 100
        score = winner_score(w).to_numpy() if winner else None  # C5: je Tag, kaufbare Zeilen
        for i, row in enumerate(w.to_dict("records")):
            sym, close = row["symbol"], close_of(row["symbol"])
            if close is None or sym in pf.exits:
                continue      # nach einem Ausstieg erst wieder nach der Sperrfrist (reentry_weeks) oder über E2
            pivot = row.get("pivot")
            breakouts.append({"symbol": sym, "pivot": float(pivot) if pd.notna(pivot) else None,
                              "limit": close * up, "reason": "watchlist", "tier": row["tier"], "rule": "V1",
                              "new": sym in new_on_list,
                              "key": (-score[i] if winner else 0, row["tier"] != "A",
                                      -_num(row.get("rs_rating"), 0), _num(row.get("group_rank"), 10_000))})
    elif watchlist is not None and not watchlist.empty:
        w = watchlist[watchlist["tier"].isin(["A", "B"]) & watchlist["timing"].isin(["near_pivot", "building"])]
        score = winner_score(w).to_numpy() if winner else None
        for i, row in enumerate(w.to_dict("records")):
            sym, pivot = row["symbol"], row.get("pivot")
            ind = daily.get(sym)
            if close_of(sym) is None or not pd.notna(pivot) or sym in pf.exits:
                continue      # nach einem Ausstieg nur über den Rückkauf (E2), nicht erneut über denselben Breakout
            ago = buy_zone_signal(ind, float(pivot))              # E1: Breakout <= 5 Tage her, noch in der Kaufzone
            if ago is None:
                continue
            vol = ind["vol_pct_vs_avg"].iloc[-1]
            breakouts.append({"symbol": sym, "pivot": float(pivot), "limit": float(pivot) * (1 + chase),
                              "reason": "breakout", "tier": row["tier"], "rule": "A1", "days_since_breakout": ago,
                              "key": (-score[i] if winner else 0, row["tier"] != "A",
                                      -_num(row.get("rs_rating"), 0), _num(row.get("group_rank"), 10_000),
                                      -_num(vol, 0))})
    cands += sorted(breakouts, key=lambda c: c["key"])

    max_group = int(cfg.get("max_per_group", 2))
    loser_swaps = 1 if cfg.get("swap_losers", False) else 0                      # V11: höchstens ein Tausch je Tag
    for c in cands:
        sym = c["symbol"]
        if sym in pf.positions or sym in pf.pending_buys:
            continue
        g = groups.get(sym)
        in_group = sum(1 for s in set(pf.positions) | set(pf.pending_buys)
                       if s not in pf.pending_sells and g is not None
                       and (groups.get(s) or pf.pending_buys.get(s, {}).get("group")) == g)
        if g is not None and in_group >= max_group:
            _event(events, "skipped_group_limit", sym, group=g, rule="A6")
            continue
        used = len([s for s in pf.positions if s not in pf.pending_sells]) + \
            len([s for s in pf.pending_buys if s not in pf.positions])
        size = min(equity * buy_pct(None) / 100, available)
        if used >= n_max or size < min_buy:
            if c["tier"] == "A" and c["reason"] == "breakout" and _swap(pf, broker, daily, today, events, c):
                continue
            if (used >= n_max and loser_swaps and c["reason"] == "watchlist" and c.get("new")
                    and _swap_loser(pf, broker, daily, today, events, c, float(cfg.get("swap_loser_below_pct", 0)))):
                loser_swaps -= 1
                continue
            _event(events, "skipped_no_slot" if used >= n_max else "skipped_no_cash", sym,
                   positions=used, max_positions=n_max, cash=round(available, 2))
            continue
        qty = math.floor(size / c["limit"])
        if qty <= 0:
            continue
        if _order(events, sym, broker.buy, sym, qty, c["reason"], limit_price=c["limit"]):
            pf.pending_buys[sym] = {"qty": qty, "pivot": c["pivot"], "date": today.date().isoformat(),
                                    "reason": c["reason"], "limit": c["limit"], "group": g}
            available -= qty * c["limit"]
            pf.exits.pop(sym, None)
            close = close_of(sym)
            _event(events, "buy_order", sym, qty=qty, limit=round(c["limit"], 2), reason=c["reason"], rule=c["rule"],
                   days_since_breakout=c.get("days_since_breakout"),
                   pct_of_equity=round(qty * c["limit"] / equity * 100, 1),
                   planned_stop=round(initial_stop(min(close, c["limit"])), 2))   # LOSS-07: Stop vor dem Kauf
    return events


def _remember_watchlist(pf: Portfolio, watchlist: pd.DataFrame | None, today: pd.Timestamp,
                        gap_days: int = 30) -> set[str]:
    """V11: Welche Watchlist-Aktien sind heute NEU (erster Tag auf der Liste oder > 30 Tage nicht darauf)?
    Merkt sich danach alle heutigen Watchlist-Aktien; Einträge älter als 90 Tage fallen weg."""
    if watchlist is None or watchlist.empty:
        return set()
    w = watchlist[watchlist["tier"].isin(["A", "B"]) & watchlist["timing"].isin(["near_pivot", "building"])]
    new = set()
    for sym in w["symbol"]:
        last = pf.watch_seen.get(sym)
        if last is None or (today - pd.Timestamp(last)).days > gap_days:
            new.add(sym)
        pf.watch_seen[sym] = today.date().isoformat()
    for sym in [s for s, d in pf.watch_seen.items() if (today - pd.Timestamp(d)).days > 90]:
        pf.watch_seen.pop(sym)
    return new


def _swap_loser(pf: Portfolio, broker: Broker, daily: dict[str, pd.DataFrame], today: pd.Timestamp,
                events: list[dict], cand: dict, below_pct: float) -> bool:
    """V11: Portfolio voll und eine Aktie ist NEU auf der Watchlist -> die Position mit dem größten Verlust seit
    Kauf (Ergebnis < below_pct, Standard 0 %) komplett verkaufen; der Neue wird am nächsten Tag gekauft."""
    losers = []
    for sym, pos in pf.positions.items():
        ind = daily.get(sym)
        if sym in pf.pending_sells or ind is None or ind.empty or ind.index[-1] != today:
            continue
        gain = (float(ind["close"].iloc[-1]) / pos.entry_price - 1) * 100
        if gain < below_pct:
            losers.append((gain, sym))
    if not losers:
        return False
    gain, sym = min(losers)
    if not _order(events, sym, broker.sell, sym, None, "SWAP-01_loser"):
        return False
    pf.pending_sells[sym] = "SWAP-01_loser"
    pf.swap_buys[cand["symbol"]] = {"pivot": cand["pivot"], "date": today.date().isoformat(), "tier": cand["tier"],
                                    "mode": "watchlist"}
    _event(events, "sell", sym, reason="SWAP-01_loser", gain_pct=round(gain, 1), for_symbol=cand["symbol"],
           rule="V11")
    return True


def _swap(pf: Portfolio, broker: Broker, daily: dict[str, pd.DataFrame], today: pd.Timestamp,
          events: list[dict], cand: dict) -> bool:
    """E1: Fehlt einem Tier-A-Breakout Platz oder Geld, die schwächste Position ohne Bewegung verkaufen
    (>= 13 Wochen gehalten, Ergebnis zwischen −3 % und +5 %). Gekauft wird am nächsten Tag, wenn das Geld da
    ist und der Kandidat noch in der Kaufzone liegt."""
    weeks = int(P("canslim_params", "exit_signals", "dull_after_weeks", default=13))
    lo, hi = P("implementation", "portfolio", "swap_flat_range_pct", default=[-3, 5])
    flat = []
    for sym, pos in pf.positions.items():
        ind = daily.get(sym)
        if sym in pf.pending_sells or ind is None or ind.empty or ind.index[-1] != today:
            continue
        gain = (float(ind["close"].iloc[-1]) / pos.entry_price - 1) * 100
        if (today - pos.entry_date).days / 7 >= weeks and lo <= gain <= hi:
            flat.append((gain, sym))
    if not flat:
        return False
    gain, sym = min(flat)
    if not _order(events, sym, broker.sell, sym, None, "PROFIT-09_swap"):
        return False
    pf.pending_sells[sym] = "PROFIT-09_swap"
    pf.swap_buys[cand["symbol"]] = {"pivot": cand["pivot"], "date": today.date().isoformat(), "tier": cand["tier"]}
    _event(events, "sell", sym, reason="PROFIT-09_swap", gain_pct=round(gain, 1), for_symbol=cand["symbol"], rule="E1")
    return True

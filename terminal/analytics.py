"""Abgeleitete Größen für das Terminal (SPEC §3) – reine Funktionen, ohne Streamlit, ohne Schreibzugriffe.

Trade-Tabelle (eine Zeile je Round-Trip), Spalten:
    symbol, source, entry_date, exit_date (NaT = offen), entry_price, exit_price, shares,
    return_pct, pnl, reason_in, reason_out
Kurse (bars): DataFrame je Symbol mit open/high/low/close/volume, optional close_raw/volume_raw.
Fill-Preise sind echte Kurse, die Kerzen split-/dividendenbereinigt; MFE/MAE/Drift rechnen die
Kerzen deshalb über den Faktor close_raw/close je Tag auf gehandelte Kurse zurück.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADE_COLUMNS = ["symbol", "source", "entry_date", "exit_date", "entry_price", "exit_price", "shares",
                 "return_pct", "pnl", "reason_in", "reason_out"]


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=TRADE_COLUMNS)


def ny_day(ts) -> pd.Timestamp:
    """Zeitstempel (UTC oder naiv = UTC) -> Handelstag nach New-York-Zeit."""
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert("America/New_York").tz_localize(None).normalize()


# --------------------------------------------------------------------------- Round-Trips
def round_trips_from_fills(fills: pd.DataFrame, source: str = "paper") -> pd.DataFrame:
    """Fills (symbol, side buy/sell, qty, price, time[, order_id]) -> Round-Trips.
    time = naive New-York-Ortszeit (fills_from_activities rechnet Alpaca-Zeitstempel um).

    Ein Round-Trip läuft von Bestand 0 bis wieder 0. Teilverkäufe werden FIFO den Kauf-Lots
    zugeordnet (G/V in $); Einstieg/Ausstieg in % aus den gewichteten Durchschnittskursen.
    Ein am Ende noch offener Bestand ergibt einen offenen Trade (exit_date NaT)."""
    if fills is None or fills.empty:
        return _empty_trades()
    f = fills.copy()
    f["time"] = pd.to_datetime(f["time"])
    f = f.sort_values("time", kind="stable")
    rows = []
    for sym, g in f.groupby("symbol", sort=False):
        lots: deque[list[float]] = deque()
        cur: dict | None = None
        for r in g.itertuples():
            qty, price = float(r.qty), float(r.price)
            if r.side == "buy":
                if cur is None:
                    cur = {"entry": r.time, "bq": 0.0, "bv": 0.0, "sq": 0.0, "sv": 0.0, "pnl": 0.0,
                           "sell_ids": []}
                lots.append([qty, price])
                cur["bq"] += qty
                cur["bv"] += qty * price
            else:
                if cur is None:      # Verkauf ohne bekannten Kauf (Historie abgeschnitten) -> ignorieren
                    continue
                remaining = qty
                while remaining > 1e-9 and lots:
                    lot = lots[0]
                    take = min(lot[0], remaining)
                    cur["pnl"] += take * (price - lot[1])
                    lot[0] -= take
                    remaining -= take
                    if lot[0] <= 1e-9:
                        lots.popleft()
                cur["sq"] += qty - remaining
                cur["sv"] += (qty - remaining) * price
                cur["sell_ids"].append(getattr(r, "order_id", None))
                cur["exit"] = r.time
                if not lots:
                    rows.append(_trip_row(sym, source, cur, closed=True))
                    cur = None
        if cur is not None:
            rows.append(_trip_row(sym, source, cur, closed=False))
    return pd.DataFrame(rows, columns=TRADE_COLUMNS + ["exit_order_ids"]) if rows else _empty_trades()


def _trip_row(sym: str, source: str, c: dict, closed: bool) -> dict:
    entry = c["bv"] / c["bq"]
    exit_ = c["sv"] / c["sq"] if c["sq"] else np.nan
    return {"symbol": sym, "source": source, "entry_date": pd.Timestamp(c["entry"]).normalize(),
            "exit_date": pd.Timestamp(c["exit"]).normalize() if closed else pd.NaT,
            "entry_price": entry, "exit_price": exit_ if closed else np.nan, "shares": c["bq"],
            "return_pct": (exit_ / entry - 1) * 100 if closed else np.nan,
            "pnl": c["pnl"] if closed else np.nan, "reason_in": "breakout", "reason_out": None,
            "exit_order_ids": c["sell_ids"]}


def fills_from_activities(acts: list[dict]) -> pd.DataFrame:
    """Alpaca-Activities (FILL, Rohdaten) -> Fill-Tabelle."""
    if not acts:
        return pd.DataFrame(columns=["symbol", "side", "qty", "price", "time", "order_id"])
    df = pd.DataFrame(acts)
    ny = pd.to_datetime(df["transaction_time"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    return pd.DataFrame({"symbol": df["symbol"], "side": df["side"].str.lower(),
                         "qty": df["qty"].astype(float), "price": df["price"].astype(float),
                         "time": ny, "order_id": df.get("order_id")})


def exit_reasons_from_orders(trades: pd.DataFrame, orders: list[dict], journal: list[dict]) -> pd.DataFrame:
    """Exit-Grund je Trade: Stop-Order -> LOSS-01/LOSS-10, sonst Grund aus data/journal.jsonl
    (Verkaufsentscheidung am Handelstag vor dem Fill), sonst „Manuell“."""
    if trades.empty:
        return trades
    by_id = {o.get("id"): o for o in (orders or [])}
    sells = {}
    for day in journal or []:
        for e in day.get("events", []):
            if e.get("type") == "sell":
                sells.setdefault(e["symbol"], []).append((pd.Timestamp(day["date"]), e.get("reason")))
    t = trades.copy()
    reasons = []
    for r in t.itertuples():
        if pd.isna(r.exit_date):
            reasons.append(None)
            continue
        ids = getattr(r, "exit_order_ids", []) or []
        types = [by_id.get(i, {}).get("type") for i in ids]
        if "stop" in types:
            reasons.append("LOSS-10_breakeven" if r.exit_price >= r.entry_price * 0.995 else "LOSS-01_stop")
            continue
        cands = [rs for d, rs in sells.get(r.symbol, []) if r.entry_date <= d < r.exit_date + pd.Timedelta(days=1)]
        reasons.append(cands[-1] if cands else "manual")
    t["reason_out"] = reasons
    return t


def round_trips_from_signals(signals: list[dict], bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Signalmodus: BUY/SELL aus data/signals.jsonl. Hypothetischer Fill = Eröffnung am Handelstag
    nach dem Signal (BUY nur, wenn sie das Limit nicht überschreitet). STOP-Signale ändern nichts."""
    fills = []
    for s in sorted(signals or [], key=lambda x: x.get("ts", "")):
        if s.get("action") not in ("BUY", "SELL"):
            continue
        b = bars.get(s.get("symbol"))
        if b is None or b.empty:
            continue
        day = ny_day(s["ts"])
        nxt = b.loc[b.index > day]
        if nxt.empty:
            continue
        fill_day, row = nxt.index[0], nxt.iloc[0]
        price = float(row["open"]) * _raw_factor(row)
        if s["action"] == "BUY":
            limit = s.get("limit")
            if limit and price > float(limit):
                continue
            fills.append({"symbol": s["symbol"], "side": "buy", "qty": float(s.get("qty") or 0), "price": price,
                          "time": fill_day, "order_id": None, "reason": s.get("reason")})
        else:
            fills.append({"symbol": s["symbol"], "side": "sell", "qty": np.nan, "price": price,
                          "time": fill_day, "order_id": None, "reason": s.get("reason")})
    if not fills:
        return _empty_trades()
    # SELL ohne Stückzahl = ganze Position
    df = pd.DataFrame(fills)
    held: dict[str, float] = {}
    for i, r in df.iterrows():
        if r["side"] == "buy":
            held[r["symbol"]] = held.get(r["symbol"], 0) + r["qty"]
        else:
            df.at[i, "qty"] = held.get(r["symbol"], 0)
            held[r["symbol"]] = 0
    df = df[df["qty"] > 0]
    trips = round_trips_from_fills(df, source="signal")
    reason = {(r.symbol, pd.Timestamp(r.time)): r.reason for r in df.itertuples() if r.side == "sell"}
    trips["reason_out"] = [reason.get((r.symbol, r.exit_date)) if pd.notna(r.exit_date) else None
                           for r in trips.itertuples()]
    return trips


def round_trips_from_backtest(trades: pd.DataFrame) -> pd.DataFrame:
    """data/runs/backtest_*.trades.parquet -> Trade-Tabelle."""
    if trades is None or trades.empty:
        return _empty_trades()
    t = trades
    exit_date = pd.to_datetime(t["exit_date"])
    closed = exit_date.notna()
    out = pd.DataFrame({
        "symbol": t["symbol"], "source": "backtest", "entry_date": pd.to_datetime(t["entry_date"]),
        "exit_date": exit_date, "entry_price": t["avg_entry"].astype(float),
        "exit_price": t["exit_price"].astype(float).where(closed),
        "shares": t["shares"].astype(float),
        "return_pct": t["return_pct"].astype(float).where(closed),
        "pnl": ((t["exit_price"] - t["avg_entry"]) * t["shares"]).astype(float).where(closed),
        "reason_in": t.get("reason_in", "breakout"),
        "reason_out": t["reason_out"].where(closed, None),
    })
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- Kursbasierte Größen
def _raw_factor(row) -> float:
    if "close_raw" in row and pd.notna(row["close_raw"]) and row["close"]:
        return float(row["close_raw"]) / float(row["close"])
    return 1.0


def raw_ohlc(bars: pd.DataFrame) -> pd.DataFrame:
    """Kerzen auf damals gehandelte Kurse zurückrechnen (Faktor close_raw/close je Tag)."""
    b = bars[["open", "high", "low", "close"]].astype(float).copy()
    if "close_raw" in bars:
        f = (bars["close_raw"] / bars["close"]).where(bars["close_raw"].notna(), 1.0)
        b = b.mul(f, axis=0)
    return b


def mfe_mae(bars: pd.DataFrame | None, entry_date, exit_date, entry_price: float) -> tuple[float, float]:
    """Max. Buchgewinn (MFE) und max. Buchverlust (MAE) in % zwischen Ein- und Ausstieg (inkl.)."""
    if bars is None or bars.empty or not entry_price:
        return np.nan, np.nan
    end = exit_date if pd.notna(exit_date) else bars.index[-1]
    w = raw_ohlc(bars.loc[entry_date:end])
    if w.empty:
        return np.nan, np.nan
    return (w["high"].max() / entry_price - 1) * 100, (w["low"].min() / entry_price - 1) * 100


def post_exit_drift(bars: pd.DataFrame | None, exit_date, exit_price: float, days: int = 20) -> float:
    """Kursänderung `days` Handelstage nach dem Ausstieg in % (NaN, solange nicht vergangen)."""
    if bars is None or bars.empty or pd.isna(exit_date) or not exit_price:
        return np.nan
    after = raw_ohlc(bars.loc[bars.index > exit_date])
    if len(after) < days:
        return np.nan
    return (after["close"].iloc[days - 1] / exit_price - 1) * 100


def eight_week_hold_until(bars: pd.DataFrame | None, entry_date, entry_price: float,
                          trigger_gain_pct: float = 20, within_weeks: int = 3, hold_weeks: int = 8):
    """PROFIT-02: +20 % innerhalb von 3 Wochen ab Kauf -> halten bis Kauf + 8 Wochen. Sonst None."""
    if bars is None or bars.empty or not entry_price:
        return None
    window = raw_ohlc(bars.loc[entry_date: pd.Timestamp(entry_date) + pd.Timedelta(weeks=within_weeks)])
    if window.empty or window["close"].max() < entry_price * (1 + trigger_gain_pct / 100):
        return None
    return pd.Timestamp(entry_date) + pd.Timedelta(weeks=hold_weeks)


def consecutive_rises(s: pd.Series) -> int:
    """Anzahl der letzten Werte in Folge, die jeweils über dem vorherigen liegen (C-06 Beschleunigung)."""
    v = s.dropna().values
    n = 0
    for i in range(len(v) - 1, 0, -1):
        if v[i] > v[i - 1]:
            n += 1
        else:
            break
    return n


def r_multiple(return_pct: float, stop_pct: float = 8.0) -> float:
    return return_pct / stop_pct if pd.notna(return_pct) and stop_pct else np.nan


# --------------------------------------------------------------------------- Einstiegs-Snapshot
def entry_snapshot(symbol: str, breakout_day, runs: list[tuple[pd.Timestamp, pd.DataFrame]]) -> dict | None:
    """Letzter Screening-Lauf mit Datum <= Ausbruchstag: Tier, Timing, Pivot, Basetyp, Checks der Aktie."""
    for day, df in sorted(runs, key=lambda x: x[0], reverse=True):
        if day > pd.Timestamp(breakout_day) or df is None or df.empty:
            continue
        hit = df[df["symbol"] == symbol]
        if hit.empty:
            continue
        r = hit.iloc[0]
        return {"run_date": day, "tier": r.get("tier"), "timing": r.get("timing"), "pivot": r.get("pivot"),
                "base_type": r.get("base_type"), "checks": r.get("checks") or {}}
    return None


def breakout_day(bars: pd.DataFrame | None, entry_date) -> pd.Timestamp | None:
    """Handelstag vor dem Einstieg (Signal nach Schluss, Kauf zur nächsten Eröffnung)."""
    if bars is None or bars.empty:
        return None
    before = bars.index[bars.index < pd.Timestamp(entry_date)]
    return before[-1] if len(before) else None


# --------------------------------------------------------------------------- Prozess-Note
STOP_LIKE = ("LOSS-01", "LOSS-03", "LOSS-10", "STOP")


@dataclass
class ProcessCheck:
    entry_ok: bool | None          # None = nicht prüfbar (keine Daten)
    exit_ok: bool | None
    entry_issues: list[str]
    exit_issues: list[str]
    grade: str                     # A/B/C/D, "–" bei offenem Trade


def process_grade(return_pct: float, pct_over_pivot: float | None, breakout_vol_pct: float | None,
                  market_state: str | None, tier: str | None, reason_out: str | None,
                  exit_date, hold_until, max_chase_pct: float = 5, min_vol_pct: float = 40,
                  max_loss_pct: float = 8, slippage_pct: float = 0.5) -> ProcessCheck:
    """SPEC §3: Einstieg regelkonform = ≤ 5 % über Pivot, Breakout-Vol ≥ +40 %, Markt ≠ correction,
    Tier A/B. Ausstieg regelkonform = Verlust ≤ 8 % + 0,5 % Slippage, kein Verkauf während aktiver
    8-Wochen-Regel ohne Stop/Breakeven. Fehlende Daten sind kein Verstoß; sind ALLE Einstiegsdaten
    unbekannt, ist der Einstieg nicht prüfbar (None).
    Note: A = beides ✓ und Gewinn, B = beides ✓ und Verlust, C = ein Verstoß, D = zwei Verstöße."""
    entry_issues = []
    known = 0
    for ok, label in ((None if pct_over_pivot is None or pd.isna(pct_over_pivot) else pct_over_pivot <= max_chase_pct,
                       "> 5 % über Pivot"),
                      (None if breakout_vol_pct is None or pd.isna(breakout_vol_pct) else breakout_vol_pct >= min_vol_pct,
                       "Breakout-Vol < +40 %"),
                      (None if not market_state else market_state != "correction", "Markt in Correction"),
                      (None if not tier else tier in ("A", "B"), f"Tier {tier}")):
        if ok is None:
            continue
        known += 1
        if not ok:
            entry_issues.append(label)
    entry_ok = None if known == 0 else not entry_issues
    if pd.isna(return_pct):
        return ProcessCheck(entry_ok, None, entry_issues, [], "–")
    exit_issues = []
    if return_pct < -(max_loss_pct + slippage_pct):
        exit_issues.append(f"Verlust > {max_loss_pct:g} %")
    stop_like = any(k in str(reason_out or "").upper() for k in STOP_LIKE)
    if hold_until is not None and pd.notna(exit_date) and pd.Timestamp(exit_date) < hold_until and not stop_like:
        exit_issues.append("Verkauf in 8-Wochen-Frist")
    exit_ok = not exit_issues
    violations = (entry_ok is False) + (not exit_ok)
    grade = "D" if violations == 2 else "C" if violations == 1 else ("A" if return_pct > 0 else "B")
    return ProcessCheck(entry_ok, exit_ok, entry_issues, exit_issues, grade)


# --------------------------------------------------------------------------- Journal zusammenbauen
def enrich_trades(trades: pd.DataFrame, bars: dict[str, pd.DataFrame], runs: list[tuple[pd.Timestamp, pd.DataFrame]],
                  market_states: pd.Series | None, params: dict) -> pd.DataFrame:
    """Alle Journal-Spalten je Trade: Snapshot, Einstieg über Pivot, Breakout-Vol, Markt, MFE/MAE, R,
    Haltedauer, Drift +20T, 8-Wochen-Frist, Prozess-Note."""
    if trades.empty:
        return trades.assign(**{c: [] for c in ("tier", "base_type", "market", "over_pivot", "bo_vol", "mfe",
                                                "mae", "r", "days", "drift20", "entry_ok", "exit_ok",
                                                "issues", "grade")})
    cp = params.get("canslim_params", {})
    stop_pct = float(cp.get("exit_loss", {}).get("max_loss_pct", 8))
    chase = float(cp.get("entry", {}).get("max_chase_above_pivot_pct", 5))
    min_vol = float(cp.get("entry", {}).get("breakout_volume_min_pct_above_avg", 40))
    ew = cp.get("exit_profit", {}).get("eight_week_rule", {})
    out = []
    for r in trades.itertuples():
        b = bars.get(r.symbol)
        ind = _volume_pct(b)
        bday = breakout_day(b, r.entry_date)
        snap = entry_snapshot(r.symbol, bday if bday is not None else r.entry_date, runs) or {}
        pivot = snap.get("pivot")
        over = (r.entry_price / pivot - 1) * 100 if pivot and pd.notna(pivot) else np.nan
        bo_vol = float(ind.loc[bday]) if ind is not None and bday is not None and bday in ind.index else np.nan
        mstate = None
        if market_states is not None and bday is not None and len(market_states.loc[:bday]):
            mstate = market_states.loc[:bday].iloc[-1]
        mfe, mae = mfe_mae(b, r.entry_date, r.exit_date, r.entry_price)
        hold = eight_week_hold_until(b, r.entry_date, r.entry_price, ew.get("trigger_gain_pct", 20),
                                     ew.get("trigger_within_weeks", 3), ew.get("hold_weeks_from_buy", 8))
        pc = process_grade(r.return_pct, over, bo_vol, mstate, snap.get("tier"), r.reason_out, r.exit_date, hold,
                           chase, min_vol, stop_pct)
        end = r.exit_date if pd.notna(r.exit_date) else (b.index[-1] if b is not None and len(b) else r.entry_date)
        out.append({"tier": snap.get("tier"), "base_type": snap.get("base_type"), "market": mstate,
                    "over_pivot": over, "bo_vol": bo_vol, "mfe": mfe, "mae": mae,
                    "r": r_multiple(r.return_pct, stop_pct),
                    "days": int(np.busday_count(pd.Timestamp(r.entry_date).date(), pd.Timestamp(end).date())),
                    "drift20": post_exit_drift(b, r.exit_date, r.exit_price),
                    "hold_until": hold, "entry_ok": pc.entry_ok, "exit_ok": pc.exit_ok,
                    "issues": pc.entry_issues + pc.exit_issues, "grade": pc.grade})
    return pd.concat([trades.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def _volume_pct(bars: pd.DataFrame | None, days: int = 50) -> pd.Series | None:
    """Volumen in % über dem 50-Tage-Schnitt ohne den Tag selbst (wie IBD Volume % Change)."""
    if bars is None or bars.empty:
        return None
    avg = bars["volume"].rolling(days, min_periods=days).mean().shift(1)
    return (bars["volume"] / avg - 1) * 100


# --------------------------------------------------------------------------- Journal-Auswertungen
def violated(v) -> bool:
    """True nur bei einem echten ✕ (False/np.False_), nicht bei None/NaN (= nicht prüfbar)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    return not bool(v)


def rule_conform(trades: pd.DataFrame) -> pd.Series:
    return ~(trades["entry_ok"].map(violated) | trades["exit_ok"].map(violated))


def closed(trades: pd.DataFrame) -> pd.DataFrame:
    return trades[trades["exit_date"].notna()] if len(trades) else trades


def journal_kpis(trades: pd.DataFrame) -> dict:
    c = closed(trades)
    n = len(c)
    if n == 0:
        return {"n": 0}
    wins, losses = c[c["return_pct"] > 0], c[c["return_pct"] <= 0]
    avg_w = wins["return_pct"].mean() if len(wins) else np.nan
    avg_l = losses["return_pct"].mean() if len(losses) else np.nan
    hit = len(wins) / n
    expectancy = c["return_pct"].mean()
    rule_ok = rule_conform(c).sum() if "entry_ok" in c else np.nan
    return {
        "n": n, "wins": len(wins), "losses": len(losses), "hit_rate": hit * 100,
        "avg_win": avg_w, "median_win": wins["return_pct"].median() if len(wins) else np.nan, "avg_loss": avg_l,
        "ratio": (avg_w / abs(avg_l)) if len(wins) and len(losses) and avg_l else np.nan,
        "expectancy": expectancy, "expectancy_r": c["r"].mean() if "r" in c else np.nan,
        "rule_ok": int(rule_ok) if pd.notna(rule_ok) else 0,
        "days": c["days"].mean() if "days" in c else np.nan,
        "days_win": wins["days"].mean() if "days" in c and len(wins) else np.nan,
        "days_loss": losses["days"].mean() if "days" in c and len(losses) else np.nan,
    }


def process_quadrant(trades: pd.DataFrame) -> dict[str, int]:
    c = closed(trades)
    if not len(c):
        return {"ok_win": 0, "ok_loss": 0, "bad_win": 0, "bad_loss": 0}
    ok, win = rule_conform(c), c["return_pct"] > 0
    return {"ok_win": int((ok & win).sum()), "ok_loss": int((ok & ~win).sum()),
            "bad_win": int((~ok & win).sum()), "bad_loss": int((~ok & ~win).sum())}


R_BINS = [(-math.inf, -1.05, "< −1R"), (-1.05, -0.75, "−1R"), (-0.75, -0.25, "−0,5R"), (-0.25, 0.5, "0"),
          (0.5, 1.5, "+1R"), (1.5, 2.5, "+2R"), (2.5, 3.5, "+3R"), (3.5, 4.5, "+4R"), (4.5, math.inf, "≥ +5R")]


def r_histogram(trades: pd.DataFrame) -> list[tuple[str, int, str]]:
    """(Label, Anzahl, Seite) je R-Klasse; Seite = loss/flat/win für die Farbe."""
    r = closed(trades)["r"].dropna() if len(trades) and "r" in trades else pd.Series(dtype=float)
    out = []
    for lo, hi, lbl in R_BINS:
        side = "loss" if hi <= -0.25 else "flat" if lo == -0.25 else "win"
        out.append((lbl, int(((r >= lo) & (r < hi)).sum()), side))
    return out


EXIT_LABELS = [("B2_TRIM", "B2 Trimmen"), ("D2_CASH", "D2 Cash-Quote"), ("PROFIT-09", "E1 Tausch"),
               ("LOSS-01", "LOSS-01 Stop"), ("LOSS-03", "LOSS-03 enger Stop"), ("LOSS-10", "LOSS-10 Breakeven"),
               ("PROFIT-01", "PROFIT-01 Ziel"), ("BRK-06", "BRK-06 unter 10W"), ("BRK-05", "BRK-05 unter 10W"),
               ("SELL-03", "SELL-03 Gap"), ("SELL-04", "SELL-04 Climax"), ("SELL-05", "SELL-05 Railroad"),
               ("BRK-04", "BRK-04 200T dreht"), ("WEAK-06", "WEAK-06 RS < 70"), ("OPEN", "offen")]


def exit_label(reason: str | None) -> str:
    s = str(reason or "").upper()
    for key, lbl in EXIT_LABELS:
        if key in s:
            return lbl
    return "Manuell" if s in ("", "MANUAL", "NONE") else str(reason)


def exit_reason_stats(trades: pd.DataFrame) -> pd.DataFrame:
    c = closed(trades)
    if c.empty:
        return pd.DataFrame(columns=["label", "count", "avg_return"])
    g = c.assign(label=c["reason_out"].map(exit_label)).groupby("label")["return_pct"]
    return (pd.DataFrame({"count": g.size(), "avg_return": g.mean()}).reset_index()
            .sort_values("count", ascending=False).reset_index(drop=True))


def group_stats(trades: pd.DataFrame, stop_pct: float = 8.0) -> pd.DataFrame:
    """Ergebnis nach Merkmal beim Einstieg: Tier, Basetyp, Marktzustand, Einstieg > 5 % über Pivot."""
    c = closed(trades)
    if c.empty:
        return pd.DataFrame(columns=["group", "value", "n", "hit", "avg_win", "avg_loss", "avg_r"])
    market_names = {"confirmed_uptrend": "Aufwärtstrend", "uptrend_under_pressure": "unter Druck",
                    "correction": "Korrektur"}
    feats = [("Tier", c["tier"]), ("Base", c["base_type"].map(base_label)),
             ("Markt", c["market"].map(market_names)),
             ("Einstieg", c["over_pivot"].map(lambda x: "> 5 % über Pivot" if pd.notna(x) and x > 5
                                                else ("≤ 5 % über Pivot" if pd.notna(x) else None)))]
    rows = []
    for name, s in feats:
        for val, g in c.groupby(s.fillna("–")):
            if val == "–" and name != "Tier":
                continue
            w, l = g[g["return_pct"] > 0], g[g["return_pct"] <= 0]
            rows.append({"group": name, "value": val, "n": len(g), "hit": len(w) / len(g) * 100,
                         "avg_win": w["return_pct"].mean() if len(w) else np.nan,
                         "avg_loss": l["return_pct"].mean() if len(l) else np.nan,
                         "avg_r": (g["return_pct"] / stop_pct).mean()})
    return pd.DataFrame(rows)


def base_label(b) -> str | None:
    return {"cup_with_handle": "Cup w/ Handle", "cup_no_handle": "Cup ohne Handle",
            "flat_base": "Flat Base"}.get(b, b if isinstance(b, str) else None)


def drift_summary(trades: pd.DataFrame) -> dict:
    c = closed(trades)
    if c.empty or "drift20" not in c:
        return {}
    lbl = c["reason_out"].map(exit_label)
    stops = c[lbl.str.contains("Stop", na=False)]["drift20"].dropna()
    targets = c[lbl.str.startswith("PROFIT", na=False)]["drift20"].dropna()
    rebought = 0
    for sym, g in c.sort_values("entry_date").groupby("symbol"):
        exits = g["exit_date"].tolist()
        entries = g["entry_date"].tolist()
        rebought += sum(1 for i in range(1, len(g)) if (entries[i] - exits[i - 1]).days <= 60)
    return {"stop_drift": stops.mean() if len(stops) else np.nan, "stop_n": len(stops),
            "target_drift": targets.mean() if len(targets) else np.nan, "target_n": len(targets),
            "target_runners": int((targets > 20).sum()), "rebought": rebought}


def filter_period(trades: pd.DataFrame, period: str, today: pd.Timestamp) -> pd.DataFrame:
    if trades.empty or period == "alles":
        return trades
    months = {"3M": 3, "12M": 12}[period]
    cut = today - pd.DateOffset(months=months)
    ref = trades["exit_date"].fillna(trades["entry_date"])
    return trades[ref >= cut]


# --------------------------------------------------------------------------- Portfolio / Performance
def open_risk(positions: list[dict], stops: dict[str, float]) -> dict:
    """Σ (Kurs − Stop) × Stück über offene Positionen; ohne Stop zählt die Position als ungedeckt."""
    total, uncovered = 0.0, []
    for p in positions:
        stop = stops.get(p["symbol"])
        if stop is None:
            uncovered.append(p["symbol"])
            continue
        total += max(0.0, (p["price"] - stop) * p["qty"])
    return {"risk": total, "uncovered": uncovered}


def max_positions(equity: float, params: dict) -> int:
    """PF-01 aus params.yaml, gleiche Lesart wie der Kern (trading/risk.max_positions): obere Zahl
    jeder Spanne; zwischen der letzten Spanne und „> 1 Mio.“ die untere Zahl der Spanne „> 1 Mio.“;
    gedeckelt auf implementation.portfolio.max_positions (A2)."""
    cap = int(params.get("implementation", {}).get("portfolio", {}).get("max_positions", 5))
    return min(_book_max_positions(equity, params), cap)


def _book_max_positions(equity: float, params: dict) -> int:
    table = params.get("canslim_params", {}).get("portfolio", {}).get("max_positions_by_capital_usd", {})
    finite, above = [], None
    for k, v in table.items():
        lo_hi = v if isinstance(v, list) else [v, v]
        nums = [float(x) for x in re.findall(r"\d+", str(k))]
        if str(k).strip().startswith(">") and nums:
            above = (nums[0], lo_hi)
        elif nums:
            finite.append((max(nums), lo_hi[-1]))
    if not finite:
        return 5
    for limit, n in sorted(finite):
        if equity <= limit:
            return int(n)
    if above is None:
        return int(sorted(finite)[-1][1])
    return int(above[1][-1] if equity > above[0] else above[1][0])


def buy_plan(pivot: float, close: float, equity: float, params: dict) -> dict:
    """Kaufplan F4 (reine Anzeige), gleiche Größen wie der Kern (trading/manager): Erstkauf A1 am Limit
    bemessen, Nachkäufe A3, Stop, Ziele, 8-Wochen-Schwelle."""
    cp = params.get("canslim_params", {})
    pf = params.get("implementation", {}).get("portfolio", {})
    first_pct = float(pf.get("first_buy_pct", 20))
    add_pcts = [float(x) for x in pf.get("add_pcts", [10, 5])]
    chase = float(cp.get("entry", {}).get("max_chase_above_pivot_pct", 5))
    adds = cp.get("entry", {}).get("pyramid_first_add_trigger_pct", [2.0, 3.0])
    stop_pct = float(cp.get("exit_loss", {}).get("max_loss_pct", 8))
    targets = cp.get("exit_profit", {}).get("standard_take_profit_pct", [20, 25])
    n_max = max_positions(equity, params)
    limit = pivot * (1 + chase / 100)
    entry = min(max(close, pivot), limit)
    first = math.floor(equity * first_pct / 100 / limit) if limit else 0
    stop = entry * (1 - stop_pct / 100)
    return {"pivot": pivot, "zone": (pivot, limit), "entry": entry, "n_max": n_max, "tranche_qty": first,
            "first_pct": first_pct, "add_pcts": add_pcts,
            "tranche_usd": first * entry, "adds": [entry * (1 + a / 100) for a in adds], "stop": stop,
            "risk_usd": first * (entry - stop), "risk_pct": first * (entry - stop) / equity * 100 if equity else np.nan,
            "targets": [entry * (1 + t / 100) for t in targets], "chase_pct": chase, "stop_pct": stop_pct}


def indexed(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return s / s.iloc[0] * 100 if len(s) else s


def drawdown(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return (s / s.cummax() - 1) * 100 if len(s) else s


def perf_stats(equity: pd.Series) -> dict:
    e = equity.dropna()
    if len(e) < 2:
        return {}
    years = (e.index[-1] - e.index[0]).days / 365.25
    ret = e.pct_change().dropna()
    return {"total": (e.iloc[-1] / e.iloc[0] - 1) * 100,
            "cagr": ((e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1) * 100 if years > 0 else np.nan,
            "max_dd": drawdown(e).min(),
            "sharpe": ret.mean() / ret.std() * math.sqrt(252) if ret.std() else np.nan}


def period_return(equity: pd.Series, start: pd.Timestamp) -> float:
    e = equity.dropna()
    base = e.loc[:start]
    if e.empty or base.empty:
        return np.nan
    return (e.iloc[-1] / base.iloc[-1] - 1) * 100


def monthly_returns(equity: pd.Series, states: pd.Series | None = None) -> pd.DataFrame:
    """Jahr × Monat in %; Spalte 'corr' (Menge der Monate, in denen der Markt überwiegend in Correction war)."""
    e = equity.dropna()
    if len(e) < 2:
        return pd.DataFrame()
    m = e.resample("ME").last()
    r = m.pct_change() * 100
    r.iloc[0] = (m.iloc[0] / e.iloc[0] - 1) * 100
    df = pd.DataFrame({"year": r.index.year, "month": r.index.month, "ret": r.values})
    if states is not None and len(states):
        share = (states == "correction").resample("ME").mean()
        df["corr"] = [bool(share.get(i, 0) > 0.5) for i in r.index]
    else:
        df["corr"] = False
    return df


def correction_phases(states: pd.Series | None) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if states is None or states.empty:
        return []
    is_c = states == "correction"
    phases, start = [], None
    for d, c in is_c.items():
        if c and start is None:
            start = d
        elif not c and start is not None:
            phases.append((start, d))
            start = None
    if start is not None:
        phases.append((start, states.index[-1]))
    return phases


# --------------------------------------------------------------------------- Markt (F2)
def day_ledger(index_bars: pd.DataFrame, decline_pct: float = 0.2, stall_max_gain_pct: float = 0.2,
               window: int = 25) -> pd.DataFrame:
    """Distribution- und Stall-Days eines Index (gleiche Schwellen wie der Kern, M-01/M-02) mit
    Veränderung, Volumen vs. Vortag und Verfallsdatum (nach `window` Handelstagen)."""
    b = index_bars
    pct = b["close"].pct_change() * 100
    vchg = (b["volume"] / b["volume"].shift(1) - 1) * 100
    vol_up = b["volume"] > b["volume"].shift(1)
    dist = (pct < -decline_pct) & vol_up
    stall = vol_up & pct.between(0, stall_max_gain_pct)
    idx = b.index
    rows = []
    for i, d in enumerate(idx):
        if dist.iloc[i] or stall.iloc[i]:
            exp_i = i + window
            rows.append({"date": d, "type": "Distribution" if dist.iloc[i] else "Stall Day",
                         "pct": pct.iloc[i], "vol_chg": vchg.iloc[i],
                         # zählt `window` Handelstage inkl. sich selbst (wie der Kern), verfällt am Tag danach
                         "expires": idx[exp_i] if exp_i < len(idx) else
                         idx[-1] + pd.offsets.BDay(exp_i - (len(idx) - 1))})
    return pd.DataFrame(rows, columns=["date", "type", "pct", "vol_chg", "expires"])


def counting_days(ledger: pd.DataFrame, index_dates: pd.DatetimeIndex, window: int = 25, count_stall: bool = True,
                  reset_after=None) -> pd.DataFrame:
    """Tage, die heute im Zähler stehen: im Fenster der letzten `window` Handelstage und – wie im Kern –
    erst nach dem letzten Follow-Through Day (der den Zähler aller Indizes auf null setzt)."""
    if ledger is None or ledger.empty:
        return ledger
    types = {"Distribution"} | ({"Stall Day"} if count_stall else set())
    m = ledger["type"].isin(types) & (ledger["date"] >= index_dates[-window:][0])
    if reset_after is not None:
        m &= ledger["date"] > pd.Timestamp(reset_after)
    return ledger[m]


def dd_cells(ledger: pd.DataFrame, index_dates: pd.DatetimeIndex, window: int = 25,
             count_stall: bool = True, reset_after=None) -> list[bool]:
    """Kästchenleiste: für jeden der letzten `window` Handelstage, ob er zählt."""
    hits = set(counting_days(ledger, index_dates, window, count_stall, reset_after)["date"]) if len(ledger) else set()
    return [d in hits for d in index_dates[-window:]]


def ftd_info(events: list[dict], today: pd.Timestamp, index_dates: pd.DatetimeIndex) -> dict | None:
    ftds = [e for e in events if e.get("type") == "follow_through_day"]
    if not ftds:
        return None
    e = ftds[-1]
    days = int(((index_dates > pd.Timestamp(e["date"])) & (index_dates <= today)).sum())
    return {"date": pd.Timestamp(e["date"]), "index": e.get("index"), "rally_day": e.get("rally_day"),
            "pct": e.get("pct"), "days_since": days}


def state_segments(states: pd.Series) -> list[tuple[str, int]]:
    """Zusammenhängende Abschnitte (Zustand, Anzahl Tage) für die Zeitleiste."""
    segs: list[list] = []
    for s in states:
        if segs and segs[-1][0] == s:
            segs[-1][1] += 1
        else:
            segs.append([s, 1])
    return [(a, b) for a, b in segs]


def state_shares(states: pd.Series) -> dict[str, float]:
    if states is None or states.empty:
        return {}
    return (states.value_counts(normalize=True) * 100).to_dict()


def breadth_series(bars: dict[str, pd.DataFrame], days: int = 120) -> pd.Series:
    """% der Aktien über ihrer 50-Tage-Linie je Tag."""
    closes = pd.DataFrame({s: b["close"] for s, b in bars.items() if b is not None and len(b) >= 60})
    if closes.empty:
        return pd.Series(dtype=float)
    above = closes > closes.rolling(50, min_periods=50).mean()
    valid = closes.rolling(50, min_periods=50).mean().notna()
    pct = above.sum(axis=1) / valid.sum(axis=1).replace(0, np.nan) * 100
    return pct.dropna().iloc[-days:]


def highs_lows(bars: dict[str, pd.DataFrame], avg_days: int = 10) -> tuple[float, float]:
    """Ø neue 52-Wochen-Hochs / -Tiefs je Tag über die letzten `avg_days` Tage."""
    highs = pd.DataFrame({s: b["high"] for s, b in bars.items() if b is not None and len(b) >= 252})
    lows = pd.DataFrame({s: b["low"] for s, b in bars.items() if b is not None and len(b) >= 252})
    if highs.empty:
        return np.nan, np.nan
    nh = (highs >= highs.rolling(252).max()).sum(axis=1).iloc[-avg_days:].mean()
    nl = (lows <= lows.rolling(252).min()).sum(axis=1).iloc[-avg_days:].mean()
    return float(nh), float(nl)


def top_reversals(index_bars: pd.DataFrame, days: int = 20) -> list[pd.Timestamp]:
    """M-07: neues 52-Wochen-Hoch intraday, Schluss im unteren Viertel der Tagesspanne."""
    b = index_bars
    prior_high = b["high"].rolling(252, min_periods=60).max().shift(1)
    rng = (b["high"] - b["low"]).replace(0, np.nan)
    hit = (b["high"] > prior_high) & ((b["close"] - b["low"]) / rng <= 0.25)
    return list(hit.iloc[-days:][hit.iloc[-days:]].index)


def climax_runs(bars: dict[str, pd.DataFrame], symbols: list[str]) -> list[str]:
    """SELL-04 (Tageschart): 7 von 8 Tagen im Plus."""
    out = []
    for s in symbols:
        b = bars.get(s)
        if b is None or len(b) < 9:
            continue
        if (b["close"].diff().iloc[-8:] > 0).sum() >= 7:
            out.append(s)
    return out


# --------------------------------------------------------------------------- Screener (F3)
def leaders_by_group(run: pd.DataFrame, top: int = 6) -> list[tuple[str, int]]:
    """F3: Anzahl Tier-A/B-Aktien je Industriegruppe (Gruppe aus dem Screen, G-02/G-05)."""
    if run is None or run.empty or "group_name" not in run:
        return []
    ab = run[run["tier"].isin(["A", "B"]) & run["group_name"].notna()]
    return [(str(k), int(v)) for k, v in ab.groupby("group_name").size().sort_values(ascending=False).head(top).items()]


def symbol_groups(run: pd.DataFrame | None, sic_map: dict[str, dict] | None) -> dict[str, str]:
    """Symbol -> Gruppenname: Gruppe aus dem letzten Screen, sonst Branchenname aus data/sic.json."""
    out = {s: str(v.get("name") or f"SIC {v['sic']}") for s, v in (sic_map or {}).items() if v.get("sic")}
    if run is not None and not run.empty and "group_name" in run:
        g = run.dropna(subset=["group_name"])
        out.update(dict(zip(g["symbol"], g["group_name"].astype(str))))
    return out


def exposure_by_group(positions: list[dict], equity: float, groups: dict[str, str]) -> list[tuple[str, float, int]]:
    """F1: (Gruppe, % Equity, Anzahl Positionen), größte zuerst; ohne Zuordnung unter „ohne Gruppe“."""
    if not positions or not equity:
        return []
    agg: dict[str, list[float]] = {}
    for p in positions:
        if pd.isna(p.get("price")):
            continue
        name = groups.get(p["symbol"], "ohne Gruppe")
        a = agg.setdefault(name, [0.0, 0])
        a[0] += p["qty"] * p["price"] / equity * 100
        a[1] += 1
    return sorted(((k, v[0], int(v[1])) for k, v in agg.items()), key=lambda x: -x[1])


def zone_label(row) -> tuple[str, str] | None:
    """E1: Breakout heute (BREAKOUT) bzw. vor n Tagen und noch in der Kaufzone (KAUFZONE T+n); sonst None."""
    ago = getattr(row, "buy_zone_days_ago", None) if not isinstance(row, dict) else row.get("buy_zone_days_ago")
    if ago is not None and pd.notna(ago):
        return ("BREAKOUT", "up") if int(ago) == 0 else (f"KAUFZONE T+{int(ago)}", "up")
    today = getattr(row, "breakout_today", False) if not isinstance(row, dict) else row.get("breakout_today")
    return ("BREAKOUT", "up") if bool(today) and pd.notna(today) else None


def review_n_factor(review) -> bool | None:
    """Claude-Review: N-Faktor erkannt (True/False) oder None (kein Review, Fehler, keine Aussage)."""
    if not isinstance(review, dict) or not review or "error" in review or "skipped" in review:
        return None
    present = (review.get("n_new_factor") or {}).get("present")
    return None if present is None else bool(present)


def llm_cost_month(usage: list[dict], today: pd.Timestamp) -> tuple[float | None, int]:
    """Claude-Kosten und Anfragen im laufenden Monat (data/llm_usage.jsonl); Kosten None ohne Preisangabe."""
    rows = [u for u in usage if str(u.get("date", ""))[:7] == today.strftime("%Y-%m")]
    costs = [u["cost_usd"] for u in rows if u.get("cost_usd") is not None]
    return (sum(costs) if costs else None), sum(int(u.get("requests") or 0) for u in rows)


def funnel(run: pd.DataFrame, universe_size: int | None) -> list[tuple[str, int | None, str]]:
    """Trichter: (Stufe, Anzahl oder None = nicht gespeichert, Beschreibung)."""
    if run is None or run.empty:
        return []
    keys = ["C-02", "A-01", "A-05"]
    checks = run["checks"].map(lambda c: c if isinstance(c, dict) else {})
    ca = checks.map(lambda ch: not any(ch.get(k) is False for k in keys))          # nicht verfehlt
    no_data = checks.map(lambda ch: any(ch.get(k) is None for k in keys)) & ca
    base = run["base_type"].notna() & checks.map(lambda ch: ch.get("B-02") is True)
    ab = run["tier"].isin(["A", "B"])
    return [("0 UNIVERSUM", universe_size, "aktive US-Aktien (Alpaca)"),
            ("1 LIQUIDITÄT", None, "Preis ≥ $15, Ø-Vol ≥ 300 Tsd. – wird vom Kern nicht gespeichert"),
            ("2 RS ≥ 80", len(run), "L-01 (im Screen gespeichert)"),
            ("3 C + A", int(ca.sum()), "C-02, A-01, A-05 nicht verfehlt"
             + (f" · davon {int(no_data.sum())} ohne Daten" if no_data.any() else "")),
            ("4 BASE", int((ca & base).sum()), "gültiges Muster"),
            ("5 TIER A/B", int(ab.sum()), "Watchlist"),
            ("6 KAUFKANDIDAT", int(run["buy_candidate"].sum()) if "buy_candidate" in run else 0,
             "Near Pivot · Markt bestätigt")]


def fail_reasons(run: pd.DataFrame) -> pd.Series:
    if run is None or run.empty:
        return pd.Series(dtype=int)
    counts: dict[str, int] = {}
    for fails in run["must_failed"]:
        for k in fails or []:
            counts[k] = counts.get(k, 0) + 1
    missing = int(run["must_missing"].map(lambda x: bool(x)).sum()) if "must_missing" in run else 0
    s = pd.Series(counts, dtype=int).sort_values(ascending=False)
    if missing:
        s["Daten fehlen"] = missing
    return s


def run_diff(prev: pd.DataFrame | None, cur: pd.DataFrame) -> dict:
    tier = lambda df: dict(zip(df["symbol"], df["tier"])) if df is not None and len(df) else {}  # noqa: E731
    p, c = tier(prev), tier(cur)
    ab = lambda d: {s for s, t in d.items() if t in ("A", "B")}  # noqa: E731
    order = {"A": 0, "B": 1, "C": 2, "-": 3}
    up = [(s, p[s], c[s]) for s in c if s in p and order.get(c[s], 3) < order.get(p[s], 3)]
    down = [(s, p[s], c[s]) for s in c if s in p and order.get(c[s], 3) > order.get(p[s], 3)]
    return {"new": sorted(ab(c) - ab(p)), "out": sorted(ab(p) - ab(c)), "up": up, "down": down,
            "same": len([s for s in ab(c) & ab(p) if p[s] == c[s]])}

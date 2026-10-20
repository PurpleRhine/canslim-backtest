"""Exit- und Positionsregeln (Regelwerk §6, §7, §10). Reine Rechenlogik, ohne Broker.

Implementiert in v0.1:
    LOSS-01   Stop 7-8 % unter Kaufpreis (Bärenmarkt: 3 %)
    LOSS-03   Markt unter Druck / in Korrektur: Stop auf 4 % bzw. 3 % unter Kaufpreis anheben
    LOSS-10   Breakeven: nach ~+15 % (max. Gewinn) nie wieder ins Minus
    PROFIT-01 Gewinnmitnahme bei +20-25 %
    PROFIT-02 8-Wochen-Regel: +20 % innerhalb 3 Wochen -> 8 Wochen halten
    PROFIT-03 / HOLD-01: nach der 8-Wochen-Regel KEIN festes Gewinnziel mehr; der Leader wird
              gehalten, bis ein technisches Verkaufssignal (10-Wochen-Linie, Climax) greift
    SELL-03   Exhaustion Gap (nach >= 18 Wochen)
    SELL-01   größter Tagesanstieg seit Kauf (nach langem Lauf) – nur Warnung
    BRK-06    Wochenschluss unter 10-Wochen-Linie bei überdurchschnittlichem Volumen
    BRK-05    8+ Wochen unter 10-Wochen-Linie
    BUY-07    Pyramiding-Trigger (+2-3 %), jeder Nachkauf kleiner
TODO: Climax-Run (SELL-04), Railroad Tracks, Kanallinie, Gruppen-Wash-over, RS < 70 ...
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from canslim.config import P


@dataclass
class Position:
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float          # Durchschnittskosten
    shares: float
    pivot: float | None = None
    stop: float | None = None
    max_close: float | None = None
    eight_week_hold_until: pd.Timestamp | None = None
    adds: int = 0
    notes: list[str] = field(default_factory=list)
    stop_sent: float | None = None  # Stop-Kurs, der zuletzt als Order an den Broker ging


def initial_stop(entry_price: float, bear: bool = False) -> float:
    el = P("canslim_params", "exit_loss", default={})
    pct = el.get("bear_market_max_loss_pct", 3) if bear else el.get("max_loss_pct", 8)
    return round(entry_price * (1 - pct / 100), 4)


def max_positions(equity: float) -> int:
    """PF-01: Anzahl Positionen abhängig vom Kapital."""
    if equity <= 3_000:
        return 2
    if equity <= 20_000:
        return 3
    if equity <= 200_000:
        return 5
    if equity <= 1_000_000:
        return 6
    return 7


def position_size(equity: float, price: float, n_max: int | None = None, first_tranche: float = 0.5) -> float:
    """Volle Zielgröße = equity / n_max. Erstkauf = first_tranche davon, Rest über Pyramiding.
    (Buch nennt keine %-Größe; Aufteilung 50/30/20 ist Implementierungsentscheidung.)"""
    n_max = n_max or max_positions(equity)
    return (equity / n_max) * first_tranche / price


PYRAMID_TRANCHES = [0.5, 0.3, 0.2]


def pyramid_signal(pos: Position, close: float) -> bool:
    """BUY-07: Nachkauf, wenn +2..3 % über Einstand und nicht > 5 % über Pivot."""
    ep = P("canslim_params", "entry", default={})
    lo, _ = ep.get("pyramid_first_add_trigger_pct", [2.0, 3.0])
    if pos.adds >= len(PYRAMID_TRANCHES) - 1:
        return False
    ref = pos.pivot or pos.entry_price
    return close >= pos.entry_price * (1 + lo / 100) and close <= ref * (1 + ep.get("max_chase_above_pivot_pct", 5) / 100)


def tight_stop_pct(market_state: str) -> float | None:
    """LOSS-03: Stop-Abstand in % bei bärischen Bedingungen, None im bestätigten Aufwärtstrend."""
    ix = P("implementation", "exit", default={})
    if market_state == "uptrend_under_pressure":
        return ix.get("tight_stop_pct_under_pressure", 4)
    if market_state == "correction":
        return ix.get("tight_stop_pct_correction", 3)
    return None


def evaluate_exit(pos: Position, daily: pd.DataFrame, weekly: pd.DataFrame | None = None,
                  market_state: str = "confirmed_uptrend") -> tuple[str | None, list[str]]:
    """daily: Indikator-DataFrame der Aktie bis einschließlich heute.
    market_state: Marktzustand nach Schluss von heute (für LOSS-03).
    Rückgabe: (exit_grund | None, warnungen). Ausführung erfolgt am nächsten Handelstag."""
    ex = P("canslim_params", "exit_profit", default={})
    el = P("canslim_params", "exit_loss", default={})
    today = daily.iloc[-1]
    d = daily.index[-1]
    close, low = float(today["close"]), float(today["low"])
    warnings: list[str] = []
    since = daily.loc[pos.entry_date:]
    pos.max_close = max(pos.max_close or pos.entry_price, float(since["close"].max()))
    gain = (close / pos.entry_price - 1) * 100
    max_gain = (pos.max_close / pos.entry_price - 1) * 100
    weeks_held = (d - pos.entry_date).days / 7

    # --- 8-Wochen-Regel aktivieren (PROFIT-02)
    rule = ex.get("eight_week_rule", {})
    if (pos.eight_week_hold_until is None and weeks_held <= rule.get("trigger_within_weeks", 3)
            and max_gain >= rule.get("trigger_gain_pct", 20)):
        pos.eight_week_hold_until = pos.entry_date + pd.Timedelta(weeks=rule.get("hold_weeks_from_buy", 8))
        pos.notes.append(f"{d.date()}: 8-Wochen-Regel aktiv bis {pos.eight_week_hold_until.date()}")
    in_hold = pos.eight_week_hold_until is not None and d < pos.eight_week_hold_until

    # --- Stops
    if pos.stop is None:
        pos.stop = initial_stop(pos.entry_price, market_state == "correction")
    # Erst gegen den Stop prüfen, der HEUTE aktiv war; danach ggf. für morgen anheben.
    if low <= pos.stop:
        return ("LOSS-01_stop" if pos.stop < pos.entry_price else "LOSS-10_breakeven"), warnings
    if max_gain >= el.get("breakeven_rule_trigger_gain_pct", 15):
        pos.stop = max(pos.stop, pos.entry_price)          # LOSS-10 (gilt ab morgen)
    tight = tight_stop_pct(market_state)
    if tight is not None:                                   # LOSS-03 (gilt ab morgen)
        pos.stop = max(pos.stop, round(pos.entry_price * (1 - tight / 100), 4))
        if close <= pos.stop:
            return "LOSS-03_tight_stop", warnings

    # --- Gewinnmitnahme (PROFIT-01). Hat die 8-Wochen-Regel gegriffen, gilt danach PROFIT-03:
    # kein festes Ziel, sondern Halten bis zu einem technischen Verkaufssignal.
    if not in_hold and pos.eight_week_hold_until is None:
        if gain >= ex.get("standard_take_profit_pct", [20, 25])[0]:
            return "PROFIT-01_target", warnings

    # --- Technische Verkaufssignale nach längerem Lauf
    if weeks_held >= 18 and len(daily) >= 2:
        prev = daily.iloc[-2]
        if today["open"] > prev["high"] and today["low"] > prev["high"]:
            return "SELL-03_exhaustion_gap", warnings
    if len(since) > 20:
        up = since["daily_pct"].iloc[1:]
        if today["daily_pct"] > 0 and today["daily_pct"] >= up.max():
            warnings.append("SELL-01_largest_up_day")
        if today["volume"] >= since["volume"].max():
            warnings.append("SELL-02_heaviest_volume")
    # BRK-05/06 sprechen vom WOCHENSCHLUSS: nur abgeschlossene Wochen (Label = Freitag <= heute).
    # Die laufende Woche hätte sonst den Kurs vom Mittwoch als "Wochenschluss" und 3 Tage Volumen.
    if weekly is not None:
        weekly = weekly[weekly.index <= d]
    if weekly is not None and len(weekly) >= 11 and not in_hold:
        wk = weekly.iloc[-1]
        if pd.notna(wk.get("sma10w")) and wk["close"] < wk["sma10w"] and wk["volume"] > wk["avg_vol10w"]:
            if gain > 0:  # nach Lauf; im Verlust greift ohnehin der Stop
                return "BRK-06_close_below_10w_on_volume", warnings
        weeks = el.get("living_below_10w_weeks", 8)
        below = (weekly["close"] < weekly["sma10w"]).iloc[-weeks:]
        if len(below) == weeks and below.all():          # die letzten 8 Wochenschlüsse alle darunter
            return "BRK-05_living_below_10w", warnings
    return None, warnings

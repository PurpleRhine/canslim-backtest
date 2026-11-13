"""Exit- und Positionsregeln (Regelwerk §6, §7, §10). Reine Rechenlogik, ohne Broker.

Implementiert in v0.1:
    LOSS-01   Stop 7-8 % unter Kaufpreis (Bärenmarkt: 3 %)
    LOSS-03   Markt unter Druck / in Korrektur: Stop auf 4 % bzw. 3 % unter Kaufpreis anheben
    LOSS-10   Breakeven: nach ~+15 % (max. Gewinn) nie wieder ins Minus
    PROFIT-01 Gewinnmitnahme bei +20-25 %
    PROFIT-02 8-Wochen-Regel: +20 % innerhalb 3 Wochen -> 8 Wochen halten
    PROFIT-03 / HOLD-01: nach der 8-Wochen-Regel KEIN festes Gewinnziel mehr; der Leader wird
              gehalten, bis ein technisches Verkaufssignal (10-Wochen-Linie, Climax) greift
    WEAK-06   RS Rating < 70
    SELL-03   Exhaustion Gap (nach langem Lauf, >= 18 Wochen)
    SELL-04   Climax-Run: 7 von 8 / 8 von 10 Tagen up und größte Wochen-Range seit Kauf (nach langem Lauf)
    SELL-05   Railroad Tracks: zwei große Wochen mit sehr hohem Volumen ohne Fortschritt (nach langem Lauf)
    BRK-04    200-Tage-Linie dreht nach langem Anstieg nach unten
    BRK-06    Wochenschluss unter 10-Wochen-Linie bei überdurchschnittlichem Volumen
    BRK-05    8+ Wochen unter 10-Wochen-Linie
    Schalter (implementation.exit, Regelwerk §12.1): V7 eigener Stop-Abstand, V8 Zeit-Ausstieg (TIME-01),
              V9 große Gewinner erst unter der 30-Wochen-Linie (BRK-30W), V10 Vergleichsmodus "nur halten"
    Warnungen: SELL-01 größter Tagesanstieg, SELL-02 größtes Volumen seit Kauf, SELL-10 >= 70 % über der
              200-Tage-Linie, WEAK-05 >= 12 % unter dem Hoch seit Kauf
    BUY-07    Pyramiding-Trigger (+2-3 %), jeder Nachkauf kleiner (Größen: implementation.portfolio)
Offen: Kanallinie (SELL-09), Gruppen-Wash-over (G-07), Split-Run-up (SELL-07), Late-stage-Bases (WEAK-03).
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
    entry_reason: str = "breakout"  # breakout | swap | reentry | adopted
    bear_stop: float | None = None  # C6: zuletzt vom Bärenmarkt-Stop gesetzter Kurs (None = nie angehoben)


BEAR_STOP_REASON = "LOSS-BEAR_stop"


def bear_stop_active(pos: Position) -> bool:
    """C6: Der aktive Stop stammt vom Bärenmarkt-Stop (keine andere Regel hat ihn seither höher gesetzt)."""
    return pos.bear_stop is not None and pos.stop is not None and pos.stop <= pos.bear_stop


def initial_stop(entry_price: float, bear: bool = False) -> float:
    el = P("canslim_params", "exit_loss", default={})
    own = P("implementation", "exit", "stop_loss_pct", default=None)      # V7: eigener Stop-Abstand
    pct = el.get("bear_market_max_loss_pct", 3) if bear else (own if own else el.get("max_loss_pct", 8))
    return round(entry_price * (1 - pct / 100), 4)


def max_positions(equity: float) -> int:
    """PF-01: Anzahl Positionen abhängig vom Kapital (Buch), gedeckelt auf implementation.portfolio.max_positions
    (A2: bei 20 % je Erstkauf passen höchstens 5 Positionen ins Konto)."""
    if equity <= 3_000:
        n = 2
    elif equity <= 20_000:
        n = 3
    elif equity <= 200_000:
        n = 5
    elif equity <= 1_000_000:
        n = 6
    else:
        n = 7
    return min(n, int(P("implementation", "portfolio", "max_positions", default=5)))


def buy_pct(adds_done: int | None) -> float:
    """Anteil am Kapital für einen Kauf: None = Erstkauf (A1), 0/1 = erster/zweiter Nachkauf (A3)."""
    pf = P("implementation", "portfolio", default={})
    if adds_done is None:
        return float(pf.get("first_buy_pct", 20))
    adds = pf.get("add_pcts", [10, 5])
    return float(adds[adds_done]) if adds_done < len(adds) else 0.0


def pyramid_signal(pos: Position, close: float) -> bool:
    """BUY-07: Nachkauf, wenn +2..3 % über Einstand und nicht > 5 % über Pivot; höchstens so viele
    Nachkäufe wie implementation.portfolio.add_pcts Einträge hat."""
    ep = P("canslim_params", "entry", default={})
    lo, _ = ep.get("pyramid_first_add_trigger_pct", [2.0, 3.0])
    if pos.adds >= len(P("implementation", "portfolio", "add_pcts", default=[10, 5])):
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


def climax_run(daily: pd.DataFrame, weekly: pd.DataFrame, since: pd.Timestamp) -> bool:
    """SELL-04: 7 von 8 bzw. 8 von 10 Tagen up UND die Wochen-Range der laufenden Woche ist größer als
    jede Wochen-Range seit Beginn des Laufs (§12: Lauf-Beginn = Kauf)."""
    pairs = P("canslim_params", "exit_signals", "climax_up_days", default=[[7, 8], [8, 10]])
    up = daily["close"].diff() > 0
    if not any(len(daily) > n and up.iloc[-n:].sum() >= k for k, n in pairs):
        return False
    w = weekly[weekly.index >= since - pd.Timedelta(days=6)]
    rng = w["high"] - w["low"]
    return len(rng) >= 4 and rng.iloc[-1] > rng.iloc[:-1].max()


def railroad_tracks(weekly: pd.DataFrame) -> bool:
    """SELL-05 auf abgeschlossenen Wochen: zwei Wochen mit ähnlich großer Range und sehr hohem Volumen,
    die zweite schließt kaum höher als die erste (Schwellen: implementation.exit, Regelwerk §12.1)."""
    ix = P("implementation", "exit", default={})
    if len(weekly) < 13:
        return False
    w0, w1, w2 = weekly.iloc[-3], weekly.iloc[-2], weekly.iloc[-1]
    before = weekly.iloc[-12:-2]
    r1, r2 = w1["high"] - w1["low"], w2["high"] - w2["low"]
    big = ix.get("railroad_min_range_mult", 1.5) * float((before["high"] - before["low"]).median())
    heavy = ix.get("railroad_min_volume_mult", 1.5) * float(before["volume"].mean())
    return bool(w1["close"] > w0["close"]                                    # 1. Woche: Anstieg
                and min(r1, r2) >= big and min(r1, r2) >= ix.get("railroad_range_similarity", 0.75) * max(r1, r2)
                and min(w1["volume"], w2["volume"]) >= heavy
                and (w2["close"] / w1["close"] - 1) * 100 <= ix.get("railroad_max_close_gain_pct", 1.0))


def ma200_turns_down(daily: pd.DataFrame) -> bool:
    """BRK-04: 200-Tage-Linie fällt seit 20 Tagen, nachdem sie die Monate davor gestiegen ist."""
    rise = P("implementation", "exit", "brk04_prior_rise_days", default=126)
    s = daily["sma200"]
    if len(s) < rise + 21 or s.iloc[[-1, -21, -21 - rise]].isna().any():
        return False
    return bool(s.iloc[-1] < s.iloc[-21] and s.iloc[-21] > s.iloc[-21 - rise])


def evaluate_exit(pos: Position, daily: pd.DataFrame, weekly: pd.DataFrame | None = None,
                  market_state: str = "confirmed_uptrend",
                  rs_rating: float | None = None, bear_signal: bool = False) -> tuple[str | None, list[str]]:
    """daily: Indikator-DataFrame der Aktie bis einschließlich heute.
    market_state: Marktzustand nach Schluss von heute (für LOSS-03).
    rs_rating: aktuelles RS Rating (WEAK-06); None -> nicht geprüft.
    bear_signal: Bärenmarkt-Signal heute (manager.bear_signal_on, C6); wirkt nur mit exit.bear_stop_pct.
    Rückgabe: (exit_grund | None, warnungen). Ausführung erfolgt am nächsten Handelstag."""
    ex = P("canslim_params", "exit_profit", default={})
    xs = P("canslim_params", "exit_signals", default={})
    ix = P("implementation", "exit", default={})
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
    tighten = ix.get("tighten_stops_in_weak_market", True)                  # V3
    if pos.stop is None:
        pos.stop = initial_stop(pos.entry_price, tighten and market_state == "correction")
    # Erst gegen den Stop prüfen, der HEUTE aktiv war; danach ggf. für morgen anheben.
    if low <= pos.stop:
        if bear_stop_active(pos):
            return BEAR_STOP_REASON, warnings
        return ("LOSS-01_stop" if pos.stop < pos.entry_price else "LOSS-10_breakeven"), warnings
    bear_pct = ix.get("bear_stop_pct")                                       # C6 (gilt ab morgen, nie senken)
    if bear_pct and bear_signal:
        level = round(close * (1 - float(bear_pct) / 100), 4)
        if level > pos.stop:
            pos.stop = pos.bear_stop = level
    max_weeks = ix.get("max_hold_weeks")                                     # V8: Zeit-Ausstieg
    if max_weeks and weeks_held >= max_weeks:
        return "TIME-01_max_hold", warnings
    if ix.get("exit_mode", "rules") == "time_only":                          # V10: Vergleich "nur halten"
        return None, warnings
    if max_gain >= el.get("breakeven_rule_trigger_gain_pct", 15):
        pos.stop = max(pos.stop, pos.entry_price)          # LOSS-10 (gilt ab morgen)
    tight = tight_stop_pct(market_state) if tighten else None
    if tight is not None:                                   # LOSS-03 (gilt ab morgen)
        pos.stop = max(pos.stop, round(pos.entry_price * (1 - tight / 100), 4))
        if close <= pos.stop:
            return "LOSS-03_tight_stop", warnings

    # --- Gewinnmitnahme (PROFIT-01). Hat die 8-Wochen-Regel gegriffen, gilt danach PROFIT-03:
    # kein festes Ziel, sondern Halten bis zu einem technischen Verkaufssignal.
    if not in_hold and pos.eight_week_hold_until is None and ix.get("profit_target", True):   # V4
        if gain >= ex.get("standard_take_profit_pct", [20, 25])[0]:
            return "PROFIT-01_target", warnings

    # --- Schwache Aktion (WEAK-06): Leader fallen nicht unter RS 70
    sell_rs = P("canslim_params", "L_leader", "rs_rating_sell_below", default=70)
    if not in_hold and rs_rating is not None and pd.notna(rs_rating) and rs_rating < sell_rs:
        return "WEAK-06_rs_below_70", warnings

    # --- Technische Verkaufssignale nach längerem Lauf (§7.3). Ohne Stage-Zählung gilt der Wert für
    # 1st/2nd-stage-Bases (18 Wochen); Late-stage-Bases (12 Wochen) sind noch nicht erkannt.
    # BRK-/SELL-05-Wochensignale nur auf abgeschlossenen Wochen (Label = Freitag <= heute): die laufende
    # Woche hätte sonst den Kurs vom Mittwoch als "Wochenschluss" und 3 Tage Volumen.
    done_weeks = weekly[weekly.index <= d] if weekly is not None else None
    extended = weeks_held >= ix.get("extended_min_weeks", xs.get("extended_min_weeks_early_stage", 18))
    if extended and len(daily) >= 2:
        prev = daily.iloc[-2]
        if today["open"] > prev["high"] and today["low"] > prev["high"]:
            return "SELL-03_exhaustion_gap", warnings
        if weekly is not None and climax_run(daily, weekly, pos.entry_date):
            return "SELL-04_climax_run", warnings
        if done_weeks is not None and railroad_tracks(done_weeks):
            return "SELL-05_railroad_tracks", warnings
        # BRK-04 nur nach langem Lauf seit Kauf: in einer tiefen, langen Base kann die 200-Tage-Linie
        # schon vor dem Breakout drehen – das ist kein Verkaufssignal für eine frische Position.
        if ma200_turns_down(daily):
            return "BRK-04_200d_turns_down", warnings
    if len(since) > 20:
        up = since["daily_pct"].iloc[1:]
        if today["daily_pct"] > 0 and today["daily_pct"] >= up.max():
            warnings.append("SELL-01_largest_up_day")
        if today["volume"] >= since["volume"].max():
            warnings.append("SELL-02_heaviest_volume")
    if pd.notna(today.get("sma200")) and (close / today["sma200"] - 1) * 100 >= xs.get("above_200d_ma_pct", [70])[0]:
        warnings.append("SELL-10_far_above_200d")
    if (1 - close / pos.max_close) * 100 >= xs.get("decline_from_peak_sell_pct", [12])[0]:
        warnings.append("WEAK-05_decline_from_peak")
    weekly = done_weeks
    long_after = ix.get("long_trail_after_gain_pct")                         # V9: große Gewinner länger halten
    if long_after is not None and max_gain >= long_after and weekly is not None and not in_hold:
        n30 = int(ix.get("long_trail_weeks", 30))
        ma30 = weekly["close"].rolling(n30, min_periods=n30).mean()
        if len(weekly) and pd.notna(ma30.iloc[-1]) and weekly["close"].iloc[-1] < ma30.iloc[-1]:
            return "BRK-30W_close_below_30w", warnings
        return None, warnings                                                # 10-Wochen-Regeln gelten nicht mehr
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

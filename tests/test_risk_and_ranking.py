import numpy as np
import pandas as pd

from canslim.screen.ranking import is_buy_candidate, rank
from canslim.screen.technicals import add_indicators
from canslim.trading.risk import Position, evaluate_exit, initial_stop, pyramid_signal


def _ind(closes, start="2024-01-01"):
    idx = pd.bdate_range(start, periods=len(closes))
    c = np.array(closes, dtype=float)
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    return add_indicators(df)


def test_initial_stop_8pct_and_bear_3pct():
    assert initial_stop(100) == 92.0
    assert initial_stop(100, bear=True) == 97.0


def test_tight_stop_when_market_under_pressure():
    # LOSS-03: -5 % ist im bestätigten Aufwärtstrend ok, unter Druck (Stop 4 %) nicht mehr
    ind = _ind([100] * 5 + [95])
    p = Position("X", ind.index[0], 100.0, 10)
    assert evaluate_exit(p, ind, market_state="confirmed_uptrend")[0] is None
    p2 = Position("X", ind.index[0], 100.0, 10)
    assert evaluate_exit(p2, ind, market_state="uptrend_under_pressure")[0] == "LOSS-03_tight_stop"
    assert p2.stop == 96.0


def test_tight_stop_never_lowers_breakeven_stop():
    ind = _ind([100, 110, 116, 114, 112])
    p = Position("X", ind.index[0], 100.0, 10)
    evaluate_exit(p, ind, market_state="correction")
    assert p.stop == 100.0      # LOSS-10 (Breakeven) bleibt über dem 3-%-Stop


def test_stop_hit():
    ind = _ind([100] * 5 + [91])
    p = Position("X", ind.index[0], 100.0, 10)
    reason, _ = evaluate_exit(p, ind)
    assert reason == "LOSS-01_stop"


def test_eight_week_rule_blocks_profit_taking():
    closes = [100, 105, 112, 121, 123]              # +21 % in < 1 Woche
    ind = _ind(closes)
    p = Position("X", ind.index[0], 100.0, 10)
    reason, _ = evaluate_exit(p, ind)
    assert reason is None and p.eight_week_hold_until is not None


def test_profit_target_without_fast_move():
    closes = list(np.linspace(100, 121, 40))         # +21 % über 8 Wochen -> normale Gewinnmitnahme
    ind = _ind(closes)
    p = Position("X", ind.index[0], 100.0, 10)
    reason, _ = evaluate_exit(p, ind)
    assert reason == "PROFIT-01_target"


def test_pyramid_trigger():
    p = Position("X", pd.Timestamp("2024-01-01"), 100.0, 10, pivot=99.0)
    assert pyramid_signal(p, 102.5)
    assert not pyramid_signal(p, 104.5)  # > 5 % über Pivot


def test_rank_tiers():
    must = {k: True for k in ["U-universe", "C-02", "A-01", "A-05", "L-01", "B-02", "B-01", "G-05"]}
    should = {"C-03": True, "C-07": True, "A-02": True, "L-01bull": True}
    assert rank({**must, **should}).tier == "A"
    assert rank({**must, "C-03": False, "C-07": False, "A-02": True}).tier == "B"
    assert rank({**must, "C-02": False}).tier == "C"
    assert rank({**must, "C-02": False, "A-05": False}).tier == "-"
    assert rank({**must, "A-05": None}).must_missing == ["A-05"]


def test_missing_must_caps_tier_unless_allowed():
    must = {k: True for k in ["U-universe", "C-02", "A-01", "A-05", "L-01", "B-02", "B-01", "G-05"]}
    r = rank({**must, "C-02": None, "A-01": None})
    assert r.tier == "C" and r.incomplete
    assert rank({**must, "C-02": None}, allow_missing_must=True).tier in ("A", "B")


def test_buy_candidate_only_in_confirmed_uptrend():
    assert is_buy_candidate("A", "near_pivot", "confirmed_uptrend")
    assert not is_buy_candidate("A", "near_pivot", "uptrend_under_pressure")
    assert not is_buy_candidate("A", "near_pivot", "correction")


def _ind_days(closes, volumes, start="2025-01-06"):          # 2025-01-06 ist ein Montag
    idx = pd.bdate_range(start, periods=len(closes))
    c = np.asarray(closes, dtype=float)
    df = pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c,
                       "volume": np.asarray(volumes, dtype=float)}, index=idx)
    return add_indicators(df)


def test_weekly_exit_waits_for_the_weekly_close():
    from canslim.screen.technicals import weekly

    # 24 volle Wochen Anstieg 50 -> 100, dann Mo-Mi Rutsch auf 88 mit 5-fachem Volumen
    closes = list(np.linspace(50, 100, 120)) + [95, 91, 88]
    ind = _ind_days(closes, [1e6] * 120 + [5e6] * 3)
    pos = Position("X", ind.index[0], 80.0, 10, stop=70.0)     # +10 %: kein Gewinnziel, kein Stop
    wed = ind.index[-1]
    assert wed.weekday() == 2
    reason, _ = evaluate_exit(pos, ind, weekly(ind[["open", "high", "low", "close", "volume"]]))
    assert reason is None                                     # Mittwoch: noch kein Wochenschluss
    fri = _ind_days(closes + [88, 88], [1e6] * 120 + [5e6] * 5)
    pos = Position("X", fri.index[0], 80.0, 10, stop=70.0)
    reason, _ = evaluate_exit(pos, fri, weekly(fri[["open", "high", "low", "close", "volume"]]))
    assert reason == "BRK-06_close_below_10w_on_volume"       # Freitag: Wochenschluss unter 10-Wochen-Linie


def test_living_below_10w_needs_the_latest_weeks_below():
    from canslim.screen.technicals import weekly

    # 20 Wochen Anstieg, 8 Wochen Abwärts unter der 10-Wochen-Linie, dann eine Woche kräftig darüber
    closes = list(np.linspace(50, 120, 100)) + list(np.linspace(118, 60, 60)) + [62, 75, 95, 105, 110]
    ind = _ind_days(closes, [1e6] * len(closes))
    w = weekly(ind[["open", "high", "low", "close", "volume"]])
    below = w["close"] < w["sma10w"]
    assert below.iloc[-9:-1].all() and not below.iloc[-1]    # 8 Wochen darunter, letzte Woche darüber
    pos = Position("X", ind.index[100], 100.0, 10, stop=40.0)  # 13 Wochen, +10 %: kein Ziel, kein SELL-03
    reason, _ = evaluate_exit(pos, ind, w)
    assert reason != "BRK-05_living_below_10w"                # zurück über der Linie -> kein BRK-05


def test_breakout_requires_crossing_the_pivot_today():
    from canslim.screen.bases import breakout_signal

    base = [97.0] * 100
    crossing = _ind_days(base + [102.0], [1e6] * 100 + [3e6])
    assert breakout_signal(crossing, 100.0)
    already_out = _ind_days(base + [101.0, 102.0], [1e6] * 101 + [3e6])   # Ausbruch gestern ohne Volumen
    assert not breakout_signal(already_out, 100.0)
    low_volume = _ind_days(base + [102.0], [1e6] * 100 + [1.2e6])
    assert not breakout_signal(low_volume, 100.0)                          # BUY-03: < +40 % Volumen
    too_far = _ind_days(base + [106.0], [1e6] * 100 + [3e6])
    assert not breakout_signal(too_far, 100.0)                             # BUY-04: > 5 % über Pivot

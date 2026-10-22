"""F1–F3: Ausnahmen zu A-01 (A-04, A-09, A-10), A-05 bei negativem Eigenkapital/Vorsteuermarge, C-02 bei Turnaround."""

import pandas as pd

from canslim.screen.fundamentals import a01_paths, evaluate_fundamentals

Q = pd.date_range("2021-03-31", periods=16, freq="QE")
Y = pd.date_range("2019-12-31", periods=6, freq="YE")


def _q(values):
    return pd.Series(values, index=Q[len(Q) - len(values):], dtype=float)


def _y(values):
    return pd.Series(values, index=Y[len(Y) - len(values):], dtype=float)


def test_a01_rising_and_one_down_year_with_new_record():
    assert a01_paths(_y([1, 2, 3, 4]), _q([]), _q([])) == (True, "rising")
    # 5 Jahre: ein Minusjahr (3 -> 2,5), danach Rekord (4 > 3) und letztes Jahr Rekord -> A-04
    assert a01_paths(_y([1, 3, 2.5, 4, 5]), _q([]), _q([])) == (True, "one_down_year")
    # Folgejahr ohne neuen Rekord -> nein
    assert a01_paths(_y([1, 3, 2.5, 2.8, 3.5]), _q([]), _q([])) == (False, None)
    # zwei Minusjahre -> nein
    assert a01_paths(_y([3, 2, 4, 3, 5]), _q([]), _q([])) == (False, None)


def test_a01_turnaround_needs_annual_growth_sharp_recovery_and_ttm_high():
    y = _y([2.0, 1.0, 0.5, 0.6, 0.8])                       # nicht steigend, zwei Minusjahre
    q = _q([0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.6, 0.7])   # letzte 2 Quartale +200/+250 %
    assert a01_paths(y, q, _q([]))[0] is False                # TTM 1,7 < bisheriges Hoch 2,0
    q2 = _q([0.3, 0.3, 0.3, 0.3, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.7, 0.9])
    assert a01_paths(y, q2, _q([])) == (True, "turnaround")
    flat = _y([2.0, 1.0, 0.5, 0.6, 0.62])                      # Jahreswachstum nur +3 %
    assert a01_paths(flat, q2, _q([]))[0] is False


def test_a01_young_company_with_strong_eps_and_sales_growth():
    y = _y([0.5, 1.2])                                         # nur 2 Geschäftsjahre
    q = _q([0.1, 0.12, 0.15, 0.2, 0.3, 0.35, 0.4, 0.5])
    rev = _q([10, 11, 12, 13, 16, 18, 20, 22])
    assert a01_paths(y, q, rev) == (True, "turnaround")       # erfüllt schon den Turnaround-Weg (A-09)
    assert a01_paths(_y([1.2]), q, rev) == (True, "ipo")      # 1 Geschäftsjahr: nur der IPO-Weg (A-10)
    weak_rev = _q([10, 11, 12, 13, 11, 12, 13, 14])
    assert a01_paths(_y([1.2]), q, weak_rev) == (False, None)
    loss = _q([0.1, 0.12, 0.15, 0.2, 0.3, -0.1, 0.4, 0.5])     # ein Verlustquartal reicht schon nicht
    assert a01_paths(_y([1.2]), loss, rev) == (False, None)
    assert a01_paths(_y([1.2]), _q([0.3, 0.4]), _q([10, 11])) == (None, None)   # zu wenig Quartale: nicht prüfbar


def test_c02_turnaround_and_still_losing():
    y = _y([1, 2, 3, 4])
    r = evaluate_fundamentals(_q([-0.2, -0.1, 0.1, 0.2, 0.3]), _q([1, 1, 1, 1, 1]), y)
    assert r.checks["C-02"] is True and r.metrics["eps_q_turnaround"]      # Vorjahr Verlust, jetzt Gewinn
    r = evaluate_fundamentals(_q([-0.2, -0.1, 0.1, 0.2, -0.1]), _q([1, 1, 1, 1, 1]), y)
    assert r.checks["C-02"] is False                                         # heute Verlust
    r = evaluate_fundamentals(_q([0.2]), _q([1]), y)
    assert r.checks["C-02"] is None                                          # kein Vorjahresquartal


def test_c02_uses_the_latest_quarter_only():
    q = pd.Series([1.0, 1.0, 1.0, 1.0, 2.0, 1.1], index=list(Q[:5]) + [Q[5] + pd.Timedelta(days=50)])
    r = evaluate_fundamentals(q, q, _y([1, 2, 3, 4]))
    assert r.checks["C-02"] is None          # letztes Quartal hat kein passendes Vorjahresquartal -> nicht das ältere nehmen


def test_a05_negative_equity_and_pretax_margin():
    q, y = _q([1, 1, 1, 1, 1.3]), _y([1, 2, 3, 4])
    r = evaluate_fundamentals(q, q, y, net_income_ttm=500.0, equity=-200.0)
    assert r.checks["A-05"] is True and r.metrics["a05_path"] == "negative_equity"
    r = evaluate_fundamentals(q, q, y, net_income_ttm=-5.0, equity=-200.0)
    assert r.checks["A-05"] is False
    r = evaluate_fundamentals(q, q, y, net_income_ttm=10.0, equity=100.0, pretax_ttm=30.0, revenue_ttm=100.0)
    assert r.checks["A-05"] is True and r.metrics["a05_path"] == "pretax_margin"       # ROE 10 %, Marge 30 %
    r = evaluate_fundamentals(q, q, y, net_income_ttm=10.0, equity=100.0, pretax_ttm=12.0, revenue_ttm=100.0)
    assert r.checks["A-05"] is False

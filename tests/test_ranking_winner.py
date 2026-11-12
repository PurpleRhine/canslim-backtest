"""C5 / Fahrplan 5: Rangfolge der Watchlist-Käufe über den Punktwert winner_v1 (Regelwerk §12.1, V13)."""

import numpy as np
import pandas as pd
import pytest

from canslim.config import P
from canslim.trading.manager import Portfolio, manage_day, winner_score
from test_fund_rules import DAYS, Broker, _breakout, _buys, _flat, _watch


@pytest.fixture
def entry(monkeypatch):
    return lambda k, v: monkeypatch.setitem(P("implementation", "entry"), k, v)


@pytest.fixture
def ranking(monkeypatch):
    return lambda k, v: monkeypatch.setitem(P("implementation", "ranking"), k, v)


# Gewinner-Profil (Cup, building, tiefe Base, RS hoch, weit unter Pivot) gegen Flat Base kurz vor dem Pivot.
# Nach dem alten Schlüssel (Tier, RS, Gruppenrang) kommt FLAT zuerst (Tier A).
ROWS = [
    {"symbol": "FLAT", "tier": "A", "timing": "near_pivot", "rs_rating": 95, "group_rank": 1,
     "base_type": "flat_base", "base_depth_pct": 10.0, "pct_from_pivot": -2.0},
    {"symbol": "MID", "tier": "B", "timing": "near_pivot", "rs_rating": 92, "group_rank": 2,
     "base_type": "cup_with_handle", "base_depth_pct": 20.0, "pct_from_pivot": -4.0},
    {"symbol": "CUP", "tier": "B", "timing": "building", "rs_rating": 99, "group_rank": 3,
     "base_type": "cup_no_handle", "base_depth_pct": 30.0, "pct_from_pivot": -12.0},
]


def _order_of_buys(rows, today=DAYS[259]):
    ind = {r["symbol"]: _flat(100.0) for r in rows}
    b = Broker()
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch(rows), today)
    return [o[1] for o in _buys(b)]


def test_default_is_unchanged_and_keeps_old_order(entry):
    assert P("implementation", "ranking")["order"] == "default"
    entry("mode", "watchlist")
    assert _order_of_buys(ROWS) == ["FLAT", "CUP", "MID"]          # alt: Tier A zuerst, dann RS absteigend


def test_winner_v1_puts_winner_profile_first(entry, ranking):
    entry("mode", "watchlist")
    ranking("order", "winner_v1")
    assert _order_of_buys(ROWS) == ["CUP", "MID", "FLAT"]


def test_winner_score_values():
    s = winner_score(pd.DataFrame(ROWS))
    assert list(s.index) == [0, 1, 2]
    # Perzentil-Rang (Rang-1)/(n-1), Gleichstand = mittlerer Rang. CUP überall vorn, Base-Typ teilt es mit MID
    assert s[2] == pytest.approx((1 + 1 + 1 + 0.75 + 1) / 5)
    assert s[1] == pytest.approx((0 + 0.5 + 0.5 + 0.75 + 0.25) / 5)
    assert s[2] > s[1] > s[0]
    assert s[0] == pytest.approx((0.5 + 0 + 0 + 0 + 0.25) / 5)    # timing: zwei near_pivot teilen Rang 1,5 -> 0,25


def test_missing_values_are_neutral():
    rows = [dict(r) for r in ROWS]
    for r in rows:
        r["base_depth_pct"] = np.nan                                  # Merkmal fehlt überall -> 0,5 für alle
    rows[0]["pct_from_pivot"] = None
    rows[1]["base_type"] = None
    rows[2]["rs_rating"] = np.nan
    s = winner_score(pd.DataFrame(rows))
    assert s.notna().all() and ((s >= 0) & (s <= 1)).all()
    one = winner_score(pd.DataFrame([ROWS[0]]))                       # eine Zeile: jedes Merkmal neutral
    assert one.iloc[0] == pytest.approx(0.5)
    df = pd.DataFrame([{"symbol": "X", "tier": "A", "timing": "building"}])   # Spalten fehlen ganz
    assert winner_score(df).iloc[0] == pytest.approx(0.5)
    assert winner_score(pd.DataFrame()).empty


def test_winner_v1_missing_columns_do_not_break_buying(entry, ranking):
    entry("mode", "watchlist")
    ranking("order", "winner_v1")
    rows = [{"symbol": "AAA", "tier": "B", "timing": "building"}, {"symbol": "BBB", "tier": "A"}]
    # Base-Spalten fehlen ganz, RS gleich -> nur das Timing unterscheidet: AAA 0,6 vor BBB 0,4 (trotz Tier B)
    assert _order_of_buys(rows) == ["AAA", "BBB"]


def test_winner_v1_tie_uses_old_key(entry, ranking):
    entry("mode", "watchlist")
    ranking("order", "winner_v1")
    same = {"timing": "near_pivot", "rs_rating": 90, "base_type": "flat_base", "base_depth_pct": 10.0,
            "pct_from_pivot": -2.0}
    rows = [{"symbol": "BBB", "tier": "B", "group_rank": 1, **same},
            {"symbol": "AAA", "tier": "A", "group_rank": 5, **same}]
    assert _order_of_buys(rows) == ["AAA", "BBB"]                    # Gleichstand -> Tier A zuerst


def test_winner_v1_in_breakout_mode(ranking):
    rows = [dict(r) for r in ROWS]
    ind = {r["symbol"]: _breakout(100.0) for r in rows}
    b = Broker()
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch(rows), DAYS[259])
    assert [o[1] for o in _buys(b)] == ["FLAT", "CUP", "MID"]
    ranking("order", "winner_v1")
    b = Broker()
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch(rows), DAYS[259])
    assert [o[1] for o in _buys(b)] == ["CUP", "MID", "FLAT"]

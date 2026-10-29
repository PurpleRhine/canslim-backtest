"""Strategie Mini-ETF (implementation.strategy: etf, Regelwerk §12.2)."""

import pandas as pd
import pytest

from canslim.backtest.engine import BacktestConfig, run_backtest
from canslim.config import P
from canslim.data.prices import SyntheticPriceProvider
from canslim.pipeline.runs import demo_sic_map
from canslim.trading.etf import LAGGARD, TRAIL, manage_day_etf
from canslim.trading.manager import Portfolio
from test_fund_rules import DAYS, Broker, _buys, _flat, _ind, _pos, _watch

TODAY = DAYS[259]


@pytest.fixture
def etf(monkeypatch):
    return lambda k, v: monkeypatch.setitem(P("implementation", "etf"), k, v)


def _sells(b):
    return [o for o in b.orders if o[0] == "sell"]


def test_defaults_keep_the_canslim_strategy():
    assert P("implementation", "strategy") == "canslim"
    e = P("implementation", "etf")
    assert e["trailing_stop_pct"] == 30 and e["positions"] == 15 and e["probation_weeks"] == 13


def test_trailing_stop_30_pct_below_the_high_since_entry():
    ind = _ind([100.0] * 200 + [200.0] * 50 + [141.0] * 10)        # Hoch 200, jetzt −29,5 %
    pf = Portfolio(positions={"AAA": _pos("AAA", 100, 100.0, weeks_ago=20)})
    b = Broker(held={"AAA": (100, 100.0)})
    manage_day_etf(pf, b, {"AAA": ind}, None, TODAY)
    assert not _sells(b) and pf.positions["AAA"].max_close == 200.0  # Gewinner läuft weiter
    ind = _ind([100.0] * 200 + [200.0] * 50 + [139.0] * 10)        # −30,5 %
    b = Broker(held={"AAA": (100, 100.0)})
    pf = Portfolio(positions={"AAA": _pos("AAA", 100, 100.0, weeks_ago=20)})
    ev = manage_day_etf(pf, b, {"AAA": ind}, None, TODAY)
    assert _sells(b) == [("sell", "AAA", None, TRAIL)] and any(e.get("rule") == "ETF-01" for e in ev)


def test_trailing_stop_is_also_the_loss_limit():
    pf = Portfolio(positions={"AAA": _pos("AAA", 100, 100.0, weeks_ago=2)})
    b = Broker(held={"AAA": (100, 100.0)})
    manage_day_etf(pf, b, {"AAA": _flat(69.0)}, None, TODAY)
    assert _sells(b) == [("sell", "AAA", None, TRAIL)]


def test_laggard_only_after_probation_and_only_on_rebalance_day():
    spy = pd.Series(100.0, index=DAYS)
    spy.loc[TODAY - pd.Timedelta(weeks=8):] = 125.0               # SPY +25 % seit dem Kauf
    ind = {"AAA": _flat(105.0)}                                   # Aktie +5 %: 20 Punkte zurück
    for weeks, reb, sold in ((20, False, False), (8, True, False), (20, True, True)):
        pf = Portfolio(positions={"AAA": _pos("AAA", 100, 100.0, weeks_ago=weeks)})
        b = Broker(held={"AAA": (100, 100.0)})
        manage_day_etf(pf, b, ind, None, TODAY, index_close=spy, rebalance=reb)
        assert (_sells(b) == [("sell", "AAA", None, LAGGARD)]) is sold, (weeks, reb)


def test_laggard_rule_can_be_switched_off(etf):
    etf("laggard_vs_spy_pct", None)
    spy = pd.Series(100.0, index=DAYS)
    spy.iloc[-60:] = 150.0
    pf = Portfolio(positions={"AAA": _pos("AAA", 100, 100.0, weeks_ago=30)})
    b = Broker(held={"AAA": (100, 100.0)})
    manage_day_etf(pf, b, {"AAA": _flat(100.0)}, None, TODAY, index_close=spy, rebalance=True)
    assert not _sells(b)


def _many(n):
    rows = [{"symbol": f"S{i:02d}", "tier": "B", "rs_rating": 99 - i} for i in range(n)]
    rows[5]["tier"] = "A"                                         # Tier A zuerst
    return _watch(rows), {r["symbol"]: _flat(50.0) for r in rows}


def test_weekly_buys_fill_slots_from_the_top_equal_weight(etf):
    w, ind = _many(12)
    b = Broker(equity=150_000.0)
    pf = Portfolio()
    manage_day_etf(pf, b, ind, w, TODAY)
    assert not _buys(b)                                           # kein Termin: nichts kaufen
    manage_day_etf(pf, b, ind, w, TODAY, rebalance=True)
    buys = _buys(b)
    assert [o[1] for o in buys] == ["S05", "S00", "S01"]          # 3 je Woche, Rangfolge Tier, dann RS
    assert all(o[2] == int(10_000 // 51.5) and o[4] == pytest.approx(51.5) for o in buys)   # 150.000 / 15 Plätze
    etf("max_new_per_week", 20)
    etf("top_n", 4)
    b, pf = Broker(equity=150_000.0), Portfolio()
    manage_day_etf(pf, b, ind, w, TODAY, rebalance=True)
    assert len(_buys(b)) == 4                                     # nur aus den obersten 4


def test_no_buy_when_full_in_cooldown_or_group_full(etf):
    w, ind = _many(6)
    w["group"] = "G"
    etf("max_new_per_week", 10)
    b, pf = Broker(), Portfolio(exits={"S05": {"date": (TODAY - pd.Timedelta(weeks=1)).date().isoformat(),
                                               "reason": TRAIL}})
    manage_day_etf(pf, b, ind, w, TODAY, rebalance=True)
    assert [o[1] for o in _buys(b)] == ["S00", "S01", "S02"]      # S05 gesperrt, dann Gruppe voll (3)
    etf("positions", 2)
    b = Broker(held={"X": (10, 50.0), "Y": (10, 50.0)})
    pf = Portfolio(positions={"X": _pos("X", 10, 50.0), "Y": _pos("Y", 10, 50.0)})
    manage_day_etf(pf, b, {**ind, "X": _flat(50.0), "Y": _flat(50.0)}, w, TODAY, rebalance=True)
    assert not _buys(b)


def test_index_brake_blocks_etf_buys(monkeypatch):
    monkeypatch.setitem(P("implementation", "entry"), "index_brake", True)
    w, ind = _many(6)
    b = Broker()
    ev = manage_day_etf(Portfolio(), b, ind, w, TODAY, rebalance=True, index_brake=True)
    assert not _buys(b) and any(e.get("rule") == "V12" for e in ev)


def test_backtest_runs_with_the_etf_strategy(monkeypatch):
    monkeypatch.setitem(P("implementation"), "strategy", "etf")
    monkeypatch.setitem(P("implementation", "etf"), "positions", 8)
    bars = SyntheticPriceProvider(n_symbols=40, days=700).get_bars()
    idx = bars["SPY"].index
    res = run_backtest(bars, BacktestConfig(start=idx[300], end=idx[-1], allow_missing_must=True),
                       sic_map=demo_sic_map(list(bars)))
    assert len(res.trades) and set(res.trades["reason_in"]) == {"etf"} and res.positions.max() <= 8
    kinds = {e["type"] for day in res.journal for e in day["events"]}
    assert "stop_set" not in kinds and "buy_order" in kinds


def test_stocks_above_the_buy_zone_only_with_the_switch(etf, monkeypatch):
    monkeypatch.setitem(P("implementation"), "strategy", "etf")
    w = _watch([{"symbol": "JUMP", "tier": "A", "timing": "extended", "pct_from_pivot": 12.0},
                {"symbol": "NEAR", "tier": "B"}])
    ind = {"JUMP": _flat(112.0), "NEAR": _flat(100.0)}
    b = Broker()
    manage_day_etf(Portfolio(), b, ind, w, TODAY, rebalance=True)
    assert [o[1] for o in _buys(b)] == ["NEAR"]                   # Standard: über der Kaufzone fällt raus
    etf("include_extended", True)
    b = Broker()
    manage_day_etf(Portfolio(), b, ind, w, TODAY, rebalance=True)
    assert [o[1] for o in _buys(b)] == ["JUMP", "NEAR"]           # bleibt drin, Rangfolge wie immer (Tier A zuerst)


def test_market_order_instead_of_limit(etf):
    etf("limit_above_close_pct", None)
    w, ind = _many(6)
    b, pf = Broker(equity=150_000.0), Portfolio()
    manage_day_etf(pf, b, ind, w, TODAY, rebalance=True)
    buys = _buys(b)
    assert buys and all(o[4] is None for o in buys)               # ohne Limit: verfällt nicht nach Kurslücke
    assert all(o[2] == int(10_000 // 51.5) for o in buys)         # Größe mit 3 % Reserve
    assert all(pf.pending_buys[o[1]]["limit"] == pytest.approx(51.5) for o in buys)   # Cash-Reservierung


def test_engine_watchlist_keeps_extended_stocks_only_in_etf_mode(monkeypatch):
    from canslim.trading.etf import watch_timings

    assert watch_timings() == ["near_pivot", "building"]
    monkeypatch.setitem(P("implementation", "etf"), "include_extended", True)
    assert watch_timings() == ["near_pivot", "building"]          # Fondsregeln: unverändert
    monkeypatch.setitem(P("implementation"), "strategy", "etf")
    assert watch_timings() == ["near_pivot", "building", "extended"]

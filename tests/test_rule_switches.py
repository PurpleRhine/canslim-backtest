"""Schalter V1–V6 für die Varianten nach der Diagnose v2c_alles (Regelwerk §12.1)."""

import pandas as pd
import pytest

from canslim.config import P
from canslim.trading.manager import Portfolio, manage_day
from canslim.trading.risk import Position, evaluate_exit
from test_fund_rules import DAYS, Broker, _breakout, _buys, _flat, _pos, _watch


@pytest.fixture
def entry(monkeypatch):
    return lambda k, v: monkeypatch.setitem(P("implementation", "entry"), k, v)


@pytest.fixture
def exit_(monkeypatch):
    return lambda k, v: monkeypatch.setitem(P("implementation", "exit"), k, v)


@pytest.fixture
def pf_cfg(monkeypatch):
    return lambda k, v: monkeypatch.setitem(P("implementation", "portfolio"), k, v)


def test_book_defaults_are_unchanged():
    e, x, p = P("implementation", "entry"), P("implementation", "exit"), P("implementation", "portfolio")
    assert e["mode"] == "breakout" and e["market_states"] == ["confirmed_uptrend"]
    assert x["tighten_stops_in_weak_market"] and x["profit_target"]
    assert p["correction_cash_quota"] and not p["kill_switch_auto_resume"]


def test_watchlist_mode_buys_without_breakout_at_close_plus_3_pct(entry):
    ind, today = {"AAA": _flat(100.0)}, DAYS[259]                    # kein Ausbruch, kein Volumen
    w = _watch([{"symbol": "AAA", "tier": "B", "timing": "building", "pivot": 110.0}])
    b = Broker()
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, w, today)
    assert not _buys(b)                                               # Buch: kein Kaufsignal
    entry("mode", "watchlist")
    ev = manage_day(pf := Portfolio(), b, "confirmed_uptrend", ind, w, today)
    (_, sym, qty, reason, limit), = _buys(b)
    assert (sym, reason, limit) == ("AAA", "watchlist", pytest.approx(103.0)) and qty == int(20_000 // 103)
    assert pf.pending_buys["AAA"]["pivot"] == 110.0 and any(e.get("rule") == "V1" for e in ev)
    b = Broker()
    pf = Portfolio(exits={"AAA": {"date": today.date().isoformat(), "reason": "LOSS-01_stop"}})
    manage_day(pf, b, "confirmed_uptrend", ind, w, today)
    assert not _buys(b)                                               # nach Ausstieg: Sperrfrist


def test_market_states_switch_allows_buys_in_correction(entry):
    ind, w = {"AAA": _breakout()}, _watch([{"symbol": "AAA", "tier": "A"}])
    b = Broker()
    manage_day(Portfolio(), b, "correction", ind, w, DAYS[259])
    assert not _buys(b)
    entry("market_states", ["confirmed_uptrend", "uptrend_under_pressure", "correction"])
    manage_day(Portfolio(), b, "correction", ind, w, DAYS[259])
    assert _buys(b)


def _held(entry_price=100.0, weeks=2):
    return Position("AAA", DAYS[259] - pd.Timedelta(weeks=weeks), entry_price, 100, stop=entry_price * 0.92)


def test_stops_stay_at_8_pct_in_correction_when_tightening_is_off(exit_):
    ind = _flat(98.0)                                                 # −2 %
    pos = _held()
    evaluate_exit(pos, ind, market_state="correction")
    assert pos.stop == pytest.approx(97.0)                            # LOSS-03: 3 % unter Einstand
    exit_("tighten_stops_in_weak_market", False)
    pos = _held()
    evaluate_exit(pos, ind, market_state="correction")
    assert pos.stop == pytest.approx(92.0)
    p2 = Position("AAA", DAYS[250], 100.0, 100)                       # neuer Kauf in der Korrektur
    evaluate_exit(p2, ind, market_state="correction")
    assert p2.stop == pytest.approx(92.0)


def test_profit_target_switch(exit_):
    ind = _flat(125.0)
    assert evaluate_exit(_held(weeks=6), ind)[0] == "PROFIT-01_target"
    exit_("profit_target", False)
    assert evaluate_exit(_held(weeks=6), ind)[0] is None


def test_cash_quota_switch(pf_cfg):
    held = {"LOSE": (200, 102.0)}
    ind = {"LOSE": _flat(100.0)}
    pf_cfg("correction_cash_quota", False)
    b = Broker(equity=100_000.0, cash=0.0, held=held)
    manage_day(Portfolio({"LOSE": _pos("LOSE", 200, 102.0)}), b, "correction", ind, None, DAYS[259])
    assert not [o for o in b.orders if o[0] == "sell" and o[3] == "D2_cash_quota"]


def test_kill_switch_resumes_after_market_weakness(pf_cfg):
    pf_cfg("kill_switch_auto_resume", True)
    ind, w = {"AAA": _breakout()}, _watch([{"symbol": "AAA", "tier": "A"}])
    pf = Portfolio(equity_peak=140_000.0)
    manage_day(pf, Broker(equity=100_000.0), "confirmed_uptrend", ind, w, DAYS[259])
    assert pf.halted
    b = Broker(equity=100_000.0)
    manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert pf.halted and not _buys(b)                                 # ohne Schwächephase: bleibt gesperrt
    manage_day(pf, Broker(equity=100_000.0), "correction", ind, w, DAYS[259])
    b = Broker(equity=100_000.0)
    ev = manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert not pf.halted and pf.equity_peak == 100_000.0 and _buys(b)
    assert any(e["type"] == "kill_switch_resumed" for e in ev)

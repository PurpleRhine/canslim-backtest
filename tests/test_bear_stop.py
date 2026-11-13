"""C6: Bärenmarkt-Stop für gehaltene Positionen (implementation.exit.bear_stop_pct, Regelwerk §12.1).

Signal: SPY schließt unter seiner n-Tage-Linie und diese liegt tiefer als vor slope_days Handelstagen
(gleiche Logik wie die Notbremse V12). Bei Signal und gesetztem bear_stop_pct wird der Stop jeder gehaltenen
Position auf max(Stop, Schluss × (1 − x %)) angehoben, nie gesenkt; Ausstieg mit Grund LOSS-BEAR_stop.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

import canslim.backtest.engine as engine
import canslim.trading.manager as manager
from canslim.backtest.engine import BacktestConfig, run_backtest
from canslim.backtest.simbroker import SimBroker
from canslim.config import P
from canslim.data.prices import SyntheticPriceProvider
from canslim.trading.manager import Portfolio, bear_signal_on, index_brake_on, manage_day
from canslim.trading.risk import Position, evaluate_exit
from test_fund_rules import DAYS, Broker, _flat, _ind, _pos

TODAY = DAYS[259]


@pytest.fixture
def exit_(monkeypatch):
    return lambda k, v: monkeypatch.setitem(P("implementation", "exit"), k, v)


def _position(entry=100.0, stop=92.0, weeks_ago=4):
    p = Position("AAA", TODAY - pd.Timedelta(weeks=weeks_ago), entry, 100)
    p.stop = p.stop_sent = stop
    return p


# --- Schalter und Signal ---------------------------------------------------------------------------------

def test_defaults_keep_old_behaviour():
    x = P("implementation", "exit")
    assert x["bear_stop_pct"] is None
    assert x["bear_signal_sma_days"] == 200 and x["bear_signal_slope_days"] == 20


def test_bear_signal_same_logic_as_index_brake():
    idx = pd.bdate_range("2020-01-01", periods=300)
    up = pd.Series(np.arange(100, 400), dtype=float, index=idx)
    down = pd.Series(np.arange(400, 100, -1), dtype=float, index=idx)
    assert not bear_signal_on(up).any()
    s = bear_signal_on(down)
    assert not s.iloc[:219].any() and s.iloc[-1]                     # erst mit 200 + 20 Tagen Historie
    pd.testing.assert_series_equal(s, index_brake_on(down))          # Standard = Notbremse V12
    dip = up.copy()
    dip.iloc[-1] = 200.0                                             # unter der Linie, aber Linie steigt
    assert not bear_signal_on(dip).iloc[-1]


def test_bear_signal_uses_its_own_switches_not_index_brake(exit_, monkeypatch):
    idx = pd.bdate_range("2020-01-01", periods=120)
    down = pd.Series(np.arange(400, 280, -1), dtype=float, index=idx)
    assert not bear_signal_on(down).any()                            # 200 Tage Historie fehlen
    exit_("bear_signal_sma_days", 50)
    exit_("bear_signal_slope_days", 10)
    assert bear_signal_on(down).iloc[-1] and not bear_signal_on(down).iloc[:59].any()
    assert not index_brake_on(down).any()                            # Notbremse unverändert


def test_bear_signal_has_no_lookahead():
    idx = pd.bdate_range("2020-01-01", periods=320)
    c = pd.Series(np.r_[np.arange(100, 340), np.arange(340, 260, -1)], dtype=float, index=idx)
    full = bear_signal_on(c)
    for i in range(200, 320, 7):
        assert bool(bear_signal_on(c.iloc[: i + 1]).iloc[-1]) == bool(full.iloc[i])


# --- Stop in evaluate_exit -------------------------------------------------------------------------------

def test_switch_off_signal_on_changes_nothing():
    ind = _flat(110.0)
    a, b = _position(), _position()
    ra = evaluate_exit(a, ind, None, "confirmed_uptrend", None)
    rb = evaluate_exit(b, ind, None, "confirmed_uptrend", None, bear_signal=True)
    assert ra == rb and a.stop == b.stop == 92.0


def test_signal_raises_stop_to_8_pct_below_close(exit_):
    exit_("bear_stop_pct", 8)
    pos = _position()
    reason, _ = evaluate_exit(pos, _flat(110.0), None, "confirmed_uptrend", None, bear_signal=True)
    assert reason is None
    assert pos.stop == pytest.approx(110.0 * 0.92)


def test_bear_stop_is_never_lowered(exit_):
    exit_("bear_stop_pct", 8)
    pos = _position(stop=105.0)                                       # schon höher als 110 × 0,92 = 101,2
    evaluate_exit(pos, _flat(110.0), None, "confirmed_uptrend", None, bear_signal=True)
    assert pos.stop == 105.0
    pos = _position()
    evaluate_exit(pos, _flat(110.0), None, "confirmed_uptrend", None, bear_signal=True)
    ind = _ind([110.0] * 259 + [104.0])                               # Kurs fällt, Stop bleibt
    evaluate_exit(pos, ind, None, "confirmed_uptrend", None, bear_signal=True)
    assert pos.stop == pytest.approx(101.2)


def test_without_signal_stop_stays(exit_):
    exit_("bear_stop_pct", 8)
    a, b = _position(), _position()
    exit_("bear_stop_pct", None)
    ra = evaluate_exit(a, _flat(110.0), None, "confirmed_uptrend", None)
    exit_("bear_stop_pct", 8)
    rb = evaluate_exit(b, _flat(110.0), None, "confirmed_uptrend", None, bear_signal=False)
    assert ra == rb and a.stop == b.stop == 92.0


def test_exit_with_own_reason(exit_):
    exit_("bear_stop_pct", 8)
    pos = _position()
    evaluate_exit(pos, _flat(110.0), None, "confirmed_uptrend", None, bear_signal=True)
    ind = _ind([110.0] * 259 + [100.0])                               # Tief 99,5 <= Stop 101,2
    reason, _ = evaluate_exit(pos, ind, None, "confirmed_uptrend", None, bear_signal=False)
    assert reason == "LOSS-BEAR_stop"


def test_normal_stop_keeps_its_reason_after_other_rule_raises_it(exit_):
    exit_("bear_stop_pct", 8)
    pos = _position()
    evaluate_exit(pos, _flat(110.0), None, "confirmed_uptrend", None, bear_signal=True)
    pos.stop = 103.0                                                  # andere Regel hebt höher an
    ind = _ind([110.0] * 259 + [100.0])
    reason, _ = evaluate_exit(pos, ind, None, "confirmed_uptrend", None)
    assert reason == "LOSS-10_breakeven"


# --- manage_day, Broker, Abgleich ------------------------------------------------------------------------

def test_manage_day_sends_raised_stop_only_with_signal_and_switch(exit_):
    ind = {"AAA": _flat(110.0)}
    pf, b = Portfolio({"AAA": _pos("AAA", 100, 100.0, weeks_ago=4)}), Broker(held={"AAA": (100, 100.0)})
    manage_day(pf, b, "confirmed_uptrend", ind, None, TODAY, bear_signal=True)
    assert "AAA" not in b.stops and pf.positions["AAA"].stop == pytest.approx(92.0)   # Schalter aus
    exit_("bear_stop_pct", 8)
    manage_day(pf, b, "confirmed_uptrend", ind, None, TODAY, bear_signal=False)
    assert "AAA" not in b.stops                                       # kein Signal
    manage_day(pf, b, "confirmed_uptrend", ind, None, TODAY, bear_signal=True)
    assert b.stops["AAA"][1] == pytest.approx(101.2)


def test_simbroker_intraday_exit_has_own_reason(exit_):
    exit_("bear_stop_pct", 8)
    ind = _ind([110.0] * 260 + [100.0])
    sim = SimBroker(100_000.0, slippage_bps=0)
    sim._fill_buy("AAA", DAYS[200], 100, 100.0, "breakout")
    pf = Portfolio({"AAA": _pos("AAA", 100, 100.0, weeks_ago=4)})
    manage_day(pf, sim, "confirmed_uptrend", {"AAA": ind.loc[:TODAY]}, None, TODAY, bear_signal=True)
    assert sim.stops["AAA"]["price"] == pytest.approx(101.2)
    d = DAYS[260]
    sim.open_day(d, lambda s: ind.loc[d] if s == "AAA" else None)
    assert sim.trades[-1]["reason_out"] == "LOSS-BEAR_stop"
    manage_day(pf, sim, "confirmed_uptrend", {"AAA": ind}, None, d)
    assert pf.exits["AAA"]["reason"] == "LOSS-BEAR_stop"              # Abgleich (live: Stop beim Broker)


def test_simbroker_reasons_unchanged_without_switch():
    ind = _ind([100.0] * 260 + [90.0])
    sim = SimBroker(100_000.0, slippage_bps=0)
    sim._fill_buy("AAA", DAYS[200], 100, 100.0, "breakout")
    pf = Portfolio({"AAA": _pos("AAA", 100, 100.0, weeks_ago=4)})
    pf.positions["AAA"].stop_sent = None
    manage_day(pf, sim, "confirmed_uptrend", {"AAA": ind.loc[:TODAY]}, None, TODAY, bear_signal=True)
    d = DAYS[260]
    sim.open_day(d, lambda s: ind.loc[d] if s == "AAA" else None)
    assert sim.trades[-1]["reason_out"] == "LOSS-01_stop_intraday"


# --- Durchreichen im Backtest und im Live-Check ----------------------------------------------------------

def test_backtest_passes_bear_signal_of_each_day(monkeypatch):
    bars = SyntheticPriceProvider(n_symbols=8, days=400).get_bars()
    spy = bars["SPY"].index
    seen = {}
    real = engine.manage_day

    def spy_manage_day(pf, broker, state, daily, watch, d, *a, **kw):
        seen[d] = kw.get("bear_signal")
        return real(pf, broker, state, daily, watch, d, *a, **kw)

    monkeypatch.setattr(engine, "manage_day", spy_manage_day)
    cfg = BacktestConfig(start=spy[300], end=spy[-1], allow_missing_must=True)
    run_backtest(bars, cfg)
    expected = bear_signal_on(bars["SPY"]["close"].astype("float64"))
    assert seen and all(v is not None for v in seen.values())
    assert all(v == bool(expected.get(d, False)) for d, v in seen.items())


def test_daily_check_passes_bear_signal(monkeypatch):
    from canslim.pipeline import runs

    seen = {}

    def fake(*a, **kw):
        seen.update(kw)
        return []

    monkeypatch.setattr(manager, "manage_day", fake)
    out = runs.daily_check(as_of=date(2026, 11, 13), demo=True)       # Freitag: Handelstag in den Demo-Daten
    assert "note" not in out
    assert isinstance(seen.get("bear_signal"), bool)

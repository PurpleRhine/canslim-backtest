"""Schalter V1–V6 für die Varianten nach der Diagnose v2c_alles (Regelwerk §12.1)."""

import pandas as pd
import pytest

from canslim.config import P
from canslim.trading.manager import Portfolio, index_brake_on, manage_day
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


def test_new_switches_default_to_the_book():
    x = P("implementation", "exit")
    assert x["stop_loss_pct"] is None and x["max_hold_weeks"] is None
    assert x["long_trail_after_gain_pct"] is None and x["exit_mode"] == "rules"
    assert P("implementation", "entry")["index_brake"] is False


def test_own_stop_distance(exit_):
    from canslim.trading.risk import initial_stop

    assert initial_stop(100.0) == pytest.approx(92.0)
    exit_("stop_loss_pct", 20)
    assert initial_stop(100.0) == pytest.approx(80.0)
    pos = Position("AAA", DAYS[250], 100.0, 100)
    assert evaluate_exit(pos, _flat(85.0), market_state="confirmed_uptrend")[0] is None   # −15 %: noch drin
    assert pos.stop == pytest.approx(80.0)


def test_time_exit_after_n_weeks(exit_):
    ind = _flat(105.0)
    assert evaluate_exit(_held(weeks=30), ind)[0] is None
    exit_("max_hold_weeks", 26)
    assert evaluate_exit(_held(weeks=25), ind)[0] is None
    assert evaluate_exit(_held(weeks=26), ind)[0] == "TIME-01_max_hold"


def test_time_only_mode_ignores_all_other_sell_rules(exit_):
    ind = _flat(125.0)                                                  # +25 %: Gewinnziel wäre erreicht
    assert evaluate_exit(_held(weeks=6), ind)[0] == "PROFIT-01_target"
    exit_("exit_mode", "time_only")
    assert evaluate_exit(_held(weeks=6), ind)[0] is None
    exit_("max_hold_weeks", 26)
    assert evaluate_exit(_held(weeks=27), ind)[0] == "TIME-01_max_hold"


def _winner_falling_below_10w():
    """+100 % gelaufen, dann ein Wochenschluss unter der 10-Wochen-Linie mit Volumen, aber über der 30-Wochen-Linie."""
    import numpy as np

    c = list(np.linspace(100, 220, 230)) + [205] * 30          # zuletzt unter der 10-Wochen-Linie
    v = [1e6] * 255 + [3e6] * 5                                # mit überdurchschnittlichem Volumen
    from test_fund_rules import _ind

    ind = _ind(c, v)
    return ind, Position("AAA", ind.index[5], 100.0, 100, stop=100.0)


def test_big_winners_get_the_30_week_line(exit_):
    from canslim.screen.technicals import weekly

    ind, pos = _winner_falling_below_10w()
    wk = weekly(ind[["open", "high", "low", "close", "volume"]])
    exit_("profit_target", False)
    assert evaluate_exit(pos, ind, wk)[0] == "BRK-06_close_below_10w_on_volume"
    exit_("long_trail_after_gain_pct", 50)
    ind, pos = _winner_falling_below_10w()
    assert evaluate_exit(pos, ind, wk)[0] is None                    # über der 30-Wochen-Linie: halten
    ind2 = ind.copy()
    ind2.loc[ind2.index[-6:], ["open", "high", "low", "close"]] = 120.0   # deutlich unter die 30-Wochen-Linie
    wk2 = weekly(ind2[["open", "high", "low", "close", "volume"]])
    pos.stop = 100.0
    assert evaluate_exit(pos, ind2, wk2)[0] == "BRK-30W_close_below_30w"


# --------------------------------------------------------------------------- V11 Tausch von Verlierern
def _full_book(gains: dict[str, float]):
    """5 volle Positionen à 100 $ Einstand; gains: Symbol -> heutiger Kurs in % zum Einstand."""
    held = {s: (200, 100.0) for s in gains}
    pf = Portfolio({s: _pos(s, 200, 100.0, stop=80.0) for s in gains})    # Stop −20 % wie in v4/v5
    ind = {s: _flat(100.0 * (1 + g / 100)) for s, g in gains.items()}
    return pf, held, ind


def _swap_setup(pf_cfg, entry):
    pf_cfg("swap_losers", True)
    entry("mode", "watchlist")
    entry("market_states", ["confirmed_uptrend", "uptrend_under_pressure", "correction"])


def test_new_watchlist_stock_replaces_the_biggest_loser(pf_cfg, entry):
    _swap_setup(pf_cfg, entry)
    pf, held, ind = _full_book({"P1": 12.0, "P2": -3.0, "P3": -9.0, "P4": 4.0, "P5": 0.5})
    ind["NEW"] = _flat(50.0)
    w = _watch([{"symbol": "NEW", "tier": "B", "timing": "building", "pivot": 55.0}])
    b = Broker(equity=100_000.0, cash=0.0, held=held)
    ev = manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    sells = [o for o in b.orders if o[0] == "sell"]
    assert sells == [("sell", "P3", None, "SWAP-01_loser")]                # größter Verlust, komplett
    assert pf.swap_buys["NEW"]["mode"] == "watchlist" and any(e.get("rule") == "V11" for e in ev)
    # Folgetag: P3 ist verkauft, der Neue wird zum Schluss + 3 % gekauft
    held.pop("P3")
    b2 = Broker(equity=100_000.0, cash=20_000.0, held=held)
    manage_day(pf, b2, "confirmed_uptrend", {**ind, "NEW": _flat(50.0, 261)}, w, DAYS[260])
    assert [(o[1], o[3]) for o in _buys(b2)] == [("NEW", "swap")] and _buys(b2)[0][4] == pytest.approx(51.5)


def test_no_swap_without_loser_or_when_stock_is_not_new(pf_cfg, entry):
    _swap_setup(pf_cfg, entry)
    w = _watch([{"symbol": "NEW", "tier": "A", "timing": "near_pivot", "pivot": 50.0}])
    pf, held, ind = _full_book({"P1": 1.0, "P2": 2.0, "P3": 3.0, "P4": 4.0, "P5": 0.5})   # alle im Plus
    ind["NEW"] = _flat(50.0)
    b = Broker(equity=100_000.0, cash=0.0, held=held)
    manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert not [o for o in b.orders if o[0] == "sell"]
    pf, held, ind = _full_book({"P1": -5.0, "P2": 2.0, "P3": 3.0, "P4": 4.0, "P5": 0.5})
    ind["NEW"] = _flat(50.0)
    pf.watch_seen["NEW"] = (DAYS[259] - pd.Timedelta(days=3)).date().isoformat()   # stand schon auf der Liste
    b = Broker(equity=100_000.0, cash=0.0, held=held)
    manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert not [o for o in b.orders if o[0] == "sell"]


def test_at_most_one_loser_swap_per_day_and_threshold(pf_cfg, entry):
    _swap_setup(pf_cfg, entry)
    pf, held, ind = _full_book({"P1": -1.0, "P2": -2.0, "P3": -9.0, "P4": -4.0, "P5": -6.0})
    ind.update({"N1": _flat(50.0), "N2": _flat(60.0)})
    w = _watch([{"symbol": "N1", "tier": "A"}, {"symbol": "N2", "tier": "A", "rs_rating": 85}])
    b = Broker(equity=100_000.0, cash=0.0, held=held)
    manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert [o[1] for o in b.orders if o[0] == "sell"] == ["P3"]           # nur ein Tausch je Tag
    pf_cfg("swap_loser_below_pct", -10)
    pf, held, ind = _full_book({"P1": -1.0, "P2": -2.0, "P3": -9.0, "P4": -4.0, "P5": -6.0})
    ind.update({"N1": _flat(50.0)})
    b = Broker(equity=100_000.0, cash=0.0, held=held)
    manage_day(pf, b, "confirmed_uptrend", ind, _watch([{"symbol": "N1", "tier": "A"}]), DAYS[259])
    assert not [o for o in b.orders if o[0] == "sell"]                     # keiner unter −10 %


def test_stop_follows_the_average_price_after_an_add(exit_):
    exit_("stop_loss_pct", 20)
    pf = Portfolio({"AAA": _pos("AAA", 100, 100.0, stop=80.0)})
    b = Broker(equity=100_000.0, cash=50_000.0, held={"AAA": (150, 110.0)})   # Nachkauf: Ø 110
    manage_day(pf, b, "confirmed_uptrend", {"AAA": _flat(112.0)}, None, DAYS[259])
    assert pf.positions["AAA"].stop == pytest.approx(88.0)                 # −20 % vom neuen Durchschnitt


def test_index_brake_only_below_a_falling_200_day_line():
    up = pd.Series(range(100, 400), dtype=float, index=pd.bdate_range("2020-01-01", periods=300))
    assert not index_brake_on(up).any()                               # Aufwärtstrend: nie
    down = pd.Series(range(400, 100, -1), dtype=float, index=up.index)
    b = index_brake_on(down)
    assert not b.iloc[:219].any() and b.iloc[-1]                      # erst mit 200 + 20 Tagen Historie
    dip = up.copy()
    dip.iloc[-1] = 200.0                                              # unter der Linie, aber Linie steigt
    assert not index_brake_on(dip).iloc[-1]


def test_index_brake_blocks_buys_only_when_switched_on(entry):
    ind, w = {"AAA": _breakout()}, _watch([{"symbol": "AAA", "tier": "A"}])
    b = Broker()
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, w, DAYS[259], index_brake=True)
    assert _buys(b)                                                   # Schalter aus: Buch
    entry("index_brake", True)
    b = Broker()
    ev = manage_day(Portfolio(), b, "confirmed_uptrend", ind, w, DAYS[259], index_brake=True)
    assert not _buys(b) and any(e.get("rule") == "V12" for e in ev)
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, w, DAYS[259], index_brake=False)
    assert _buys(b)

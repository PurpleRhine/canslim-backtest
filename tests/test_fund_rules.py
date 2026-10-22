"""Fondsregeln A1–F2 (Regelwerk §12.1 „Portfolio“) in trading.manager.manage_day und dem simulierten Broker."""

import numpy as np
import pandas as pd
import pytest

from canslim.backtest.simbroker import SimBroker
from canslim.screen.technicals import add_indicators
from canslim.trading.manager import Portfolio, manage_day
from canslim.trading.risk import Position

DAYS = pd.bdate_range("2025-01-01", periods=300)


class Broker:
    """Simulierter Broker mit festem Cash/Equity; Positionen {sym: (qty, avg)}."""

    def __init__(self, equity=100_000.0, cash=None, held=None):
        self._equity = equity
        self._cash = equity if cash is None else cash
        self.held = {s: {"qty": q, "avg_entry_price": a} for s, (q, a) in (held or {}).items()}
        self.orders, self.stops = [], {}

    def equity(self):
        return self._equity

    def cash(self):
        return self._cash

    def positions(self):
        return {s: dict(h) for s, h in self.held.items()}

    def buy(self, symbol, qty, reason, limit_price=None):
        self.orders.append(("buy", symbol, qty, reason, limit_price))

    def sell(self, symbol, qty, reason):
        self.orders.append(("sell", symbol, qty, reason))

    def set_stop(self, symbol, qty, stop_price, cancel_existing=True):
        self.stops[symbol] = (qty, stop_price, cancel_existing)

    def cancel_orders(self, symbol):
        pass


def _ind(closes, volumes=None):
    c = np.asarray(closes, dtype=float)
    v = np.full(len(c), 1e6) if volumes is None else np.asarray(volumes, dtype=float)
    return add_indicators(pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c, "volume": v},
                                       index=DAYS[: len(c)]))


def _breakout(pivot=100.0, n=260):
    return _ind([pivot * 0.97] * (n - 1) + [pivot * 1.02], [1e6] * (n - 1) + [3e6])


def _flat(price=100.0, n=260):
    return _ind([price] * n)


def _watch(rows):
    return pd.DataFrame([{"timing": "near_pivot", "pivot": 100.0, "rs_rating": 90, "group": None, "group_rank": 1,
                          **r} for r in rows])


def _pos(sym, shares, entry, weeks_ago=2, stop=None, pivot=None, today=None, held_8w=False):
    """held_8w: großer Gewinner, bei dem die 8-Wochen-Regel gegriffen hat (sonst nähme PROFIT-01 ab +20 % Gewinn)."""
    today = today or DAYS[259]
    p = Position(sym, today - pd.Timedelta(weeks=weeks_ago), entry, shares, pivot=pivot)
    if held_8w:
        p.eight_week_hold_until = p.entry_date + pd.Timedelta(weeks=8)
    p.stop = stop if stop is not None else entry * 0.92
    p.stop_sent = p.stop
    return p


def _buys(b):
    return [o for o in b.orders if o[0] == "buy"]


# --------------------------------------------------------------------------- A: Einstieg
def test_first_buy_is_20_pct_and_no_mini_positions():
    ind, today = {"AAA": _breakout()}, DAYS[259]
    b = Broker()
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch([{"symbol": "AAA", "tier": "A"}]), today)
    assert _buys(b)[0][2] == int(20_000 // 105)                       # A1: 20 % am Limit (Pivot + 5 %)
    b = Broker(cash=15_000)
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch([{"symbol": "AAA", "tier": "A"}]), today)
    assert _buys(b)[0][2] == int(15_000 // 105)                       # weniger Cash: mit dem, was da ist
    b = Broker(cash=7_500)
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch([{"symbol": "AAA", "tier": "A"}]), today)
    assert _buys(b)[0][2] == int(7_500 // 105)                         # 7,5 %: über der Mindestgröße
    b = Broker(cash=6_500)
    ev = manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch([{"symbol": "AAA", "tier": "A"}]), today)
    assert not _buys(b) and any(e["type"] == "skipped_no_cash" for e in ev)   # < 7 %: kein Kauf


def test_max_five_positions_even_for_large_accounts():
    syms = [f"S{i}" for i in range(8)]
    ind = {s: _breakout() for s in syms}
    b = Broker(equity=500_000.0)                                      # Buch: 6 Positionen, Deckel A2: 5
    manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch([{"symbol": s, "tier": "B"} for s in syms]), DAYS[259])
    assert len(_buys(b)) == 5


def test_adds_10_then_5_pct_and_none_above_30_pct():
    today = DAYS[259]
    ind = {"AAA": _flat(102.5)}                                       # +2,5 % über Einstand, nahe am Pivot
    pf = Portfolio({"AAA": _pos("AAA", 195, 100.0, pivot=100.0)})
    b = Broker(held={"AAA": (195, 100.0)}, cash=80_000)
    manage_day(pf, b, "confirmed_uptrend", ind, None, today)
    assert _buys(b)[0][2] == int(10_000 // 105) and _buys(b)[0][3] == "pyramid_1"   # A3: +10 %
    pf.positions["AAA"].adds = 1
    pf.pending_buys.clear()
    b = Broker(held={"AAA": (195, 100.0)}, cash=80_000)
    manage_day(pf, b, "confirmed_uptrend", ind, None, today)
    assert _buys(b)[0][2] == int(5_000 // 105)                        # zweiter Nachkauf +5 %
    big = Portfolio({"AAA": _pos("AAA", 300, 100.0, pivot=100.0)})   # 300 × 102,5 = 30,75 % -> kein Nachkauf (B3)
    b = Broker(held={"AAA": (300, 100.0)}, cash=60_000)
    manage_day(big, b, "confirmed_uptrend", ind, None, today)
    assert not _buys(b)


def test_ranking_tier_a_then_rs_when_only_one_slot_is_free():
    held = {f"H{i}": (100, 100.0) for i in range(4)}
    pf = Portfolio({s: _pos(s, 100, 100.0) for s in held})
    ind = {**{s: _flat(100.0) for s in held}, "B1": _breakout(), "A1": _breakout(), "A2": _breakout()}
    w = _watch([{"symbol": "B1", "tier": "B", "rs_rating": 99}, {"symbol": "A1", "tier": "A", "rs_rating": 85},
                {"symbol": "A2", "tier": "A", "rs_rating": 95}])
    b = Broker(held=held, cash=60_000)
    manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert [o[1] for o in _buys(b)] == ["A2"]                         # A4: Tier A vor B, dann höheres RS


def test_at_most_two_positions_per_group():
    held = {"H1": (100, 100.0), "H2": (100, 100.0)}
    pf = Portfolio({s: _pos(s, 100, 100.0) for s in held})
    ind = {"H1": _flat(), "H2": _flat(), "NEW": _breakout(), "OTHER": _breakout()}
    w = _watch([{"symbol": "NEW", "tier": "A", "group": "3674"}, {"symbol": "OTHER", "tier": "A", "group": "7372"}])
    b = Broker(held=held, cash=80_000)
    ev = manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259], groups={"H1": "3674", "H2": "3674"})
    assert [o[1] for o in _buys(b)] == ["OTHER"]
    assert any(e["type"] == "skipped_group_limit" and e["symbol"] == "NEW" for e in ev)


# --------------------------------------------------------------------------- B: große Gewinner
def test_winner_above_60_pct_is_trimmed_to_50_and_stop_covers_the_rest():
    today = DAYS[259]
    pos = _pos("AAA", 650, 50.0, weeks_ago=30, stop=60.0, held_8w=True)   # 650 × 100 = 65 % von 100.000
    pf = Portfolio({"AAA": pos})
    b = Broker(held={"AAA": (650, 50.0)}, cash=35_000)
    ev = manage_day(pf, b, "confirmed_uptrend", {"AAA": _flat(100.0)}, None, today)
    assert ("sell", "AAA", 150, "B2_trim") in b.orders                # auf 500 Stück = 50 %
    assert b.stops["AAA"] == (500, 60.0, False)                       # Stop nur für den Rest, Verkauf nicht storniert
    assert pf.pending_sells["AAA"] == "B2_trim" and any(e["type"] == "trim" for e in ev)
    b = Broker(held={"AAA": (550, 50.0)}, cash=45_000)                # 55 %: darf bleiben (B1)
    pf = Portfolio({"AAA": _pos("AAA", 550, 50.0, weeks_ago=30, stop=60.0, held_8w=True)})
    manage_day(pf, b, "confirmed_uptrend", {"AAA": _flat(100.0)}, None, today)
    assert not [o for o in b.orders if o[0] == "sell"]


def test_trim_fill_updates_shares_and_resends_stop():
    pf = Portfolio({"AAA": _pos("AAA", 650, 50.0, weeks_ago=30, stop=60.0, held_8w=True)},
                   pending_sells={"AAA": "B2_trim"})
    b = Broker(held={"AAA": (500, 50.0)}, cash=50_000)
    ev = manage_day(pf, b, "confirmed_uptrend", {"AAA": _flat(100.0)}, None, DAYS[259])
    assert pf.positions["AAA"].shares == 500 and any(e["type"] == "trim_filled" for e in ev)
    assert b.stops["AAA"] == (500, 60.0, True)


# --------------------------------------------------------------------------- C: Kill-Switch
def test_kill_switch_blocks_buys_until_resume():
    ind, w = {"AAA": _breakout()}, _watch([{"symbol": "AAA", "tier": "A"}])
    pf = Portfolio(equity_peak=140_000.0)
    b = Broker(equity=100_000.0)                                      # −28,6 % vom Höchststand
    ev = manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert pf.halted and not _buys(b) and any(e["type"] == "kill_switch" for e in ev)
    b = Broker(equity=150_000.0)                                      # auch nach Erholung: gesperrt bis resume
    manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert not _buys(b)
    pf.halted, pf.equity_peak = False, None                           # canslim resume
    manage_day(pf, b, "confirmed_uptrend", ind, w, DAYS[259])
    assert _buys(b)


# --------------------------------------------------------------------------- D: Cash-Quote in der Korrektur
def test_correction_sells_weakest_unprotected_positions_until_25_pct_cash():
    today = DAYS[259]
    # Verluste innerhalb des engen Korrektur-Stops (3 %), damit nicht schon LOSS-03 verkauft
    held = {"LOSE": (200, 102.0), "SMALL": (200, 99.0), "WIN": (200, 70.0), "MID": (150, 95.0)}
    pf = Portfolio({"LOSE": _pos("LOSE", 200, 102.0), "SMALL": _pos("SMALL", 200, 99.0),
                    "WIN": _pos("WIN", 200, 70.0, stop=70.0, held_8w=True),   # Breakeven-Schutz -> bleibt
                    "MID": _pos("MID", 150, 95.0)})
    ind = {s: _flat(100.0) for s in held}
    b = Broker(equity=100_000.0, cash=15_000, held=held)
    ev = manage_day(pf, b, "correction", ind, None, today)
    sold = [o[1] for o in b.orders if o[0] == "sell" and o[3] == "D2_cash_quota"]
    assert sold == ["LOSE"]                                           # 15.000 + 20.000 = 35 % >= 25 %
    assert "WIN" not in pf.pending_sells
    b = Broker(equity=100_000.0, cash=0.0, held=held)
    pf2 = Portfolio({s: _pos(s, q, a, stop=(a if s == "WIN" else None), held_8w=(s == "WIN"))
                     for s, (q, a) in held.items()})
    manage_day(pf2, b, "correction", ind, None, today)
    sold = [o[1] for o in b.orders if o[0] == "sell" and o[3] == "D2_cash_quota"]
    assert sold == ["LOSE", "SMALL"] and not _buys(b)                 # Verlierer zuerst, nie WIN


# --------------------------------------------------------------------------- E: Tausch und Rückkauf
def test_swap_flat_position_for_tier_a_breakout_and_buy_next_day():
    today = DAYS[259]
    held = {f"H{i}": (190, 100.0) for i in range(5)}
    pf = Portfolio({s: _pos(s, 190, 100.0, weeks_ago=(14 if s == "H3" else 5)) for s in held})
    ind = {**{s: _flat(101.0 if s == "H3" else 112.0) for s in held}, "NEW": _breakout()}
    b = Broker(held=held, cash=4_000)
    manage_day(pf, b, "confirmed_uptrend", ind, _watch([{"symbol": "NEW", "tier": "A"}]), today)
    assert ("sell", "H3", None, "PROFIT-09_swap") in b.orders and not _buys(b)   # E1: erst verkaufen
    assert "NEW" in pf.swap_buys
    # Tag 2: Verkauf ausgeführt, Geld da, NEW noch in der Kaufzone
    tomorrow = DAYS[260]
    held2 = {s: v for s, v in held.items() if s != "H3"}
    nxt = {**{s: _ind(list(ind[s]["close"]) + [112.0]) for s in held2},
           "NEW": _ind(list(ind["NEW"]["close"]) + [103.0])}
    b2 = Broker(held=held2, cash=23_000)
    ev = manage_day(pf, b2, "confirmed_uptrend", nxt, None, tomorrow)
    assert [(o[1], o[3]) for o in _buys(b2)] == [("NEW", "swap")]
    assert pf.exits["H3"]["reason"] == "PROFIT-09_swap" and any(e["type"] == "position_closed" for e in ev)


def test_no_swap_for_tier_b_or_without_flat_position():
    held = {f"H{i}": (190, 100.0) for i in range(5)}
    pf = Portfolio({s: _pos(s, 190, 100.0, weeks_ago=14) for s in held})
    ind = {**{s: _flat(112.0) for s in held}, "NEW": _breakout()}     # alle +12 %: keine "ohne Bewegung"
    b = Broker(held=held, cash=4_000)
    manage_day(pf, b, "confirmed_uptrend", ind, _watch([{"symbol": "NEW", "tier": "A"}]), DAYS[259])
    assert not b.orders or all(o[3] != "PROFIT-09_swap" for o in b.orders)


def test_buy_back_after_stop_when_stock_reclaims_50_day_line_on_volume():
    closes = [100.0] * 200 + list(np.linspace(100, 88, 40)) + [88.0] * 19 + [101.0]
    vols = [1e6] * 259 + [2e6]
    ind = {"AAA": _ind(closes, vols)}
    pf = Portfolio(exits={"AAA": {"date": DAYS[245].date().isoformat(), "reason": "LOSS-01_stop"}})
    b = Broker()
    manage_day(pf, b, "confirmed_uptrend", ind, None, DAYS[259])
    buy = _buys(b)[0]
    assert buy[1:4] == ("AAA", int(20_000 // (101 * 1.03)), "reentry") and buy[4] == pytest.approx(104.03)
    late = Portfolio(exits={"AAA": {"date": DAYS[230].date().isoformat(), "reason": "LOSS-01_stop"}})
    b = Broker()
    manage_day(late, b, "confirmed_uptrend", ind, None, DAYS[259])
    assert not _buys(b)                                               # > 4 Wochen her
    profit = Portfolio(exits={"AAA": {"date": DAYS[245].date().isoformat(), "reason": "PROFIT-01_target"}})
    b = Broker()
    manage_day(profit, b, "confirmed_uptrend", ind, None, DAYS[259])
    assert not _buys(b)                                               # nur nach Stops


# --------------------------------------------------------------------------- F: Reihenfolge und Cash
def test_sale_proceeds_are_not_spent_on_the_same_day():
    pf = Portfolio({"OLD": _pos("OLD", 500, 100.0)})
    ind = {"OLD": _ind([100.0] * 259 + [91.0]), "NEW": _breakout()}  # OLD: Stop -> Verkauf heute
    b = Broker(held={"OLD": (500, 100.0)}, cash=5_000)
    ev = manage_day(pf, b, "confirmed_uptrend", ind, _watch([{"symbol": "NEW", "tier": "B"}]), DAYS[259])
    assert ("sell", "OLD", None, "LOSS-01_stop") in b.orders and not _buys(b)
    assert any(e["type"] == "skipped_no_cash" for e in ev)


def test_closed_position_records_exit_reason():
    pf = Portfolio({"AAA": _pos("AAA", 100, 100.0)}, pending_sells={"AAA": "BRK-06_close_below_10w_on_volume"})
    pf.positions["BBB"] = _pos("BBB", 100, 100.0)
    manage_day(pf, Broker(), "confirmed_uptrend", {}, None, DAYS[259])
    assert pf.exits["AAA"]["reason"].startswith("BRK-06") and pf.exits["BBB"]["reason"] == "stop_at_broker"


# --------------------------------------------------------------------------- Simulierter Broker
def _bar(o, h, l, c):  # noqa: E741
    return pd.Series({"open": o, "high": h, "low": l, "close": c})


def test_simbroker_fills_like_alpaca():
    sim = SimBroker(20_000, slippage_bps=0)
    sim.buy("A", 50, "breakout", limit_price=105.0)
    sim.buy("B", 50, "breakout", limit_price=105.0)
    sim.buy("C", 50, "breakout", limit_price=105.0)
    bars = {"A": _bar(104, 106, 103, 105), "B": _bar(107, 108, 104, 106), "C": _bar(108, 110, 106, 109)}
    sim.open_day(DAYS[0], bars.get)
    assert sim.held["A"]["avg_entry_price"] == 104 and sim.held["B"]["avg_entry_price"] == 105   # Limit getroffen
    assert "C" not in sim.held and not sim.buys                       # nicht erreicht -> verfallen
    sim.set_stop("A", 50, 100.0)
    sim.sell("B", 20, "B2_trim")
    sim.set_stop("B", 30, 99.0, cancel_existing=False)
    sim.open_day(DAYS[1], {"A": _bar(98, 99, 97, 98), "B": _bar(110, 111, 98, 100)}.get)
    assert "A" not in sim.held                                        # Gap unter den Stop: zur Eröffnung 98
    assert "B" not in sim.held and sim.trades[1]["exit_price"] == 98   # [0] = Trim zur Eröffnung
    reasons = [(t["symbol"], t["reason_out"]) for t in sim.trades]
    assert reasons == [("B", "B2_trim"), ("A", "LOSS-01_stop_intraday"), ("B", "LOSS-01_stop_intraday")]
    assert sum(t["shares"] for t in sim.trades if t["symbol"] == "B") == 50   # Trim + Stop = ganze Position


def test_backtest_runs_the_fund_rules():
    from canslim.backtest.engine import BacktestConfig, run_backtest
    from canslim.data.prices import SyntheticPriceProvider

    bars = SyntheticPriceProvider(n_symbols=30, days=700).get_bars()
    idx = bars["SPY"].index
    res = run_backtest(bars, BacktestConfig(start=idx[320], end=idx[-1], allow_missing_must=True))
    assert len(res.equity) > 100 and res.equity.min() > 0
    first_buys = [e for day in res.journal for e in day["events"] if e["type"] == "buy_order" and e["reason"] == "breakout"]
    assert first_buys and all(e["pct_of_equity"] <= 20.0 + 1e-6 for e in first_buys)


def test_simbroker_never_buys_on_credit():
    sim = SimBroker(10_000, slippage_bps=0)
    sim.buy("A", 50, "breakout", limit_price=105.0)
    sim.buy("B", 50, "breakout", limit_price=105.0)
    sim.open_day(DAYS[0], {"A": _bar(104, 106, 103, 105), "B": _bar(105, 106, 104, 105)}.get)
    assert sim.held["B"]["qty"] == 45 and sim.cash() >= 0             # auf das vorhandene Cash gekürzt


def test_breakout_from_two_days_ago_is_bought_in_the_buy_zone():
    closes = [97.0] * 257 + [102.0, 103.0, 101.5]              # Breakout vor 2 Tagen, heute noch in der Zone
    vols = [1e6] * 257 + [3e6, 1e6, 1e6]
    ind = {"AAA": _ind(closes, vols)}
    b = Broker()
    ev = manage_day(Portfolio(), b, "confirmed_uptrend", ind, _watch([{"symbol": "AAA", "tier": "A"}]), DAYS[259])
    assert _buys(b) and next(e for e in ev if e["type"] == "buy_order")["days_since_breakout"] == 2
    b = Broker()                                               # gerade ausgestiegen -> nicht über denselben Breakout
    pf = Portfolio(exits={"AAA": {"date": DAYS[258].date().isoformat(), "reason": "LOSS-01_stop"}})
    manage_day(pf, b, "confirmed_uptrend", ind, _watch([{"symbol": "AAA", "tier": "A"}]), DAYS[259])
    assert not [o for o in _buys(b) if o[3] == "breakout"]

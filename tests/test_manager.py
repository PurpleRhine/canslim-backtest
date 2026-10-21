"""Tägliche Positionsverwaltung (trading/manager.py) mit einem simulierten Broker."""

import numpy as np
import pandas as pd
import pytest

from canslim.data import store
from canslim.screen.technicals import add_indicators
from canslim.trading.manager import Portfolio, manage_day

DAYS = pd.bdate_range("2025-09-01", periods=300)


class FakeBroker:
    def __init__(self, equity=100_000.0):
        self._equity, self.held, self.orders, self.stops = equity, {}, [], {}

    def equity(self):
        return self._equity

    def cash(self):
        return self._equity - sum(h["qty"] * h["avg_entry_price"] for h in self.held.values())

    def positions(self):
        return {s: dict(h) for s, h in self.held.items()}

    def buy(self, symbol, qty, reason, limit_price=None):
        self.orders.append(("buy", symbol, qty, limit_price))
        return "id"

    def sell(self, symbol, qty, reason):
        self.orders.append(("sell", symbol, qty, reason))
        return "id"

    def set_stop(self, symbol, qty, stop_price, cancel_existing=True):
        self.stops[symbol] = (qty, stop_price)
        return "id"

    def cancel_orders(self, symbol):
        self.stops.pop(symbol, None)

    def fill(self, symbol, qty, price):        # Order zur Eröffnung ausgeführt
        h = self.held.get(symbol)
        if h:
            total = h["qty"] + qty
            h["avg_entry_price"] = (h["avg_entry_price"] * h["qty"] + price * qty) / total
            h["qty"] = total
        else:
            self.held[symbol] = {"qty": qty, "avg_entry_price": price, "unrealized_plpc": 0.0}


def _ind(closes, volumes=None, days=DAYS):
    c = np.asarray(closes, dtype=float)
    v = np.full(len(c), 1e6) if volumes is None else np.asarray(volumes, dtype=float)
    idx = days[: len(c)]
    return add_indicators(pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c,
                                        "volume": v}, index=idx))


def _breakout(n=260, pivot=100.0):
    closes = [pivot * 0.97] * (n - 1) + [pivot * 1.02]
    vols = [1e6] * (n - 1) + [3e6]                  # +200 % Volumen am Breakout-Tag
    return _ind(closes, vols)


WATCH = pd.DataFrame([{"symbol": "AAA", "tier": "B", "timing": "near_pivot", "pivot": 100.0}])


def test_breakout_only_bought_in_confirmed_uptrend():
    ind = {"AAA": _breakout()}
    today = ind["AAA"].index[-1]
    for state in ("uptrend_under_pressure", "correction"):
        b = FakeBroker()
        manage_day(Portfolio(), b, state, ind, WATCH, today)
        assert not b.orders
    b, pf = FakeBroker(), Portfolio()
    ev = manage_day(pf, b, "confirmed_uptrend", ind, WATCH, today)
    kind, sym, qty, limit = b.orders[0]
    assert (kind, sym) == ("buy", "AAA") and limit == pytest.approx(105.0)       # BUY-04: max. 5 % über Pivot
    assert qty == int(100_000 * 0.20 // 105)                                     # A1: Erstkauf 20 %, bemessen am Limit
    assert "AAA" in pf.pending_buys and any(e["type"] == "buy_order" for e in ev)


def test_fill_then_stop_order_then_stop_exit():
    closes = [97.0] * 259 + [102.0, 102.5, 102.5]          # Breakout an Tag 259, danach 2 weitere Tage
    ind = _ind(closes, [1e6] * 259 + [3e6, 1e6, 1e6])
    b, pf = FakeBroker(), Portfolio()
    day1 = ind.index[259]
    manage_day(pf, b, "confirmed_uptrend", {"AAA": ind.loc[:day1]}, WATCH, day1)
    b.fill("AAA", 98, 102.0)
    day2 = ind.index[260]
    flat = ind.loc[:day2].copy()
    ev = manage_day(pf, b, "confirmed_uptrend", {"AAA": flat}, WATCH, day2)
    assert [e["type"] for e in ev][:2] == ["buy_filled", "stop_set"]
    assert b.stops["AAA"] == (98, pytest.approx(102 * 0.92))                     # LOSS-01: 8 % unter Einstand
    # Tag 3: Tief unter dem Stop -> Verkauf
    crash = pd.concat([flat, ind.iloc[[261]].assign(low=90.0, close=91.0)])
    ev = manage_day(pf, b, "confirmed_uptrend", {"AAA": crash}, WATCH, ind.index[261])
    assert ("sell", "AAA", None, "LOSS-01_stop") in b.orders


def test_market_under_pressure_raises_stop_and_closed_positions_are_removed():
    ind = _ind([100.0] * 260)
    today = ind.index[-1]
    b, pf = FakeBroker(), Portfolio()
    b.fill("AAA", 50, 100.0)
    manage_day(pf, b, "confirmed_uptrend", {"AAA": ind}, None, today)           # übernommen, Stop 92
    assert b.stops["AAA"][1] == pytest.approx(92.0)
    manage_day(pf, b, "uptrend_under_pressure", {"AAA": ind}, None, today)
    assert b.stops["AAA"][1] == pytest.approx(96.0)                              # LOSS-03
    b.held.clear()                                                               # Stop ausgelöst
    ev = manage_day(pf, b, "uptrend_under_pressure", {"AAA": ind}, None, today)
    assert not pf.positions and ev[0]["type"] == "position_closed"


def test_unfilled_buy_expires_and_position_limit_holds():
    syms = [f"S{i}" for i in range(8)]
    ind = {s: _breakout() for s in syms}
    watch = pd.DataFrame([{"symbol": s, "tier": "B", "timing": "near_pivot", "pivot": 100.0} for s in syms])
    b, pf = FakeBroker(), Portfolio()
    today = ind["S0"].index[-1]
    manage_day(pf, b, "confirmed_uptrend", ind, watch, today)
    assert len(b.orders) == 5                                                    # PF-01: max. 5 Positionen
    tomorrow = today + pd.offsets.BDay(1)
    ev = manage_day(pf, b, "correction", {}, watch, tomorrow)
    assert not pf.pending_buys and sum(e["type"] == "buy_expired" for e in ev) == 5


def test_portfolio_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "data_dir", lambda: tmp_path)
    b, pf = FakeBroker(), Portfolio()
    b.fill("AAA", 10, 50.0)
    ind = _ind([50.0] * 260)
    manage_day(pf, b, "confirmed_uptrend", {"AAA": ind}, None, ind.index[-1])
    store.save_portfolio(pf)
    back = store.load_portfolio()
    assert back.positions["AAA"].entry_price == 50.0 and back.positions["AAA"].stop_sent == pytest.approx(46.0)
    assert back.positions["AAA"].entry_date == ind.index[-1]


def test_broker_mode_must_match_alpaca_paper_flag(monkeypatch):
    from canslim.config import Secrets
    from canslim.pipeline import runs

    def secrets(paper):
        return lambda: Secrets("k", "s", paper, None, None)

    monkeypatch.setattr(runs, "P", lambda *a, default=None: "paper" if a[-1] == "mode" else default)
    monkeypatch.setattr(runs, "load_secrets", secrets(False))
    with pytest.raises(SystemExit, match="ALPACA_PAPER=false"):
        runs.make_broker()
    monkeypatch.setattr(runs, "P", lambda *a, default=None: "live" if a[-1] == "mode" else default)
    monkeypatch.setattr(runs, "load_secrets", secrets(True))
    with pytest.raises(SystemExit, match="live"):
        runs.make_broker()


def test_trading_mode_from_env_overrides_config(monkeypatch):
    from canslim.pipeline import runs
    from canslim.trading.broker import SignalsOnlyBroker

    monkeypatch.setattr(runs, "P", lambda *a, default=None: "paper" if a[-1] == "mode" else default)
    monkeypatch.setenv("CANSLIM_TRADING_MODE", "signals_only")
    broker, mode = runs.make_broker()
    assert mode == "signals_only" and isinstance(broker, SignalsOnlyBroker)

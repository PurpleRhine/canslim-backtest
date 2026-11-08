"""C1: Slippage als Parameter (implementation.portfolio.slippage_bps) – Vorbereitung Fahrplan 15b."""

import pandas as pd
import pytest

import canslim.backtest.engine as engine
from canslim.backtest.engine import BacktestConfig, run_backtest
from canslim.config import P, set_override
from canslim.data.prices import SyntheticPriceProvider


@pytest.fixture
def restore_portfolio(monkeypatch):
    """set_override ändert das geladene params-Dict: nach dem Test den alten Zustand wiederherstellen."""
    pf = P("implementation", "portfolio")
    monkeypatch.setitem(pf, "slippage_bps", pf["slippage_bps"])
    return pf


def _cfg() -> BacktestConfig:
    return BacktestConfig(start=pd.Timestamp("2020-01-01"), end=pd.Timestamp("2020-12-31"))


def test_default_slippage_is_10_bps(restore_portfolio):
    assert P("implementation", "portfolio", "slippage_bps") == 10
    assert _cfg().slippage_bps == 10.0


def test_override_reaches_config(restore_portfolio):
    set_override("implementation.portfolio.slippage_bps=20")
    assert _cfg().slippage_bps == 20.0


def test_override_reaches_simbroker(restore_portfolio, monkeypatch):
    set_override("implementation.portfolio.slippage_bps=25")
    seen = {}

    class Stop(Exception):
        pass

    def fake_simbroker(cash, slippage_bps=10.0):
        seen["slippage_bps"] = slippage_bps
        raise Stop

    monkeypatch.setattr(engine, "SimBroker", fake_simbroker)
    bars = SyntheticPriceProvider(n_symbols=8, days=400).get_bars()
    spy = bars["SPY"].index
    cfg = BacktestConfig(start=spy[300], end=spy[-1], allow_missing_must=True)
    with pytest.raises(Stop):
        run_backtest(bars, cfg)
    assert seen["slippage_bps"] == 25.0

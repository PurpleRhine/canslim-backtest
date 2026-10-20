"""End-to-End mit synthetischen Daten: Screener + Backtest laufen ohne Keys durch."""

import pandas as pd

from canslim.backtest.engine import BacktestConfig, run_backtest
from canslim.data.prices import SyntheticPriceProvider
from canslim.market.direction import compute_market_timeline
from canslim.screen.screener import screen_universe
from canslim.screen.technicals import add_indicators, rs_ratings


def test_screen_finds_bases_in_synthetic_data():
    bars = SyntheticPriceProvider(n_symbols=30, days=600).get_bars()
    idx = {k: bars[k] for k in ("SPY", "QQQ", "DIA")}
    stocks = {k: v for k, v in bars.items() if k not in idx}
    ind = {s: add_indicators(b) for s, b in stocks.items()}
    rs = rs_ratings(pd.DataFrame({s: b["close"] for s, b in stocks.items()}))
    as_of = bars["SPY"].index[-1]
    state = compute_market_timeline(idx).state_on(as_of).value
    res = screen_universe(as_of, ind, rs, state)
    assert not res.empty
    assert {"tier", "timing", "pivot", "buy_candidate"} <= set(res.columns)


def test_backtest_runs_and_is_causal():
    bars = SyntheticPriceProvider(n_symbols=24, days=700).get_bars()
    idx = bars["SPY"].index
    cfg = BacktestConfig(start=idx[320], end=idx[-1], allow_missing_must=True)
    res = run_backtest(bars, cfg)
    assert len(res.equity) > 100
    assert res.equity.iloc[0] > 0
    # Kausalität: Ergebnis bis Datum X darf sich nicht ändern, wenn spätere Daten fehlen
    cut = idx[500]
    res_cut = run_backtest({k: v.loc[:cut] for k, v in bars.items()},
                           BacktestConfig(start=idx[320], end=cut, allow_missing_must=True))
    pd.testing.assert_series_equal(res.equity.loc[:cut], res_cut.equity, check_names=False)

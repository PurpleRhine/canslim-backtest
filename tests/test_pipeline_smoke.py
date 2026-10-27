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


def test_stock_without_finished_base_is_never_tier_a_or_b():
    # Starker Aufwärtstrend, dann Absturz bis in die letzte Woche: Base ist noch nicht fertig
    import numpy as np

    from canslim.screen import bases as B
    from canslim.screen.technicals import weekly

    idx = pd.bdate_range("2024-01-01", periods=420)
    close = np.r_[np.linspace(20, 60, 300), np.linspace(60, 42, 120)]
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                       "volume": 2e6}, index=idx)
    base = B.detect_base(weekly(df))
    assert not base.found and base.checks.get("B-02") is True     # Ausgangslage des Fehlers

    ind = {"X": add_indicators(df)}
    rs = pd.DataFrame({"X": 95.0}, index=idx)
    res = screen_universe(idx[-1], ind, rs, "confirmed_uptrend", allow_missing_must=True)
    assert res.loc[0, "timing"] == "no_base"
    assert res.loc[0, "tier"] not in ("A", "B") and "B-02" in res.loc[0, "must_failed"]


def test_screen_with_prepared_data_equals_plain_screen():
    """Backtest-Abkürzung (screener.Prepared): gleicher Screen wie ohne – an vielen Stichtagen."""
    import pandas as pd

    from canslim.data.prices import SyntheticPriceProvider
    from canslim.pipeline.runs import demo_sic_map
    from canslim.screen.groups import group_table
    from canslim.screen.screener import Prepared, screen_universe
    from canslim.screen.technicals import add_indicators, rs_line, rs_ratings

    bars = SyntheticPriceProvider(n_symbols=40, days=700).get_bars()
    stocks = {s: b.astype("float32") for s, b in bars.items() if s not in ("SPY", "QQQ", "DIA")}
    ind = {s: add_indicators(b) for s, b in stocks.items()}
    rs = rs_ratings(pd.DataFrame({s: b["close"] for s, b in stocks.items()}))
    rsl = {s: rs_line(stocks[s]["close"], bars["SPY"]["close"]) for s in stocks}
    sic = demo_sic_map(list(stocks))
    prep = Prepared(ind)
    for d in bars["SPY"].index[320::37]:
        g0, g1 = group_table(d, ind, sic), group_table(d, ind, sic, prepared=prep)
        pd.testing.assert_frame_equal(g0.table, g1.table)
        a = screen_universe(d, ind, rs, "confirmed_uptrend", None, rsl, allow_missing_must=True, groups=g0)
        b = screen_universe(d, ind, rs, "confirmed_uptrend", None, rsl, allow_missing_must=True, groups=g1,
                            prepared=prep)
        pd.testing.assert_frame_equal(a, b)

"""Analyse-Dateien zu `canslim report <name>` (BACKLOG C4): Folge-Renditen der Screens und Markttabelle."""

import numpy as np
import pandas as pd
import pytest

from canslim.backtest.forward import (FORWARD_HORIZONS, forward_analysis, market_analysis, save_analysis)


def _bars(close: np.ndarray, idx: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "volume": np.full(len(close), 1e6)}, index=idx)


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    from canslim.data import store

    idx = pd.bdate_range("2020-01-01", periods=400)
    n = len(idx)
    store.save_bars("SPY", _bars(100 + np.arange(n, dtype=float), idx))            # linear: 100, 101, …
    store.save_bars("AAA", _bars(10 + 0.5 * np.arange(n, dtype=float), idx))       # linear: 10, 10.5, …
    gappy = idx.delete(range(250, 260))                                            # Lücke in den Kursen
    store.save_bars("GAP", _bars(50 + np.arange(len(gappy), dtype=float), gappy))
    (tmp_path / "runs").mkdir()
    screens = pd.DataFrame({
        "date": [idx[10], idx[100], idx[300], idx[10], idx[240], idx[10]],
        "symbol": ["AAA", "AAA", "AAA", "GAP", "GAP", "NOPE"],
        "tier": ["A", "B", "A", "A", "C", "A"], "timing": ["near_pivot"] * 6,
        "score": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "rs_rating": [90.0] * 6, "close": [1.0] * 6,
        "pivot": [2.0] * 6, "pct_from_pivot": [-3.0] * 6, "base_type": ["cup"] * 6, "base_weeks": [7.0] * 6,
        "base_depth_pct": [20.0] * 6, "group_rank": [5.0] * 6, "eps_q": [30.0] * 6, "sales_q": [25.0] * 6,
        "roe": [17.0] * 6})
    screens.to_parquet(tmp_path / "runs" / "bt.screens.parquet")
    curves = pd.DataFrame({"equity": 1.0, "market": ["correction"] * 50 + ["confirmed_uptrend"] * 250},
                          index=idx[100:])
    curves.to_parquet(tmp_path / "runs" / "bt.curves.parquet")
    return tmp_path, idx, screens


def test_forward_returns_match_known_linear_prices(data):
    _, idx, screens = data
    fw = forward_analysis(screens)
    assert len(fw) == len(screens)
    a = fw[(fw["symbol"] == "AAA") & (fw["date"] == idx[10])].iloc[0]
    c0 = 10 + 0.5 * 10
    for h in FORWARD_HORIZONS:
        assert a[f"ret_{h}"] == pytest.approx(((10 + 0.5 * (10 + h)) / c0 - 1) * 100)
        assert a[f"spy_ret_{h}"] == pytest.approx(((100 + 10 + h) / 110 - 1) * 100)
    assert set(FORWARD_HORIZONS) == {21, 63, 126}


def test_nan_when_history_too_short_or_symbol_missing(data):
    _, idx, screens = data
    fw = forward_analysis(screens)
    late = fw[(fw["symbol"] == "AAA") & (fw["date"] == idx[300])].iloc[0]   # 99 Tage bis Datenende
    assert late["ret_21"] == pytest.approx(((10 + 0.5 * 321) / (10 + 0.5 * 300) - 1) * 100)
    assert late["ret_63"] == pytest.approx(((10 + 0.5 * 363) / (10 + 0.5 * 300) - 1) * 100)
    assert np.isnan(late["ret_126"]) and np.isnan(late["spy_ret_126"])
    nope = fw[fw["symbol"] == "NOPE"].iloc[0]
    assert all(np.isnan(nope[f"ret_{h}"]) for h in FORWARD_HORIZONS)
    assert nope["spy_ret_21"] == pytest.approx((131 / 110 - 1) * 100)
    # Kurs fehlt am Zieltag (Lücke) -> NaN statt eines Nachbarkurses
    gap = fw[(fw["symbol"] == "GAP") & (fw["date"] == idx[240])].iloc[0]
    assert not np.isnan(gap["ret_21"])                 # idx[261] liegt hinter der Lücke
    g2 = forward_analysis(screens.assign(date=[idx[10], idx[100], idx[300], idx[10], idx[232], idx[10]]))
    assert np.isnan(g2[(g2["symbol"] == "GAP") & (g2["date"] == idx[232])].iloc[0]["ret_21"])  # idx[253] fehlt


def test_features_are_copied_unchanged_no_future_values(data):
    _, _, screens = data
    fw = forward_analysis(screens)
    feats = [c for c in screens.columns]
    pd.testing.assert_frame_equal(fw[feats].reset_index(drop=True), screens.reset_index(drop=True),
                                  check_dtype=False)
    new = set(fw.columns) - set(screens.columns)
    assert new == {f"{p}_{h}" for p in ("ret", "spy_ret") for h in FORWARD_HORIZONS}


def test_market_file_has_columns_and_known_values(data):
    tmp, idx, _ = data
    m = market_analysis("bt")
    for c in ("date", "spy_close", "spy_sma200", "spy_sma200_slope_20_pct", "spy_pct_from_52w_high", "market"):
        assert c in m.columns, c
    assert m["date"].iloc[0] == idx[100] and m["date"].iloc[-1] == idx[-1] and len(m) == 300
    row = m[m["date"] == idx[300]].iloc[0]
    assert row["spy_close"] == 400
    assert row["spy_sma200"] == pytest.approx(np.mean(100 + np.arange(101, 301)))
    sma_prev = np.mean(100 + np.arange(81, 281))
    assert row["spy_sma200_slope_20_pct"] == pytest.approx((row["spy_sma200"] / sma_prev - 1) * 100)
    assert row["spy_pct_from_52w_high"] == pytest.approx(0.0)
    assert (m["spy_pct_from_52w_high"].dropna() <= 0).all()
    assert m.iloc[0]["market"] == "correction" and m.iloc[-1]["market"] == "confirmed_uptrend"
    # SMA200 braucht 200 Tage Historie vor dem Lauf -> am ersten Tag (Position 100) noch NaN
    assert np.isnan(m.iloc[0]["spy_sma200"])


def test_save_analysis_writes_files_and_report_command(data):
    tmp, _, _ = data
    out = save_analysis("bt")
    assert (tmp / "runs" / "bt.forward.analysis.parquet").exists()
    assert (tmp / "runs" / "bt.market.analysis.parquet").exists()
    assert len(out) == 2


def test_save_analysis_skips_without_screens(tmp_path, monkeypatch):
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    (tmp_path / "runs").mkdir()
    assert save_analysis("fehlt") == []
    assert not list((tmp_path / "runs").glob("*.analysis.parquet"))


def test_report_command_also_writes_analysis_files(tmp_path, monkeypatch):
    from canslim.backtest.engine import BacktestConfig, run_backtest
    from canslim.backtest.report import build_report, save_backtest
    from canslim.data import store
    from canslim.data.prices import SyntheticPriceProvider
    from canslim.pipeline.runs import demo_sic_map

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    bars = SyntheticPriceProvider(n_symbols=30, days=700).get_bars()
    for s, df in bars.items():
        store.save_bars(s, df)
    idx = bars["SPY"].index
    cfg = BacktestConfig(start=idx[300], end=idx[-1], allow_missing_must=True)
    res = run_backtest(bars, cfg, sic_map=demo_sic_map(list(bars)))
    md, summary = build_report(res, bars, cfg, {})
    (tmp_path / "runs").mkdir()
    save_backtest(tmp_path / "runs" / "bt", res, md, summary, {})
    from canslim.cli import main

    main(["report", "bt"])
    fw = pd.read_parquet(tmp_path / "runs" / "bt.forward.analysis.parquet")
    scr = pd.read_parquet(tmp_path / "runs" / "bt.screens.parquet")
    assert len(fw) == len(scr) and {"ret_21", "ret_63", "ret_126", "spy_ret_126"} <= set(fw.columns)
    m = pd.read_parquet(tmp_path / "runs" / "bt.market.analysis.parquet")
    assert m["market"].notna().all() and len(m) > 0

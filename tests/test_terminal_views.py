"""Akzeptanz (SPEC §5): alle sechs Ansichten laufen mit Demo-Daten und mit leerem data/ (Leerzustände)."""

import json

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

VIEWS = ["cockpit", "markt", "screener", "aktie", "journal", "system"]
SCRIPT = """
from terminal import ui, plotly_theme
from terminal.views import {view}
ui.inject_css()
{view}.render()
"""


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    """Demo-Daten wie `canslim screen --demo` und ein kleiner `canslim backtest --demo` (schneller)."""
    d = tmp_path_factory.mktemp("demo")
    mp = pytest.MonkeyPatch()
    mp.setenv("CANSLIM_DATA_DIR", str(d))
    from canslim.config import P

    # Nur für die Anzeige-Tests: Mit den Zufallsdaten entstehen Trades erst mit dem Dow in der Marktrichtung
    mp.setitem(P("implementation", "market"), "direction_indexes", ["SPY", "QQQ", "DIA"])
    from canslim.backtest.engine import BacktestConfig, run_backtest
    from canslim.data.prices import SyntheticPriceProvider
    from canslim.pipeline.runs import full_screen

    full_screen(demo=True)
    bars = SyntheticPriceProvider(n_symbols=60, days=900).get_bars()
    idx = bars["SPY"].index
    res = run_backtest(bars, BacktestConfig(start=idx[600], end=idx[-1], allow_missing_must=True))
    stem = d / "runs" / "backtest_demo"
    res.equity.to_frame().to_parquet(f"{stem}.equity.parquet")
    res.trades.to_parquet(f"{stem}.trades.parquet")
    (d / "runs" / "backtest_demo.stats.json").write_text(json.dumps(res.stats()))
    mp.undo()
    return d


def _run(view, monkeypatch, data_dir, demo):
    import streamlit as st

    st.cache_data.clear()
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TERMINAL_OFFLINE", "1")
    if demo:
        monkeypatch.setenv("TERMINAL_DEMO", "1")
    else:
        monkeypatch.delenv("TERMINAL_DEMO", raising=False)
    at = AppTest.from_string(SCRIPT.format(view=view), default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]
    return " ".join(h.proto.body for h in at.get("html"))


@pytest.mark.parametrize("view", VIEWS)
def test_view_with_demo_data(view, demo_dir, monkeypatch):
    html = _run(view, monkeypatch, demo_dir, demo=True)
    assert "DEMO-DATEN" in html and "t-header" in html


@pytest.mark.parametrize("view", VIEWS)
def test_view_with_empty_data_dir(view, tmp_path, monkeypatch):
    html = _run(view, monkeypatch, tmp_path, demo=False)
    assert "t-empty" in html                                # klarer Leerzustand statt Fehler


def test_demo_journal_shows_trades(demo_dir, monkeypatch):
    html = _run("journal", monkeypatch, demo_dir, demo=True)
    trades = pd.read_parquet(demo_dir / "runs" / "backtest_demo.trades.parquet")
    assert len(trades) and trades["symbol"].iloc[0] in html


def test_terminal_writes_only_into_its_cache(demo_dir, monkeypatch):
    before = {p: p.stat().st_mtime for p in demo_dir.rglob("*") if p.is_file() and "terminal_cache" not in p.parts}
    for view in VIEWS:
        _run(view, monkeypatch, demo_dir, demo=True)
    after = {p: p.stat().st_mtime for p in demo_dir.rglob("*") if p.is_file() and "terminal_cache" not in p.parts}
    assert before == after


def test_backtest_comparison_tolerates_numbers_stored_as_text(tmp_path, monkeypatch):
    """Server-Fehler 10/2026: summary.json mit float32-Werten als Text ("14.9") brachte F6 zum Absturz."""
    d = tmp_path / "data"
    (d / "runs").mkdir(parents=True)
    eq = pd.Series([100_000.0, 101_000.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]), name="equity")
    for name, spy_cagr in (("v1", "14.9"), ("v2", 14.9)):
        eq.to_frame().to_parquet(d / "runs" / f"{name}.equity.parquet")
        pd.DataFrame(columns=["symbol", "entry_date", "exit_date", "avg_entry", "exit_price", "shares",
                              "reason_out", "return_pct"]).to_parquet(d / "runs" / f"{name}.trades.parquet")
        (d / "runs" / f"{name}.summary.json").write_text(json.dumps({
            "strategy": {"cagr_pct": "-1.03", "max_dd_pct": -27.4}, "spy": {"cagr_pct": spy_cagr},
            "trades": {"n": 75, "hit_pct": "18.7"}, "invested_avg_pct": "12.0", "meta": {"overrides": []}}))
    html = _run("system", monkeypatch, d, demo=False)
    assert "Backtest-Vergleich" in html and "14,9 %" in html

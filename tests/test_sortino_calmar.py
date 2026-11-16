"""C8: Sortino- und Calmar-Ratio im Backtest-Bericht und in der Messlatte."""

import numpy as np
import pandas as pd
import pytest

from canslim.backtest.report import benchmark, benchmark_md, compare_runs, perf

OLD_HEAD = ["Lauf", "p. a.", "vs. SPY", "Max. DD", "Sharpe", "bis 2021", "ab 2022", "3-J-Fenster besser", "Beta",
            "Alpha p. a.", "Alpha bis 2021", "Alpha ab 2022", "Trades / Treffer", "Ampel"]


def test_sortino_and_calmar_by_hand():
    # Renditen +10 %, −10 %, +10 %; Zeitraum 366 Tage, Max. Drawdown −10 %
    idx = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2021-01-01"])
    p = perf(pd.Series([100.0, 110.0, 99.0, 108.9], index=idx))
    mean = (0.1 - 0.1 + 0.1) / 3
    downside = np.sqrt((0.0 + 0.01 + 0.0) / 3)                       # Wurzel aus Mittel von min(r, 0)² über alle Tage
    assert p["sortino"] == pytest.approx(mean / downside * np.sqrt(252))
    assert p["sortino"] == pytest.approx(9.165, abs=0.001)
    cagr_pct = (1.089 ** (365.25 / 366) - 1) * 100
    assert p["max_dd_pct"] == pytest.approx(-10.0)
    assert p["calmar"] == pytest.approx(cagr_pct / 10.0)


def test_sortino_without_losing_days_is_nan():
    idx = pd.bdate_range("2020-01-01", periods=5)
    assert np.isnan(perf(pd.Series([100.0, 101, 102, 103, 104], index=idx))["sortino"])


def _skewed_pair():
    """SPY mit symmetrischem Rauschen; Strategie gleiches Rauschen, weniger Drift, dafür einmal im Jahr +30 %
    (wenige große Gewinner): Sharpe knapp unter SPY, Sortino klar darüber."""
    idx = pd.bdate_range("2017-01-02", "2026-06-30")
    n = len(idx)
    noise = np.random.default_rng(1).normal(0, 0.01, n)
    rs = noise + 0.0006
    rs[n // 2] = -0.25
    s = noise + 0.0006 - 0.00095
    s[n // 2] = -0.25
    s[200::250] += 0.30
    return pd.Series(100 * np.cumprod(1 + s), index=idx), pd.Series(100 * np.cumprod(1 + rs), index=idx)


def test_passed_when_sortino_beats_spy_although_sharpe_slightly_below():
    eq, spy = _skewed_pair()
    bm = benchmark(eq, spy)
    sharpe_diff = bm["strategy"]["sharpe"] - bm["spy"]["sharpe"]
    assert -0.1 < sharpe_diff < 0                                     # Sharpe knapp unter SPY
    assert bm["strategy"]["sortino"] > bm["spy"]["sortino"]
    assert bm["excess_pa"] >= 2 and bm["dd_ratio"] <= 1.2
    assert all(p["cagr"] > p["spy_cagr"] for p in bm["periods"].values()) and len(bm["periods"]) == 2
    assert bm["lights"]["sharpe"] == "yellow" and bm["lights"]["sortino"] == "green"
    assert bm["lights"]["calmar"] in ("green", "yellow", "red")
    assert bm["passed"]
    md = benchmark_md(bm)
    assert "Sortino" in md and "Calmar" in md and "oder Sortino" in md


def test_not_passed_when_sharpe_and_sortino_below_spy():
    idx = pd.bdate_range("2017-01-02", "2026-06-30")
    noise = np.random.default_rng(2).normal(0, 0.01, len(idx))
    spy = pd.Series(100 * np.cumprod(1 + noise * 0.5 + 0.0005), index=idx)
    eq = pd.Series(100 * np.cumprod(1 + noise * 2.0 + 0.0009), index=idx)   # mehr Rendite, viel mehr Risiko
    bm = benchmark(eq, spy)
    assert bm["strategy"]["sortino"] < bm["spy"]["sortino"] and bm["strategy"]["sharpe"] < bm["spy"]["sharpe"]
    assert not bm["passed"]


def test_calmar_light_compares_strategy_with_spy():
    eq, spy = _skewed_pair()
    bm = benchmark(eq, spy)
    diff = bm["strategy"]["calmar"] - bm["spy"]["calmar"]
    assert bm["lights"]["calmar"] == ("green" if diff >= 0 else "yellow" if diff >= -0.1 else "red")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def test_compare_keeps_old_columns_and_appends_sortino_calmar(tmp_path):
    eq, spy = _skewed_pair()
    eq.rename("equity").to_frame().to_parquet(tmp_path / "v9_a.equity.parquet")
    out = compare_runs(["v9_*"], runs=tmp_path, spy=spy)
    lines = [ln for ln in out.splitlines() if ln.startswith("|")]
    head = _cells(lines[0])
    assert head[: len(OLD_HEAD)] == OLD_HEAD                         # alte Spalten an derselben Position
    assert head[len(OLD_HEAD):] == ["Sortino", "Calmar"]             # neue ganz am Ende
    bm = benchmark(eq, spy)
    run = _cells(next(ln for ln in lines if "**v9_a**" in ln))
    spy_row = _cells(next(ln for ln in lines if ln.startswith("| SPY |")))
    assert len(run) == len(head) and len(spy_row) == len(head)
    assert run[4] == f"{bm['strategy']['sharpe']:.2f}".replace(".", ",")
    assert run[-2] == f"{bm['strategy']['sortino']:.2f}".replace(".", ",")
    assert run[-1] == f"{bm['strategy']['calmar']:.2f}".replace(".", ",")
    assert spy_row[-2] == f"{bm['spy']['sortino']:.2f}".replace(".", ",")
    assert spy_row[-1] == f"{bm['spy']['calmar']:.2f}".replace(".", ",")
    assert run[13].startswith("🟢🟡🟢🟢") and len([c for c in run[13] if c in "🟢🟡🔴⚪"]) == 7
    assert "Sortino · Calmar" in out

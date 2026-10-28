"""Langer Backtest: Vorfilter, Historie laden, Diagnose-Bericht und Ablage."""

import json

import numpy as np
import pytest
import pandas as pd

from canslim.backtest.engine import BacktestConfig, eligible_symbols, run_backtest
from canslim.backtest.report import benchmark, build_report, compare_runs, round_trips, save_backtest
from canslim.data.prices import SyntheticPriceProvider
from canslim.pipeline.runs import demo_sic_map


def test_eligible_symbols_drops_never_tradable_stocks():
    idx = pd.bdate_range("2020-01-01", periods=400)
    ok = pd.DataFrame({"close": 50.0, "volume": 1e6, "close_raw": 50.0, "volume_raw": 1e6}, index=idx)
    penny = ok.assign(close=3.0, close_raw=3.0)
    thin = ok.assign(volume=1e4, volume_raw=1e4)
    later = ok.assign(close_raw=np.r_[np.full(300, 5.0), np.full(100, 30.0)])   # erst später über $15
    got = eligible_symbols({"OK": ok, "PENNY": penny, "THIN": thin, "LATER": later}, idx[100], idx[-1])
    assert got == {"OK", "LATER"}


def test_round_trips_merge_partial_exits():
    t = pd.DataFrame([
        {"symbol": "A", "entry_date": "2024-01-02", "first_fill": 100.0, "reason_in": "breakout", "exit_date": "2024-03-01",
         "avg_entry": 100.0, "exit_price": 200.0, "shares": 50, "reason_out": "B2_trim", "return_pct": 100.0},
        {"symbol": "A", "entry_date": "2024-01-02", "first_fill": 100.0, "reason_in": "breakout", "exit_date": "2024-05-01",
         "avg_entry": 100.0, "exit_price": 150.0, "shares": 50, "reason_out": "BRK-06_close_below_10w_on_volume",
         "return_pct": 50.0},
        {"symbol": "B", "entry_date": "2024-02-01", "first_fill": 10.0, "reason_in": "breakout", "exit_date": None,
         "avg_entry": 10.0, "exit_price": 11.0, "shares": 10, "reason_out": "open", "return_pct": 10.0},
    ])
    rt = round_trips(t).set_index("symbol")
    assert rt.loc["A", "return_pct"] == 75.0 and rt.loc["A", "partial_exits"] == 1
    assert rt.loc["A", "reason_out"].startswith("BRK-06") and rt.loc["A", "hold_days"] == 120
    assert not rt.loc["B", "closed"]


def test_report_and_saved_files(tmp_path):
    bars = SyntheticPriceProvider(n_symbols=40, days=800).get_bars()
    idx = bars["SPY"].index
    cfg = BacktestConfig(start=idx[300], end=idx[-1], allow_missing_must=True)
    res = run_backtest(bars, cfg, sic_map=demo_sic_map(list(bars)))
    assert res.cash is not None and len(res.cash) == len(res.equity) and res.universe["eligible"] > 0
    md, summary = build_report(res, bars, cfg, {"runtime_min": 0.1})
    for section in ("## 1. Ergebnis", "## 3. Ausstiege je Regel", "## 4. Einstiege nach Merkmalen",
                    "## 5. Marktrichtung", "## 6. Screening-Trichter", "## 9. Verpasste Gewinner",
                    "## 10. Auffälligkeiten", "Survivorship"):
        assert section in md
    assert {"strategy", "spy", "funnel", "flags"} <= set(summary)
    save_backtest(tmp_path / "bt", res, md, summary, {"x": 1})
    for suffix in (".equity.parquet", ".trades.parquet", ".stats.json", ".curves.parquet", ".journal.jsonl",
                   ".screens.parquet", ".report.md", ".summary.json"):
        assert (tmp_path / f"bt{suffix}").exists(), suffix
    assert json.loads((tmp_path / "bt.summary.json").read_text())["meta"] == {"x": 1}
    assert "Messlatte" in md and "lights" in summary["benchmark"]
    out = compare_runs(["b*"], runs=tmp_path, spy=bars["SPY"]["close"])
    assert "**bt**" in out and "| SPY |" in out
    scr = pd.read_parquet(tmp_path / "bt.screens.parquet")
    assert {"date", "symbol", "tier", "must_failed"} <= set(scr.columns)


def test_load_history_syncs_sec_filers_in_batches(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from canslim.pipeline import runs

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    calls = []

    class Prov:
        def list_symbols(self):
            return ["AAA", "BBB", "ETFX"]

        def exchanges(self):
            return {"AAA": "NYSE", "BBB": "NASDAQ"}

    def fake_sync(provider, syms, start, end):
        calls.append(list(syms))
        idx = pd.bdate_range(start, periods=5)
        return {s: pd.DataFrame({"close": 1.0}, index=idx) for s in syms}

    monkeypatch.setattr(runs, "make_price_provider", lambda demo=False: Prov())
    monkeypatch.setattr(runs, "make_fundamentals", lambda: NS(has_symbol=lambda s: s != "ETFX"))
    monkeypatch.setattr(runs, "sync_bars", fake_sync)
    out = runs.load_history(pd.Timestamp("2016-01-04").date(), pd.Timestamp("2016-02-01").date(), batch=2)
    assert sorted(sum(calls, [])) == ["AAA", "BBB", "DIA", "QQQ", "SPY"]     # ETFs aus der SEC-Liste fallen weg
    assert all(len(c) <= 2 for c in calls) and out["symbols"] == 5 and out["first_year_counts"] == {2016: 5}


def test_backtest_pauses_while_live_jobs_run(monkeypatch):
    from canslim.backtest import engine

    calls = iter([["canslim-screen.service"], ["canslim-screen.service"], []])
    sleeps = []
    monkeypatch.setattr(engine, "_busy_units", lambda units: next(calls))
    monkeypatch.setattr(engine.time, "sleep", sleeps.append)
    monkeypatch.delenv("CANSLIM_YIELD_UNITS", raising=False)
    engine.yield_to_live_jobs()
    assert not sleeps                                        # ohne Umgebungsvariable: nie pausieren
    monkeypatch.setenv("CANSLIM_YIELD_UNITS", "canslim-screen.service")
    engine.yield_to_live_jobs(poll_s=1)
    assert sleeps == [1]                                     # wartet, bis der Dienst fertig ist


def test_compact_screen_keeps_what_the_report_needs():
    from canslim.backtest.engine import compact_screen

    df = pd.DataFrame([{"symbol": "A", "tier": "A", "timing": "near_pivot", "pivot": 10.0, "checks": {"C-02": True},
                        "warnings": ["x"], "must_failed": [], "must_missing": [],
                        "fund_metrics": {"eps_q_growth_last": 30.0, "a01_path": "rising", "raw": [1] * 100}}])
    out = compact_screen(df)
    assert "checks" not in out and "warnings" not in out and out.loc[0, "pivot"] == 10.0
    assert out.loc[0, "fund_metrics"] == {"eps_q_growth_last": 30.0, "a01_path": "rising"}


def _curve(rate_pa: float, start="2017-01-02", end="2026-06-30", dip: float = 0.0) -> pd.Series:
    idx = pd.bdate_range(start, end)
    r = np.full(len(idx), (1 + rate_pa) ** (1 / 252) - 1)
    r[len(idx) // 2] = dip                                          # ein einzelner Einbruch (Drawdown)
    rng = np.random.default_rng(0)
    return pd.Series(100 * np.cumprod(1 + r + rng.normal(0, 0.008, len(idx))), index=idx)


def test_benchmark_lights_follow_the_roadmap_yardstick():
    spy = _curve(0.10, dip=-0.30)
    good = benchmark(_curve(0.16, dip=-0.25), spy)
    assert good["excess_pa"] > 2 and good["lights"]["excess"] == "green"
    assert good["lights"]["periods"] == "green" and set(good["periods"]) == {"bis 2021", "ab 2022"}
    assert good["dd_ratio"] < 1.2 and good["passed"] and not good["suspicious"]
    bad = benchmark(_curve(0.08, dip=-0.50), spy)
    assert bad["lights"]["excess"] == "red" and bad["lights"]["drawdown"] == "red" and not bad["passed"]
    assert 0 <= bad["rolling3y_beat_pct"] <= 100 and bad["rolling3y_n"] > 0
    assert benchmark(_curve(0.40), spy)["suspicious"]


def test_beta_and_alpha_against_spy():
    spy = _curve(0.10)
    r = spy.pct_change().fillna(0)
    lev = 100 * (1 + 1.5 * r).cumprod()                             # 1,5-fach gehebelter SPY: Beta 1,5, kein Alpha
    bm = benchmark(lev, spy)
    assert bm["beta"] == pytest.approx(1.5, abs=0.01) and abs(bm["alpha_pa"]) < 0.5
    assert all(abs(p["beta"] - 1.5) < 0.01 for p in bm["periods"].values())
    plus = 100 * (1 + 1.5 * r + 0.10 / 252).cumprod()               # dazu 10 % p. a. unabhängig vom Markt
    assert benchmark(plus, spy)["alpha_pa"] == pytest.approx(10, abs=0.5)


def test_compare_finds_runs_by_pattern(tmp_path):
    spy = _curve(0.10)
    for n, rate in (("v6_a", 0.15), ("v6_b", 0.05), ("x", 0.1)):
        _curve(rate).rename("equity").to_frame().to_parquet(tmp_path / f"{n}.equity.parquet")
    out = compare_runs(["v6_*"], runs=tmp_path, spy=spy)
    assert "**v6_a**" in out and "**v6_b**" in out and "**x**" not in out
    assert "Keine Läufe" in compare_runs(["nix"], runs=tmp_path, spy=spy)

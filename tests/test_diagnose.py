"""Diagnose eines gespeicherten Backtests (canslim report <name>)."""

import json
import re

import numpy as np
import pandas as pd

from canslim.backtest.diagnose import aufnahmen, forward, save_diagnosis
from canslim.backtest.engine import BacktestConfig, run_backtest
from canslim.backtest.report import build_report, save_backtest
from canslim.data import store
from canslim.data.prices import SyntheticPriceProvider
from canslim.pipeline.runs import demo_sic_map


def test_aufnahmen_start_a_new_series_after_a_gap():
    d = pd.to_datetime(["2024-01-01", "2024-01-08", "2024-03-01", "2024-01-01"])
    rows = pd.DataFrame({"symbol": ["A", "A", "A", "B"], "date": d})
    got = aufnahmen(rows)
    assert list(zip(got["symbol"], got["date"].dt.strftime("%m-%d"))) == [("A", "01-01"), ("A", "03-01"), ("B", "01-01")]


def test_forward_buys_next_open_and_measures_close_after_h_days():
    idx = pd.bdate_range("2024-01-01", periods=10)
    b = pd.DataFrame({"open": np.arange(10.0) + 10, "close": np.arange(10.0) + 10.5}, index=idx)
    f = forward(b, idx[2], {"3": 3})
    assert f["entry_date"] == idx[3] and f["entry"] == 13.0
    assert f["ret 3"] == (16.5 / 13 - 1) * 100 and f["max 3"] == f["ret 3"]
    assert np.isnan(forward(b, idx[8], {"3": 3})["ret 3"])            # Horizont über das Datenende hinaus


def test_report_command_writes_diagnosis_files(tmp_path, monkeypatch):
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    bars = SyntheticPriceProvider(n_symbols=40, days=800).get_bars()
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
    text = (tmp_path / "runs" / "bt.diagnose.md").read_text()
    for section in ("## A. Auswahl", "## B. Ausstieg", "## C. Einstieg", "## D. Große Gewinner", "Survivorship"):
        assert section in text
    js = json.loads((tmp_path / "runs" / "bt.diagnose.json").read_text())
    assert js["name"] == "bt" and {"A", "B", "C", "D", "run"} <= set(js)
    html = (tmp_path / "runs" / "bt.diagnose.html").read_text()
    for part in ("<!doctype html>", "Das Wichtigste in Kürze", "A. Wie gut ist die Auswahl?", "B. Verkaufen wir zu früh?",
                 "C. Kaufen wir zum richtigen Zeitpunkt?", "D. Warum kaufen wir", "Survivorship"):
        assert part in html, part
    assert not re.search(r"\bnan\b", html, re.I)


def test_exit_labels_use_the_rule_prefix():
    from canslim.backtest.diagnose import exit_label

    assert exit_label("LOSS-01_stop_intraday") == "Stop-Loss (Verlustgrenze) (LOSS-01)"
    assert exit_label("unbekannt_x") == "unbekannt_x"


def test_html_tolerates_numbers_saved_as_text():
    from canslim.backtest.diagnose_html import _p

    assert _p("-22.8") == "−22,8 %" and _p(None) == "–" and _p("abc") == "–" and _p(float("nan")) == "–"

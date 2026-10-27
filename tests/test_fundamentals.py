import pandas as pd

from canslim.data.edgar import quarterly_series
from canslim.screen.fundamentals import (consecutive_acceleration, deceleration_warning,
                                         evaluate_fundamentals, yoy_growth)


def _q(values, start="2022-03-31"):
    idx = pd.date_range(start, periods=len(values), freq="QE")
    return pd.Series(values, index=idx, dtype=float)


def test_yoy_compares_same_quarter_prior_year():
    s = _q([1.0, 1.0, 1.0, 1.0, 1.5, 1.2, 1.1, 2.0])
    g = yoy_growth(s)
    assert round(g.iloc[0], 1) == 50.0 and round(g.iloc[-1], 1) == 100.0


def test_negative_base_gives_nan():
    g = yoy_growth(_q([-0.5, 1, 1, 1, 0.5]))
    assert g.isna().iloc[0]


def test_acceleration_and_deceleration():
    assert consecutive_acceleration(pd.Series([10, 20, 30, 45])) == 3
    assert deceleration_warning(pd.Series([100, 30, 25]))      # 100 -> 30 -> 25: -2/3
    assert not deceleration_warning(pd.Series([100, 80, 70]))


def test_evaluate_pass_and_fail():
    eps_q = _q([0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0])     # letztes Q +54 %
    rev_q = _q([10, 11, 12, 13, 13, 14.5, 16, 18])            # +38 %
    eps_y = pd.Series([1.0, 1.3, 1.7, 2.2], index=pd.date_range("2020-12-31", periods=4, freq="YE"))
    r = evaluate_fundamentals(eps_q, rev_q, eps_y, net_income_ttm=30, equity=100)
    assert r.checks["C-02"] and r.checks["C-07"] and r.checks["A-01"] and r.checks["A-02"] and r.checks["A-05"]
    r2 = evaluate_fundamentals(eps_q * 0 + 1, rev_q, eps_y, net_income_ttm=5, equity=100)
    assert r2.checks["C-02"] is False and r2.checks["A-05"] is False


def test_point_in_time_hides_unfiled_quarter_and_derives_q4():
    rows = []
    def add(start, end, val, filed, days):
        rows.append({"metric": "eps_diluted", "tag": "t", "prio": 0, "start": pd.Timestamp(start),
                     "end": pd.Timestamp(end), "days": days, "value": val, "filed": pd.Timestamp(filed),
                     "form": "10-Q", "fy": None, "fp": None})
    add("2023-01-01", "2023-03-31", 1.0, "2023-05-05", 89)
    add("2023-04-01", "2023-06-30", 1.0, "2023-08-05", 90)
    add("2023-07-01", "2023-09-30", 1.0, "2023-11-05", 91)
    add("2023-01-01", "2023-12-31", 5.0, "2024-02-20", 364)
    f = pd.DataFrame(rows)
    before = quarterly_series(f, "eps_diluted", pd.Timestamp("2024-01-15"))
    after = quarterly_series(f, "eps_diluted", pd.Timestamp("2024-03-01"))
    assert pd.Timestamp("2023-12-31") not in before.index          # Q4 noch nicht bekannt
    assert after.loc[pd.Timestamp("2023-12-31"), "value"] == 2.0     # 5 - 3
    assert bool(after.loc[pd.Timestamp("2023-12-31"), "derived"])


def test_only_annual_values_give_empty_quarterly_series():
    # 20-F-Filer: nur Jahreswerte -> leere Quartalsreihe mit Spalten statt KeyError
    f = pd.DataFrame([{"metric": "eps_diluted", "tag": "t", "prio": 0, "start": pd.Timestamp("2024-01-01"),
                       "end": pd.Timestamp("2024-12-31"), "days": 365, "value": 5.0,
                       "filed": pd.Timestamp("2025-03-01"), "form": "20-F", "fy": None, "fp": None}])
    q = quarterly_series(f, "eps_diluted", pd.Timestamp("2025-06-01"))
    assert q.empty and "value" in q.columns


def test_broken_company_data_does_not_stop_the_run(monkeypatch):
    from canslim.pipeline.fundamentals_source import EdgarFundamentals

    src = EdgarFundamentals.__new__(EdgarFundamentals)
    src._frames = {"BAD": pd.DataFrame({"metric": ["eps_diluted"]})}   # kaputte Struktur
    assert src("BAD", pd.Timestamp("2025-01-01")) is None


def test_facts_to_frame_parses_periods_forms_and_instants():
    from canslim.data.edgar import facts_to_frame

    facts = {"facts": {"us-gaap": {
        "EarningsPerShareDiluted": {"units": {"USD/shares": [
            {"start": "2025-01-01", "end": "2025-03-31", "val": 1.5, "filed": "2025-05-01", "form": "10-Q"},
            {"start": "2025-01-01", "end": "2025-03-31", "val": 9.9, "filed": "2025-05-02", "form": "8-K"},
        ]}},
        "StockholdersEquity": {"units": {"USD": [
            {"end": "2025-03-31", "val": 100, "filed": "2025-05-01", "form": "10-Q"},
        ]}},
    }}}
    f = facts_to_frame(facts)
    eps = f[f.metric == "eps_diluted"]
    assert len(eps) == 1 and eps["value"].iloc[0] == 1.5 and eps["days"].iloc[0] == 89   # 8-K verworfen
    eq = f[f.metric == "equity"]
    assert pd.isna(eq["start"].iloc[0]) and pd.isna(eq["days"].iloc[0])
    assert eq["filed"].iloc[0] == pd.Timestamp("2025-05-01")
    assert facts_to_frame({"facts": {}}).empty


def test_fundamentals_are_cached_until_a_new_filing_arrives(monkeypatch):
    from canslim.pipeline.fundamentals_source import EdgarFundamentals

    src = EdgarFundamentals.__new__(EdgarFundamentals)
    src._frames = {"X": pd.DataFrame({"filed": pd.to_datetime(["2025-02-01", "2025-05-01", "2025-08-01"])})}
    calls = []
    monkeypatch.setattr(src, "_evaluate", lambda sym, f, as_of: calls.append(as_of) or len(calls))
    a = src("X", pd.Timestamp("2025-05-10"))
    b = src("X", pd.Timestamp("2025-07-31"))          # keine neue Einreichung -> gleiches Ergebnis aus dem Cache
    c = src("X", pd.Timestamp("2025-08-01"))          # neue Einreichung am Stichtag -> neu rechnen
    assert a == b == 1 and c == 2 and len(calls) == 2


def test_fast_period_pick_and_yoy_equal_the_pandas_versions():
    """Backtest-Beschleunigung: _pick_per_period (numpy) und yoy_growth (Binärsuche) liefern dasselbe wie die
    ursprünglichen pandas-Fassungen – auch bei gleichen Einreichungstagen, fehlenden Werten und anderer Zeiteinheit."""
    import numpy as np

    from canslim.data.edgar import _pick_per_period, _pick_per_period_pandas
    from canslim.screen.fundamentals import _yoy_growth_loop, yoy_growth

    rng = np.random.default_rng(1)
    cols = ["start", "end", "value", "known_since"]
    for it in range(300):
        k = int(rng.integers(1, 40))
        ends = pd.to_datetime("2015-03-31") + pd.to_timedelta(rng.integers(0, 10, k) * 91, unit="D")
        starts = ends - pd.to_timedelta(rng.choice([89, 90, 364], k), unit="D")
        filed = pd.to_datetime("2015-05-01") + pd.to_timedelta(rng.integers(0, 8, k) * 30, unit="D")
        df = pd.DataFrame({"metric": "eps_diluted", "prio": rng.integers(0, 3, k).astype("int8"), "start": starts,
                           "end": ends, "days": (ends - starts).days.astype("float32"),
                           "value": np.where(rng.random(k) < 0.05, np.nan, rng.normal(1, 1, k).round(2)), "filed": filed})
        if it % 3 == 0:
            df = df.astype({"start": "datetime64[s]", "end": "datetime64[s]", "filed": "datetime64[s]"})
        pd.testing.assert_frame_equal(_pick_per_period(df)[cols].reset_index(drop=True),
                                      _pick_per_period_pandas(df)[cols].reset_index(drop=True))
        q = df.drop_duplicates("end").set_index("end")["value"]
        pd.testing.assert_series_equal(yoy_growth(q), _yoy_growth_loop(q.dropna().sort_index()))


def test_frozen_edgar_cache_for_backtests(tmp_path):
    """Backtest (frozen): gespeicherte SEC-Dateien gelten unabhängig vom Alter; Firmen ohne SEC-Daten (404)
    werden vermerkt und nicht bei jedem Lauf neu angefragt. Live: höchstens 24 h alt."""
    import gzip
    import json
    import os
    import time

    import requests

    from canslim.data.edgar import EdgarClient

    calls = []

    def fake_fetch(url):
        calls.append(url)
        r = requests.Response()
        if "CIK0000000002" in url:
            r.status_code = 404
            r.url = url
            r._content = b"{}"
            r.raise_for_status()
        r.status_code, r._content = 200, json.dumps({"facts": {"new": 1}}).encode()
        return r

    old = tmp_path / "facts_1.json.gz"
    old.write_bytes(gzip.compress(json.dumps({"facts": {"old": 1}}).encode()))
    week_ago = time.time() - 7 * 86400
    os.utime(old, (week_ago, week_ago))
    frozen = EdgarClient("Test test@example.com", cache_dir=tmp_path, frozen=True)
    frozen.fetch = fake_fetch
    assert frozen.company_facts(1) == {"facts": {"old": 1}} and not calls          # alt, aber gültig
    for _ in range(2):
        try:
            frozen.company_facts(2)
        except requests.HTTPError:
            pass
    assert len(calls) == 1 and frozen.company_facts(2) == {"facts": {}}             # 404 nur einmal gefragt
    live = EdgarClient("Test test@example.com", cache_dir=tmp_path)
    live.fetch = fake_fetch
    assert live.company_facts(1) == {"facts": {"new": 1}} and len(calls) == 2         # live: neu geladen

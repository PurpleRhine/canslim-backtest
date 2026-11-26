"""C12b: Sharadar-Tabellen -> Backtest-Formate (build-cache), SharadarFundamentals, Quelle-Schalter, Delisting.

Alles offline mit synthetischen Mini-Tabellen im Sharadar-Format unter tmp_path.
"""

import json

import numpy as np
import pandas as pd
import pytest

import canslim.backtest.engine as engine
from canslim.backtest.engine import BacktestConfig, run_backtest
from canslim.backtest.simbroker import SimBroker
from canslim.config import P
from canslim.data import BAR_COLUMNS, RAW_COLUMNS, sharadar
from canslim.data.prices import SyntheticPriceProvider


def _sc():
    from canslim.data import sharadar_cache
    return sharadar_cache


# ---------------------------------------------------------------- synthetische Sharadar-Tabellen

def _tickers() -> pd.DataFrame:
    rows = [
        # table, permaticker, ticker, exchange, isdelisted, category, siccode, sicindustry
        ("SEP", 101, "AAA", "NYSE", "N", "Domestic Common Stock", "3674", "Semiconductors & Related Devices"),
        ("SEP", 102, "DEAD1", "NASDAQ", "Y", "Domestic Common Stock Primary Class", "6022", "State Commercial Banks"),
        ("SEP", 103, "OTCD", "OTC", "Y", "Domestic Common Stock", "6022", "State Commercial Banks"),
        ("SEP", 104, "MKT", "NYSEMKT", "N", "Domestic Common Stock", "1311", "Crude Petroleum & Natural Gas"),
        ("SEP", 105, "PREF", "NYSE", "N", "Domestic Preferred Stock", "6022", "State Commercial Banks"),
        ("SEP", 106, "ADRX", "NYSE", "N", "ADR Common Stock", "2834", "Pharmaceutical Preparations"),
        ("SEP", 107, "OTCA", "OTC", "N", "Domestic Common Stock", "6022", "State Commercial Banks"),
        ("SEP", 108, "ETFX", "NYSEARCA", "N", "ETF", None, None),
        ("SF1", 101, "AAA", "NYSE", "N", "Domestic Common Stock", "3674", "Semiconductors & Related Devices"),
        ("SFP", 201, "SPY", "NYSEARCA", "N", "ETF", None, None),
        ("SFP", 202, "QQQ", "NASDAQ", "N", "ETF", None, None),
        ("SFP", 203, "DIA", "NYSEARCA", "N", "ETF", None, None),
    ]
    cols = ["table", "permaticker", "ticker", "exchange", "isdelisted", "category", "siccode", "sicindustry"]
    df = pd.DataFrame(rows, columns=cols)
    df["permaticker"] = df["permaticker"].astype(float)
    return df


def _price_rows(ticker: str, dates: pd.DatetimeIndex, base: float, split_factor: float = 2.0,
                div_factor: float = 0.98) -> pd.DataFrame:
    """SEP-Zeilen: open/high/low/close split-adjustiert, closeadj zusätzlich dividendenadjustiert, closeunadj roh."""
    n = len(dates)
    close = base * (1 + 0.001 * np.arange(n))
    return pd.DataFrame({
        "ticker": ticker, "date": dates, "open": close * 0.99, "high": close * 1.01, "low": close * 0.98,
        "close": close, "volume": np.full(n, 2_000_000.0), "closeadj": close * div_factor,
        "closeunadj": close * split_factor, "lastupdated": dates})


def _write_tables(src, dates=None, with_sfp=True, sep_rows_per_group=7):
    import pyarrow as pa
    import pyarrow.parquet as pq

    src.mkdir(parents=True, exist_ok=True)
    dates = dates if dates is not None else pd.bdate_range("2000-01-03", periods=30)
    _tickers().to_parquet(src / "TICKERS.parquet")
    sep = pd.concat([_price_rows("AAA", dates, 50.0), _price_rows("DEAD1", dates[:12], 30.0),
                     _price_rows("OTCD", dates[:20], 20.0), _price_rows("MKT", dates, 25.0),
                     _price_rows("PREF", dates, 25.0), _price_rows("ADRX", dates, 40.0),
                     _price_rows("OTCA", dates, 10.0), _price_rows("ETFX", dates, 10.0)])
    sep = sep.sample(frac=1.0, random_state=1).reset_index(drop=True)       # Reihenfolge der Datei egal
    pq.write_table(pa.Table.from_pandas(sep, preserve_index=False), src / "SEP.parquet",
                   row_group_size=sep_rows_per_group)
    if with_sfp:
        sfp = pd.concat([_price_rows(s, dates, 300.0, split_factor=1.0) for s in ("SPY", "QQQ", "DIA")])
        sfp.to_parquet(src / "SFP.parquet", index=False)
    _sf1().to_parquet(src / "SF1.parquet", index=False)
    _actions().to_parquet(src / "ACTIONS.parquet", index=False)


def _actions() -> pd.DataFrame:
    """ACTIONS ohne Split im Universum (C16: build-cache schreibt splits.parquet)."""
    return pd.DataFrame({"date": pd.to_datetime(["2000-01-10", "2000-01-12"]), "action": ["dividend", "split"],
                         "ticker": ["AAA", "ETFX"], "value": [0.5, 2.0]})


def _sf1() -> pd.DataFrame:
    rows = []
    # AAA: Quartale 1999Q1 .. 2000Q4, eingereicht 40 Tage nach Quartalsende; EPS steigt
    for i, end in enumerate(pd.date_range("1999-03-31", periods=8, freq="QE")):
        rows.append(("AAA", "ARQ", end, end + pd.Timedelta(days=40), 0.5 + 0.1 * i, 100e6 + 1e7 * i,
                     20e6, 25e6, 400e6))
        rows.append(("AAA", "MRQ", end, end + pd.Timedelta(days=40), 99.0, 1.0, 1.0, 1.0, 1.0))  # nie genutzt
    for y in (1999, 2000):
        end = pd.Timestamp(f"{y}-12-31")
        rows.append(("AAA", "ARY", end, end + pd.Timedelta(days=60), 2.0 + (y - 1999), 450e6, 80e6, 100e6, 400e6))
    rows.append(("PREF", "ARQ", pd.Timestamp("1999-12-31"), pd.Timestamp("2000-02-10"), 1.0, 1.0, 1.0, 1.0, 1.0))
    return pd.DataFrame(rows, columns=["ticker", "dimension", "reportperiod", "datekey", "epsdil", "revenue",
                                       "netinc", "ebt", "equity"])


@pytest.fixture
def built(tmp_path):
    src, dest = tmp_path / "sharadar", tmp_path / "sharadar_cache"
    _write_tables(src)
    info = _sc().build_cache(src=src, dest=dest, buckets=3)
    return src, dest, info


# ---------------------------------------------------------------- build-cache

def test_default_tables_include_sfp():
    assert "SFP" in sharadar.DEFAULT_TABLES


def test_build_cache_writes_bars_exchanges_sic_and_fundamentals(built):
    src, dest, info = built
    for f in ("exchanges.json", "sic.json", "fundamentals.parquet", "tickers.parquet"):
        assert (dest / f).exists(), f
    bars = pd.read_parquet(dest / "bars" / "AAA.parquet")
    assert list(bars.columns) == BAR_COLUMNS + RAW_COLUMNS
    assert bars.index.is_monotonic_increasing and len(bars) == 30 and bars.index.name == "timestamp"
    sep = pd.read_parquet(src / "SEP.parquet")
    raw = sep[sep["ticker"] == "AAA"].sort_values("date").set_index("date")
    # wie Alpaca Adjustment.ALL: split- und dividendenbereinigt; Rohwerte = damals gehandelt
    np.testing.assert_allclose(bars["close"], raw["closeadj"])
    np.testing.assert_allclose(bars["open"], raw["open"] * raw["closeadj"] / raw["close"])
    np.testing.assert_allclose(bars["high"], raw["high"] * 0.98)
    np.testing.assert_allclose(bars["volume"], raw["volume"])
    np.testing.assert_allclose(bars["close_raw"], raw["closeunadj"])
    np.testing.assert_allclose(bars["volume_raw"], raw["volume"] / 2.0)        # Split 2:1 -> halbe Stückzahl
    sic = json.loads((dest / "sic.json").read_text())
    assert sic["AAA"] == {"sic": "3674", "name": "Semiconductors & Related Devices"}
    ex = json.loads((dest / "exchanges.json").read_text())
    assert ex["AAA"] == "NYSE" and ex["DEAD1"] == "NASDAQ" and ex["MKT"] == "AMEX"
    assert info["stocks"] == len(ex)


def test_universe_has_delisted_common_stocks_without_etf_preferred_adr(built):
    _, dest, info = built
    files = {f.stem for f in (dest / "bars").glob("*.parquet")}
    assert {"AAA", "DEAD1", "OTCD", "MKT"} <= files                       # OTCD: delistet, zuletzt OTC
    assert not files & {"PREF", "ADRX", "ETFX", "OTCA"}                    # OTCA: aktiv, nie gelistet
    assert {"SPY", "QQQ", "DIA"} <= files                                  # Index-ETFs aus SFP
    assert len(pd.read_parquet(dest / "bars" / "DEAD1.parquet")) == 12
    t = pd.read_parquet(dest / "tickers.parquet").set_index("ticker")
    assert t.loc["DEAD1", "permaticker"] == 102 and t.loc["DEAD1", "isdelisted"] == "Y"
    assert info["delisted"] == 2


def test_build_cache_requires_sfp_and_names_the_command(tmp_path):
    src = tmp_path / "sharadar"
    _write_tables(src, with_sfp=False)
    with pytest.raises(SystemExit) as ei:
        _sc().build_cache(src=src, dest=tmp_path / "cache")
    assert "canslim sharadar sync --tables SFP" in str(ei.value)


def test_cli_build_cache(tmp_path, monkeypatch):
    from canslim import cli

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    _write_tables(tmp_path / "sharadar")
    cli.main(["sharadar", "build-cache"])
    assert (tmp_path / "sharadar_cache" / "bars" / "AAA.parquet").exists()


# ---------------------------------------------------------------- Fundamentaldaten point-in-time

def test_sharadar_fundamentals_point_in_time(built):
    from canslim.pipeline.fundamentals_source import EdgarFundamentals, SharadarFundamentals

    _, dest, _ = built
    fund = SharadarFundamentals(dest / "fundamentals.parquet")
    assert isinstance(fund, EdgarFundamentals)                            # dieselbe Schnittstelle
    assert fund.has_symbol("AAA") and not fund.has_symbol("ZZZ") and fund.cik("AAA") is None
    f = fund.frame("AAA")
    assert {"metric", "prio", "start", "end", "days", "value", "filed"} <= set(f.columns)
    assert set(f["metric"].astype(str)) == {"eps_diluted", "revenue", "net_income", "pretax_income", "equity"}
    assert 99.0 not in set(f["value"])                                     # MRQ (restated) wird nicht genutzt
    # 2000Q3 (Ende 30.09.) wird am 09.11.2000 bekannt
    before = fund("AAA", pd.Timestamp("2000-11-08"))
    after = fund("AAA", pd.Timestamp("2000-11-09"))
    assert before.metrics["last_quarter_end"] == "2000-06-30"
    assert after.metrics["last_quarter_end"] == "2000-09-30"
    assert fund("ZZZ", pd.Timestamp("2000-11-09")) is None


def test_sharadar_fundamentals_no_lookahead(tmp_path):
    """Ergebnis zum Stichtag ist gleich, ob spätere Einreichungen in der Datei stehen oder nicht."""
    from canslim.pipeline.fundamentals_source import SharadarFundamentals

    src = tmp_path / "sharadar"
    _write_tables(src)
    full = _sc().build_cache(src=src, dest=tmp_path / "full", buckets=2)
    assert full["fundamental_rows"] > 0
    as_of = pd.Timestamp("2000-08-20")
    sf1 = pd.read_parquet(src / "SF1.parquet")
    sf1[sf1["datekey"] <= as_of].to_parquet(src / "SF1.parquet", index=False)
    _sc().build_cache(src=src, dest=tmp_path / "cut", buckets=2)
    a = SharadarFundamentals(tmp_path / "full" / "fundamentals.parquet")("AAA", as_of)
    b = SharadarFundamentals(tmp_path / "cut" / "fundamentals.parquet")("AAA", as_of)
    assert a.metrics == b.metrics and a.checks == b.checks
    assert max(a.metrics["last_quarter_end"], "") <= "2000-06-30"


# ---------------------------------------------------------------- Schalter und Laden

def test_default_source_is_alpaca_and_backtest_reads_local_bars(tmp_path, monkeypatch):
    from canslim.pipeline import runs

    assert P("implementation", "data", "source") == "alpaca"
    assert BacktestConfig(start=pd.Timestamp("2020-01-01"), end=pd.Timestamp("2020-12-31")).close_delisted is False
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))

    class Stop(Exception):
        pass

    def fake_load_all_bars(**kw):
        raise Stop

    monkeypatch.setattr(runs.store, "load_all_bars", fake_load_all_bars)
    with pytest.raises(Stop):                                  # Alpaca-Pfad: data/bars wie bisher
        runs.run_backtest_with_report(name="x")


def test_sharadar_source_without_cache_names_build_command(tmp_path, monkeypatch):
    from canslim.pipeline import runs

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    monkeypatch.setitem(P("implementation", "data"), "source", "sharadar")
    with pytest.raises(SystemExit) as ei:
        runs.run_backtest_with_report(name="x")
    assert "canslim sharadar build-cache" in str(ei.value)


def test_load_cache_bars_only_from_since(built):
    _, dest, _ = built
    dates = pd.bdate_range("2000-01-03", periods=30)
    bars = _sc().load_cache_bars(since=dates[15], columns=["close", "close_raw"], dtype="float32", dest=dest)
    assert "DEAD1" not in bars                                  # endet vor dem Ladebeginn
    assert bars["AAA"].index[0] == dates[15] and list(bars["AAA"].columns) == ["close", "close_raw"]
    assert bars["AAA"]["close"].dtype == np.float32
    assert len(_sc().load_cache_bars(dest=dest)["DEAD1"]) == 12


# ---------------------------------------------------------------- Delisting

def _delist_run(close_delisted: bool, monkeypatch, delisted=frozenset({"SYN001"})):
    bars = SyntheticPriceProvider(n_symbols=12, days=420).get_bars()
    idx = bars["SPY"].index
    last = idx[360]
    bars["SYN001"] = bars["SYN001"].loc[:last]                    # Kursreihe endet (Delisting)
    calls = {"n": 0}

    def fake_manage_day(pf, broker, *a, **kw):                  # kauft einmal SYN001, sonst nichts
        calls["n"] += 1
        if calls["n"] == 1:
            broker.buy("SYN001", 10, "test")
        return []

    monkeypatch.setattr(engine, "manage_day", fake_manage_day)
    monkeypatch.setattr(engine, "eligible_symbols", lambda stocks, s, e: set(stocks))
    cfg = BacktestConfig(start=idx[340], end=idx[-1], allow_missing_must=True, close_delisted=close_delisted,
                         delisted_symbols=delisted)
    return run_backtest(bars, cfg), bars, last, idx


def test_delisting_closes_position_at_last_close(monkeypatch):
    res, bars, last, idx = _delist_run(True, monkeypatch)
    t = res.trades.set_index("symbol").loc["SYN001"]
    assert t["reason_out"] == "DELIST"
    assert t["exit_date"] == idx[idx.get_loc(last) + 1]                  # erster Handelstag ohne Kurs
    assert t["exit_price"] == pytest.approx(float(bars["SYN001"]["close"].iloc[-1]), rel=1e-6)
    assert res.positions.iloc[-1] == 0


def test_series_end_of_active_stock_is_no_delisting(monkeypatch):
    """Datenstand SEP einen Tag hinter SFP: aktive Aktie (nicht isdelisted) darf nicht als DELIST schließen."""
    res, _, _, _ = _delist_run(True, monkeypatch, delisted=frozenset())
    t = res.trades.set_index("symbol").loc["SYN001"]
    assert t["reason_out"] == "open"


def test_load_delisted_from_tickers(built):
    _, dest, _ = built
    assert _sc().load_delisted(dest) == {"DEAD1", "OTCD"}


def test_without_switch_delisted_position_stays_frozen(monkeypatch):
    res, _, _, _ = _delist_run(False, monkeypatch)
    t = res.trades.set_index("symbol").loc["SYN001"]
    assert t["reason_out"] == "open"                                       # bisheriges Verhalten


def test_delisting_switch_changes_nothing_without_delistings():
    bars = SyntheticPriceProvider(n_symbols=20, days=650).get_bars()
    idx = bars["SPY"].index
    kw = dict(start=idx[320], end=idx[-1], allow_missing_must=True)
    a = run_backtest({k: v.copy() for k, v in bars.items()}, BacktestConfig(**kw))
    b = run_backtest({k: v.copy() for k, v in bars.items()}, BacktestConfig(**kw, close_delisted=True))
    pd.testing.assert_series_equal(a.equity, b.equity)
    pd.testing.assert_frame_equal(a.trades, b.trades)


def test_simbroker_force_close():
    sim = SimBroker(10_000, slippage_bps=0)
    sim._fill_buy("X", pd.Timestamp("2020-01-02"), 10, 100.0, "t")
    sim.set_stop("X", 10, 90.0)
    sim.force_close("X", pd.Timestamp("2020-02-03"), 80.0, "DELIST")
    assert not sim.held and not sim.stops and sim.cash() == pytest.approx(10_000 - 1000 + 800)
    assert sim.trades[-1]["reason_out"] == "DELIST"


# ---------------------------------------------------------------- End-zu-End mit source: sharadar

def test_end_to_end_backtest_with_sharadar_source(tmp_path, monkeypatch):
    from canslim.pipeline import runs

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    monkeypatch.setitem(P("implementation", "data"), "source", "sharadar")

    def no_network(*a, **kw):
        raise AssertionError("kein SEC-/Alpaca-Zugriff mit source: sharadar")

    monkeypatch.setattr(runs, "make_fundamentals", no_network)
    monkeypatch.setattr(runs, "make_price_provider", no_network)
    monkeypatch.setattr(runs, "load_sic_map", no_network)

    # synthetische Kurse im SEP/SFP-Format, ein Teil der Aktien delistet
    syn = SyntheticPriceProvider(n_symbols=24, days=520).get_bars()
    src = tmp_path / "sharadar"
    src.mkdir()
    def rows(sym, df):
        return pd.DataFrame({"ticker": sym, "date": df.index, "open": df["open"], "high": df["high"],
                             "low": df["low"], "close": df["close"], "volume": df["volume"],
                             "closeadj": df["close"], "closeunadj": df["close"], "lastupdated": df.index})
    stocks = [s for s in syn if s.startswith("SYN")]
    sep = pd.concat([rows(s, syn[s].iloc[: 400 if i % 5 == 0 else None]) for i, s in enumerate(stocks)])
    sep.to_parquet(src / "SEP.parquet", index=False)
    pd.concat([rows(s, syn[s]) for s in ("SPY", "QQQ", "DIA")]).to_parquet(src / "SFP.parquet", index=False)
    t = pd.DataFrame({"table": "SEP", "permaticker": range(len(stocks)), "ticker": stocks,
                      "exchange": ["NYSE" if i % 2 else "NASDAQ" for i in range(len(stocks))],
                      "isdelisted": ["Y" if i % 5 == 0 else "N" for i in range(len(stocks))],
                      "category": "Domestic Common Stock", "siccode": [("3674", "7372", "2834")[i % 3]
                                                                       for i in range(len(stocks))],
                      "sicindustry": "X"})
    t.to_parquet(src / "TICKERS.parquet", index=False)
    _sf1().assign(ticker="SYN000").to_parquet(src / "SF1.parquet", index=False)
    _actions().to_parquet(src / "ACTIONS.parquet", index=False)
    _sc().build_cache()
    idx = syn["SPY"].index
    out = runs.run_backtest_with_report(start=str(idx[330].date()), end=str(idx[-1].date()), name="sh_e2e")
    assert (tmp_path / "runs" / "sh_e2e.report.md").exists()
    summary = json.loads((tmp_path / "runs" / "sh_e2e.summary.json").read_text())
    assert summary["meta"]["data_source"] == "sharadar"
    assert "Sharadar" in summary["meta"]["fundamentals"]
    assert out["stats"]


def test_report_and_compare_use_bars_of_the_runs_source(tmp_path, monkeypatch):
    """Nach einem Sharadar-Lauf lesen Diagnose, Analyse-Dateien und compare die Kurse aus dem Sharadar-Cache,
    alte Läufe weiter aus data/bars (gemischter Vergleich)."""
    from canslim.backtest import diagnose, forward
    from canslim.backtest.report import compare_runs
    from canslim.cli import main
    from canslim.data import store

    test_end_to_end_backtest_with_sharadar_source(tmp_path, monkeypatch)
    assert not (tmp_path / "bars").exists()                     # keine Alpaca-Ablage vorhanden
    assert _sc().bars_dir_for_run({"data_source": "sharadar"}) == tmp_path / "sharadar_cache" / "bars"
    assert _sc().bars_dir_for_run({}) == tmp_path / "bars"
    assert _sc().run_meta("sh_e2e")["data_source"] == "sharadar"

    seen = {}
    orig = diagnose._bars

    def spy_bars(*a, **kw):
        out = orig(*a, **kw)
        seen.update(out)
        return out

    monkeypatch.setattr(diagnose, "_bars", spy_bars)
    main(["report", "sh_e2e"])
    assert "SPY" in seen and len(seen) > 1
    fw = pd.read_parquet(tmp_path / "runs" / "sh_e2e.forward.analysis.parquet")
    assert fw["spy_ret_21"].notna().any() and fw["ret_21"].notna().any()
    mk = pd.read_parquet(tmp_path / "runs" / "sh_e2e.market.analysis.parquet")
    cache_spy = pd.read_parquet(tmp_path / "sharadar_cache" / "bars" / "SPY.parquet")["close"]
    assert len(mk) and mk.set_index("date")["spy_close"].iloc[-1] == pytest.approx(float(cache_spy.iloc[-1]))
    curves = pd.read_parquet(tmp_path / "runs" / "sh_e2e.curves.parquet").drop(columns="market", errors="ignore")
    curves.to_parquet(tmp_path / "runs" / "sh_e2e.curves.parquet")             # Ersatz-Marktzustand aus dem Cache
    assert forward.market_analysis("sh_e2e")["market"].notna().any()

    # gemischter Vergleich: alter Lauf (ohne data_source) mit Alpaca-SPY aus data/bars
    eq = pd.read_parquet(tmp_path / "runs" / "sh_e2e.equity.parquet")
    eq.to_parquet(tmp_path / "runs" / "alt.equity.parquet")
    spy = pd.read_parquet(tmp_path / "sharadar_cache" / "bars" / "SPY.parquet")
    store.save_bars("SPY", spy.mul(np.linspace(1.0, 2.0, len(spy)), axis=0))       # anderer Verlauf
    out = compare_runs(["sh_e2e", "alt"])
    rows = {l.split("|")[1].strip(): l for l in out.splitlines() if l.startswith("| **")}
    assert "–" not in rows["**sh_e2e**"].split("|")[2]                     # bewertet mit SPY aus dem Cache
    assert rows["**sh_e2e**"] != rows["**alt**"].replace("**alt**", "**sh_e2e**")   # andere SPY-Quelle

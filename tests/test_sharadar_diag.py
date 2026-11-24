"""C14: Diagnose-Schalter für Sharadar-Läufe (implementation.data).

sharadar_survivors_only, sharadar_fundamentals (sf1|edgar), market_source (universe|alpaca) – nur mit
source: sharadar wirksam, Standard = bisheriges Verhalten. Alles offline mit synthetischen Daten.
"""

import json

import numpy as np
import pandas as pd
import pytest

import canslim.backtest.engine as engine
from canslim.config import P
from canslim.pipeline.runs import BAR_COLUMNS as RUN_COLUMNS   # Spalten wie im Backtest (mit *_raw)
from canslim.data.prices import SyntheticPriceProvider

DIAG_KEYS = ("sharadar_survivors_only", "sharadar_fundamentals", "market_source")


class Stop(Exception):
    pass


def _rows(sym, df):
    return pd.DataFrame({"ticker": sym, "date": df.index, "open": df["open"], "high": df["high"],
                         "low": df["low"], "close": df["close"], "volume": df["volume"],
                         "closeadj": df["close"], "closeunadj": df["close"], "lastupdated": df.index})


def _sf1(ticker: str) -> pd.DataFrame:
    rows = []
    for i, end in enumerate(pd.date_range("2018-03-31", periods=8, freq="QE")):
        rows.append((ticker, "ARQ", end, end + pd.Timedelta(days=40), 0.5 + 0.1 * i, 100e6 + 1e7 * i,
                     20e6, 25e6, 400e6))
    return pd.DataFrame(rows, columns=["ticker", "dimension", "reportperiod", "datekey", "epsdil", "revenue",
                                       "netinc", "ebt", "equity"])


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Sharadar-Cache (jede 5. Aktie delistet, endet früher) und eine Alpaca-Ablage data/bars mit anderen
    Kursen und Börsen. Gibt (tmp_path, syn) zurück."""
    from canslim.data import sharadar_cache, store

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    syn = SyntheticPriceProvider(n_symbols=24, days=520).get_bars()
    src = tmp_path / "sharadar"
    src.mkdir()
    stocks = [s for s in syn if s.startswith("SYN")]
    sep = pd.concat([_rows(s, syn[s].iloc[: 400 if i % 5 == 0 else None]) for i, s in enumerate(stocks)])
    sep.to_parquet(src / "SEP.parquet", index=False)
    pd.concat([_rows(s, syn[s]) for s in ("SPY", "QQQ", "DIA")]).to_parquet(src / "SFP.parquet", index=False)
    t = pd.DataFrame({"table": "SEP", "permaticker": range(len(stocks)), "ticker": stocks,
                      "exchange": ["NYSE" if i % 2 else "NASDAQ" for i in range(len(stocks))],
                      "isdelisted": ["Y" if i % 5 == 0 else "N" for i in range(len(stocks))],
                      "category": "Domestic Common Stock", "siccode": [("3674", "7372", "2834")[i % 3]
                                                                       for i in range(len(stocks))],
                      "sicindustry": "X"})
    t.to_parquet(src / "TICKERS.parquet", index=False)
    _sf1("SYN001").to_parquet(src / "SF1.parquet", index=False)
    sharadar_cache.build_cache()

    # Alpaca-Ablage: andere Kurse (anderer Seed), andere Börsenzuordnung, mehr als min_exchange_stocks Aktien
    alp = SyntheticPriceProvider(n_symbols=120, days=520, seed=11).get_bars()
    for s, b in alp.items():
        b = b.copy()
        b["close_raw"] = b["close"]
        b["volume_raw"] = b["volume"] * (1.5 if s.endswith("3") else 1.0)
        store.save_bars(s, b)
    store.save_exchanges({s: ("NASDAQ" if i % 2 else "NYSE") for i, s in enumerate(sorted(alp))
                          if s.startswith("SYN")})
    return tmp_path, syn


def _set(monkeypatch, **kw):
    monkeypatch.setitem(P("implementation", "data"), "source", "sharadar")
    for k, v in kw.items():
        monkeypatch.setitem(P("implementation", "data"), k, v)


def _capture(monkeypatch):
    """run_backtest abfangen: Argumente merken, dann abbrechen (schnell)."""
    seen = {}

    def fake(bars, cfg, fund=None, **kw):
        seen.update(bars=bars, cfg=cfg, fund=fund, **kw)
        raise Stop

    monkeypatch.setattr(engine, "run_backtest", fake)
    return seen


def _no_network(monkeypatch):
    from canslim.pipeline import runs

    def boom(*a, **kw):
        raise AssertionError("kein SEC-/Alpaca-Zugriff erwartet")

    monkeypatch.setattr(runs, "make_fundamentals", boom)
    monkeypatch.setattr(runs, "make_price_provider", boom)
    monkeypatch.setattr(runs, "load_sic_map", boom)


def _weekdays():
    days = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4}
    return tuple(days[d.lower()[:3]] for d in P("implementation", "schedule", "full_screen_days"))


def _run(syn, name="d"):
    from canslim.pipeline import runs

    idx = syn["SPY"].index
    return runs.run_backtest_with_report(start=str(idx[330].date()), end=str(idx[-1].date()), name=name)


# ---------------------------------------------------------------- Standardwerte

def test_defaults_in_params():
    d = P("implementation", "data")
    assert d["sharadar_survivors_only"] is False
    assert d["sharadar_fundamentals"] == "sf1"
    assert d["market_source"] == "universe"


def test_defaults_change_nothing_against_previous_sharadar_run(env, monkeypatch):
    """Mit den Standardwerten rechnet der Lauf genau wie bisher: run_backtest mit Cache-Kursen, SF1,
    Cache-SIC/-Börsen, Delisting-Liste und ohne fremde Marktindizes; Ergebnis gleich der direkten Rechnung."""
    from canslim.data import sharadar_cache
    from canslim.pipeline.fundamentals_source import SharadarFundamentals

    tmp_path, syn = env
    _set(monkeypatch)
    _no_network(monkeypatch)
    results = []
    real = engine.run_backtest

    def keep(*a, **kw):
        assert kw.get("direction_bars") is None
        results.append(real(*a, **kw))
        return results[-1]

    monkeypatch.setattr(engine, "run_backtest", keep)
    _run(syn, "sh_def")
    summary = json.loads((tmp_path / "runs" / "sh_def.summary.json").read_text())
    assert summary["meta"]["data_diag"] == {"sharadar_survivors_only": False, "sharadar_fundamentals": "sf1",
                                            "market_source": "universe"}
    assert "Sharadar SF1" in summary["meta"]["fundamentals"]

    # Referenz: bisheriger Sharadar-Lauf (C12b) direkt zusammengesetzt
    idx = syn["SPY"].index
    since = pd.Timestamp(idx[330]) - pd.Timedelta(days=900)
    bars = sharadar_cache.load_cache_bars(since=since, columns=RUN_COLUMNS, dtype="float32")
    cached = sharadar_cache.load_sic_map()
    cfg = engine.BacktestConfig(start=pd.Timestamp(idx[330]), end=pd.Timestamp(idx[-1]),
                                screen_weekdays=_weekdays(), close_delisted=True,
                                delisted_symbols=frozenset(sharadar_cache.load_delisted()))
    ref = real(bars, cfg, SharadarFundamentals(sharadar_cache.fundamentals_path()),
               exchanges=sharadar_cache.load_exchanges(),
               sic_map={s: cached[s] for s in sorted(bars) if s in cached and cached[s].get("sic")})
    pd.testing.assert_series_equal(results[0].equity, ref.equity)
    pd.testing.assert_frame_equal(results[0].trades, ref.trades)


def test_defaults_set_explicitly_give_same_arguments(env, monkeypatch):
    _, syn = env
    _no_network(monkeypatch)
    _set(monkeypatch)
    a = _capture(monkeypatch)
    with pytest.raises(Stop):
        _run(syn)
    _set(monkeypatch, sharadar_survivors_only=False, sharadar_fundamentals="sf1", market_source="universe")
    b = _capture(monkeypatch)
    with pytest.raises(Stop):
        _run(syn)
    assert sorted(a["bars"]) == sorted(b["bars"]) and a["exchanges"] == b["exchanges"]
    assert a["sic_map"] == b["sic_map"] and a["cfg"] == b["cfg"]
    assert a.get("direction_bars") is None and b.get("direction_bars") is None


# ---------------------------------------------------------------- 1. nur Überlebende

def test_survivors_only_drops_delisted_everywhere(env, monkeypatch):
    from canslim.data import sharadar_cache

    _, syn = env
    _no_network(monkeypatch)
    _set(monkeypatch, sharadar_survivors_only=True)
    seen = _capture(monkeypatch)
    with pytest.raises(Stop):
        _run(syn)
    dead = sharadar_cache.load_delisted()
    assert dead                                                      # die Testdaten haben delistete Aktien
    bars = seen["bars"]
    assert not dead & set(bars)
    assert {"SPY", "QQQ", "DIA"} <= set(bars)                        # Index-ETFs bleiben
    assert len([s for s in bars if s.startswith("SYN")]) == 24 - len(dead)
    assert not dead & set(seen["exchanges"]) and not dead & set(seen["sic_map"])
    assert seen["cfg"].delisted_symbols == frozenset()


# ---------------------------------------------------------------- 2. Fundamentaldaten aus EDGAR

def test_edgar_fundamentals_and_sec_sic(env, monkeypatch):
    from canslim.pipeline import runs

    _, syn = env
    _set(monkeypatch, sharadar_fundamentals="edgar")
    calls = {}

    class FakeEdgar:
        def __call__(self, symbol, as_of):
            return None

    fake = FakeEdgar()

    def mk(frozen=False):
        calls["frozen"] = frozen
        return fake

    def sic(symbols, fundamentals=None, refresh=True):
        calls["sic"] = (list(symbols), fundamentals, refresh)
        return {s: {"sic": "9999", "name": "SEC"} for s in symbols if s.startswith("SYN")}

    monkeypatch.setattr(runs, "make_fundamentals", mk)
    monkeypatch.setattr(runs, "load_sic_map", sic)
    seen = _capture(monkeypatch)
    with pytest.raises(Stop):
        _run(syn)
    assert seen["fund"] is fake and calls["frozen"] is True
    syms, f, refresh = calls["sic"]
    assert syms == sorted(seen["bars"]) and f is fake and refresh is False
    assert {v["sic"] for v in seen["sic_map"].values()} == {"9999"}


def test_edgar_without_user_agent_stops_with_message(env, monkeypatch):
    from canslim.pipeline import runs

    _, syn = env
    _set(monkeypatch, sharadar_fundamentals="edgar")
    monkeypatch.setattr(runs, "make_fundamentals", lambda frozen=False: None)
    _capture(monkeypatch)
    with pytest.raises(SystemExit) as ei:
        _run(syn)
    assert "SEC_USER_AGENT" in str(ei.value)


def test_unknown_switch_values_are_rejected(env, monkeypatch):
    _, syn = env
    _no_network(monkeypatch)
    _capture(monkeypatch)
    _set(monkeypatch, sharadar_fundamentals="xbrl")
    with pytest.raises(SystemExit):
        _run(syn)
    _set(monkeypatch, sharadar_fundamentals="sf1", market_source="ibd")
    with pytest.raises(SystemExit):
        _run(syn)


# ---------------------------------------------------------------- 3. Marktrichtung aus der Alpaca-Ablage

def test_exchange_volume_from_store_equals_exchange_volume(env):
    from canslim.data import store
    from canslim.market.direction import exchange_volume, exchange_volume_from_store

    ex = store.load_exchanges()
    excl = {"SPY", "QQQ", "DIA"}
    full = exchange_volume(store.load_all_bars(columns=RUN_COLUMNS, dtype="float32"), ex, exclude=excl)
    lean = exchange_volume_from_store(ex, exclude=excl)
    assert set(full) == set(lean) == {"NYSE", "NASDAQ"}
    for k in full:
        pd.testing.assert_series_equal(full[k], lean[k], check_exact=True)
        assert full[k].attrs["stocks"] == lean[k].attrs["stocks"]


def test_market_from_alpaca_store_like_alpaca_run(env, monkeypatch):
    from canslim.data import store
    from canslim.market.direction import direction_indexes

    _, syn = env
    _no_network(monkeypatch)
    _set(monkeypatch, market_source="alpaca")
    seen = _capture(monkeypatch)
    with pytest.raises(Stop):
        _run(syn)
    ref = direction_indexes(store.load_all_bars(columns=RUN_COLUMNS, dtype="float32"), store.load_exchanges())
    got = seen["direction_bars"]
    assert set(got) == set(ref) == {"SPY", "QQQ"}
    for s in ref:
        pd.testing.assert_frame_equal(got[s], ref[s], check_exact=True)
    # Börsenvolumen statt ETF-Volumen, und andere Kurse als im Sharadar-Cache
    assert not np.allclose(got["SPY"]["volume"].dropna(), store.load_bars("SPY")["volume"].loc[
        got["SPY"]["volume"].dropna().index])
    assert not seen["bars"]["SPY"]["close"].equals(got["SPY"]["close"])


def test_run_backtest_uses_given_direction_bars(monkeypatch):
    """run_backtest nimmt fertige Marktindizes an; ohne Parameter wie bisher aus den eigenen Kursen."""
    bars = SyntheticPriceProvider(n_symbols=8, days=300).get_bars()
    other = SyntheticPriceProvider(n_symbols=1, days=300, seed=99).get_bars()
    given = {"SPY": other["SPY"], "QQQ": other["QQQ"]}
    inputs = []
    real = engine.compute_market_timeline
    monkeypatch.setattr(engine, "compute_market_timeline", lambda d: inputs.append(d) or real(d))
    cfg = engine.BacktestConfig(start=bars["SPY"].index[250], end=bars["SPY"].index[-1], allow_missing_must=True)
    engine.run_backtest(bars, cfg, direction_bars=given)
    assert inputs[-1] is given
    engine.run_backtest(bars, cfg)
    assert inputs[-1]["SPY"] is bars["SPY"]


# ---------------------------------------------------------------- Alpaca-Pfad unverändert

def test_switches_ignored_for_alpaca_source(env, monkeypatch):
    from canslim.pipeline import runs

    _, syn = env
    monkeypatch.setattr(runs, "make_fundamentals", lambda frozen=False: None)
    monkeypatch.setattr(runs, "load_sic_map", lambda *a, **kw: {})
    a = _capture(monkeypatch)
    with pytest.raises(Stop):
        _run(syn)
    for k, v in {"sharadar_survivors_only": True, "sharadar_fundamentals": "edgar", "market_source": "alpaca"}.items():
        monkeypatch.setitem(P("implementation", "data"), k, v)
    b = _capture(monkeypatch)
    with pytest.raises(Stop):
        _run(syn)
    assert P("implementation", "data", "source") == "alpaca"
    assert sorted(a["bars"]) == sorted(b["bars"]) and a["cfg"] == b["cfg"]
    assert a["exchanges"] == b["exchanges"] and a["sic_map"] == b["sic_map"]
    assert a.get("direction_bars") is None and b.get("direction_bars") is None

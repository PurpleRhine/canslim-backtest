"""C15: Abgleich der Fundamentaldaten EDGAR vs. Sharadar SF1 (`canslim sharadar compare-fundamentals`).

Offline mit synthetischen Mini-Daten: EDGAR über ein Fake-Fundamentals-Objekt (Tabelle wie facts_to_frame),
SF1 über eine kleine fundamentals.parquet und die echte SharadarFundamentals/sf1_to_frame.

AAA: SF1 = EDGAR bis auf drei Werte (2016Q2 EPS, 2016Q3 Umsatz, 2018Q3 EPS), drei Datumsverzüge und ein
     doppeltes ARQ-Quartal; 2014Q1 nur in EDGAR, 2020Q1 nur in SF1.
BBB: 2:1-Split am 01.07.2018. EDGAR meldet die Vorjahreswerte danach split-bereinigt nach (wie die Vergleichszahlen
     im 10-Q/10-K), SF1 ARQ/ARY bleibt bei den Originalwerten -> mit SF1 scheitert C-02 nach dem Split.
"""

import json
import re

import numpy as np
import pandas as pd
import pytest

from canslim.pipeline.fundamentals_source import EdgarFundamentals, SharadarFundamentals

QE = pd.date_range("2014-03-31", periods=24, freq="QE")     # 2014Q1 .. 2019Q4
SPLIT = pd.Timestamp("2018-07-01")
D = pd.Timedelta
# eindeutige SF1-Werte, die nirgends im Bericht auftauchen dürfen (Lizenz)
SF1_SECRET_EPS_OLD = 3.1415
SF1_SECRET_REV = 271828182.0
SF1_SECRET_EPS_NEW = 9.8765


def _eps(i):
    return round(1.0 * 1.3 ** (i // 4) * (1 + 0.01 * (i % 4)), 4)


def _rev(i):
    return round(100e6 * 1.3 ** (i // 4) * (1 + 0.01 * (i % 4)), 0)


def _lag(end):
    return D(days=60) if end.month == 12 else D(days=35)


def _edgar_frame(split: bool) -> pd.DataFrame:
    rows = []

    def add(metric, start, end, value, filed, days):
        rows.append((metric, 0, start, end, np.nan if days is None else float(days), float(value), filed))

    def factor(filed):                       # Erstmeldung vor dem Split: Werte vor der Bereinigung (doppelt)
        return 2.0 if split and filed < SPLIT else 1.0

    for i, end in enumerate(QE):
        eps, rev = _eps(i), _rev(i)
        filed = end + _lag(end)
        if end.month != 12:                                            # 10-Q
            add("eps_diluted", end - D(days=90), end, eps * factor(filed), filed, 90)
            add("revenue", end - D(days=90), end, rev, filed, 90)
            add("net_income", end - D(days=90), end, eps * 10e6, filed, 90)
            if split and filed < SPLIT:                                # Vergleichszahl im 10-Q nach dem Split
                add("eps_diluted", end - D(days=90), end, eps, pd.Timestamp("2018-08-04"), 90)
        add("equity", pd.NaT, end, 100e6, filed, None)
        if end.month == 12:                                            # 10-K: Jahreswerte, Q4 wird abgeleitet
            ys = [_eps(j) for j in range(i - 3, i + 1)]
            start = end - D(days=364)
            add("eps_diluted", start, end, sum(ys) * factor(filed), filed, 364)
            add("revenue", start, end, sum(_rev(j) for j in range(i - 3, i + 1)), filed, 364)
            add("net_income", start, end, sum(ys) * 10e6, filed, 364)
            if split and filed < SPLIT:                                # erster 10-K nach dem Split
                add("eps_diluted", start, end, sum(ys), pd.Timestamp("2019-02-28"), 364)
    df = pd.DataFrame(rows, columns=["metric", "prio", "start", "end", "days", "value", "filed"])
    df["metric"] = df["metric"].astype("category")
    df["prio"] = df["prio"].astype("int8")
    df["days"] = df["days"].astype("float32")
    return df


def _sf1_rows(ticker: str, split: bool) -> list[tuple]:
    rows = []
    for i, end in enumerate(QE):
        if ticker == "AAA" and i == 0:                                 # 2014Q1 nur in EDGAR
            continue
        eps, rev = _eps(i), _rev(i)
        dk = end + _lag(end)
        if split and dk < SPLIT:                                       # as reported: vor dem Split unbereinigt
            eps *= 2
        if ticker == "AAA":
            if end == pd.Timestamp("2016-06-30"):
                eps = SF1_SECRET_EPS_OLD
            if end == pd.Timestamp("2016-09-30"):
                rev = SF1_SECRET_REV
            if end == pd.Timestamp("2018-09-30"):
                eps = SF1_SECRET_EPS_NEW
            if end == pd.Timestamp("2017-03-31"):
                dk += D(days=3)
            if end == pd.Timestamp("2017-06-30"):
                dk += D(days=40)
            if end == pd.Timestamp("2017-09-30"):
                dk -= D(days=2)
        rows.append((ticker, "ARQ", end, dk, eps, rev, eps * 10e6, np.nan, 100e6))
        if ticker == "AAA" and end == pd.Timestamp("2015-03-31"):     # zweite Zeile (Restatement) gleiches Quartal
            rows.append((ticker, "ARQ", end, dk + D(days=100), eps, rev, eps * 10e6, np.nan, 100e6))
        if end.month == 12:
            ys = [_eps(j) for j in range(i - 3, i + 1)]
            f = 2.0 if split and dk < SPLIT else 1.0
            rows.append((ticker, "ARY", end, dk, sum(ys) * f, sum(_rev(j) for j in range(i - 3, i + 1)),
                         sum(ys) * 10e6, np.nan, 100e6))
    if ticker == "AAA":                                                # 2020Q1 nur in SF1
        end = pd.Timestamp("2020-03-31")
        rows.append((ticker, "ARQ", end, end + D(days=35), 4.0, 300e6, 40e6, np.nan, 100e6))
    return rows


class FakeEdgar(EdgarFundamentals):
    """EdgarFundamentals ohne SEC-Zugriff: frame() liefert die synthetische Tabelle. Merkt sich, wie viele
    Tabellen beim Laden gleichzeitig im Speicher lagen (Test: Aktie für Aktie)."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self.client = None
        self._ciks = {s: i + 1 for i, s in enumerate(frames)}
        self._raw = frames
        self._frames, self._filed, self._cache = {}, {}, {}
        self.max_loaded = 0

    def frame(self, symbol):
        if symbol not in self._frames:
            self.max_loaded = max(self.max_loaded, len(self._frames) + 1)
            self._frames[symbol] = self._raw.get(symbol)
        return self._frames[symbol]


class CountingSF1(SharadarFundamentals):
    max_loaded = 0

    def frame(self, symbol):
        if symbol not in self._frames:
            self.max_loaded = max(self.max_loaded, len(self._frames) + 1)
        return super().frame(symbol)


def _bars(start="2017-01-02", end="2020-06-30", drift=0.0008) -> pd.DataFrame:
    idx = pd.bdate_range(start, end)
    close = 50 * np.exp(drift * np.arange(len(idx)))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": 1e6, "close_raw": close, "volume_raw": 1e6}, index=idx)


@pytest.fixture
def sources(tmp_path):
    rows = _sf1_rows("AAA", False) + _sf1_rows("BBB", True)
    df = pd.DataFrame(rows, columns=["ticker", "dimension", "reportperiod", "datekey", "epsdil", "revenue",
                                     "netinc", "ebt", "equity"])
    p = tmp_path / "fundamentals.parquet"
    df.to_parquet(p, index=False)
    edgar = FakeEdgar({"AAA": _edgar_frame(False), "BBB": _edgar_frame(True)})
    # ohne Split-Bereinigung (C16): die Tests hier prüfen den Abgleich an der bekannten Split-Abweichung;
    # mit Bereinigung: test_sharadar_splits.py::test_fundcheck_split_case_equal_after_adjustment
    return edgar, CountingSF1(p, split_adjust=False), df


def _screen_dates():
    d = pd.bdate_range("2018-09-01", "2019-06-30")
    return [x for x in d if x.day_of_week in (1, 3)]


def _run(sources, trades=None):
    from canslim.pipeline.fundcheck import run_compare

    edgar, sf1, _ = sources
    bars = {"AAA": _bars(), "BBB": _bars(drift=0.0015)}
    calls = []

    def bars_fn(sym):
        calls.append(sym)
        return bars.get(sym)

    text, summary = run_compare(edgar, sf1, ["AAA", "BBB"], _screen_dates(), bars_fn,
                                start=pd.Timestamp("2018-09-01"), end=pd.Timestamp("2019-06-30"),
                                quarters_from=pd.Timestamp("2014-01-01"), quarters_to=pd.Timestamp("2020-06-30"),
                                trades=trades, trading_days=pd.bdate_range("2017-01-02", "2020-06-30"))
    return text, summary, calls


# ------------------------------------------------------------------ Quartalsebene

def test_quarter_level_counts_match_deviation_and_only(sources):
    from canslim.pipeline.fundcheck import compare_quarters

    edgar, sf1, raw = sources
    q = compare_quarters(edgar.frame("AAA"), raw[raw["ticker"] == "AAA"], sf1.frame("AAA"),
                         pd.Timestamp("2014-01-01"), pd.Timestamp("2020-06-30"))
    eps = q[q["metric"] == "eps_diluted"]
    assert (eps["status"] == "edgar_only").sum() == 1
    assert (eps["status"] == "sf1_only").sum() == 1
    assert (eps["status"] == "deviation").sum() == 2                  # 2016Q2, 2018Q3
    assert (eps["status"] == "match").sum() == 21
    rev = q[q["metric"] == "revenue"]
    assert (rev["status"] == "deviation").sum() == 1 and (rev["status"] == "match").sum() == 22
    # abgeleitete Q4 getrennt: 6 Jahre, 2014Q4 hat in SF1 ein Gegenstück
    assert (eps["kind"] == "q4_derived").sum() == 6
    assert (eps.loc[eps["kind"] == "q4_derived", "status"] == "match").all()
    # Datum: SF1 datekey - EDGAR erstes Einreichungsdatum
    both = eps[eps["status"].isin(["match", "deviation"])]
    assert (both["date_diff"] == 0).sum() == 20
    assert set(both.loc[both["date_diff"] != 0, "date_diff"]) == {3, 40, -2}
    # doppelte ARQ-Zeile (Restatement) erkannt
    assert int(eps["sf1_rows"].max()) == 2 and (eps["sf1_rows"] == 2).sum() == 1


def test_quarter_level_split_cause(sources):
    """BBB: SF1 = EDGAR-Erstmeldung, EDGAR hat die Vorjahreswerte später split-bereinigt (Faktor 2)."""
    from canslim.pipeline.fundcheck import compare_quarters

    edgar, sf1, raw = sources
    q = compare_quarters(edgar.frame("BBB"), raw[raw["ticker"] == "BBB"], sf1.frame("BBB"),
                         pd.Timestamp("2014-01-01"), pd.Timestamp("2020-06-30"))
    eps = q[(q["metric"] == "eps_diluted") & (q["kind"] == "quarter")]
    pre = eps[eps["end"] < SPLIT]
    assert (pre["status"] == "match").all()                            # gegen die Erstmeldung gleich
    changed = pre[pre["edgar_changed"]]
    assert len(changed) >= 10 and (changed["edgar_change_cause"] == "split").all()


def test_quarter_summary_buckets(sources):
    text, summary, _ = _run(sources)
    qs = summary["quarters"]["eps_diluted"]["quarter"]
    assert qs["edgar_only"] >= 1 and qs["sf1_only"] >= 1 and qs["deviation"] == 2
    dd = qs["date_diff"]
    assert dd["1-5"] == 1 and dd[">30"] == 1 and dd["negativ"] == 1
    assert summary["quarters"]["sf1_multi_row_quarters"] == 1
    assert "Quartalsebene" in text


# ------------------------------------------------------------------ Screen-Ebene

def test_screen_crosstab_and_reasons(sources):
    text, summary, _ = _run(sources)
    sc = summary["screen"]
    ct = sc["crosstab_CA"]
    assert ct["pass"]["pass"] > 0                                      # AAA (beide)
    assert ct["pass"]["fail"] > 0                                      # BBB nach dem Split (nur EDGAR)
    assert ct["fail"]["pass"] == 0
    assert sc["checks"]["C-02"]["different"] > 0
    reasons = sc["reasons"]["C-02"]
    assert reasons.get("Vorjahresquartal anders: Split-Faktor", 0) > 0
    ret = sc["forward_returns"]
    assert ret["beide"]["20"]["n"] > 0 and ret["nur EDGAR"]["20"]["n"] > 0
    assert ret["nur SF1"]["20"]["n"] == 0
    assert "Kreuztabelle" in text and "Folge-Renditen" in text


def test_universe_filter_excludes_cheap_stock(sources):
    from canslim.pipeline.fundcheck import run_compare

    edgar, sf1, _ = sources
    cheap = _bars()
    cheap[["open", "high", "low", "close", "close_raw"]] = 5.0
    _, summary = run_compare(edgar, sf1, ["AAA", "BBB"], _screen_dates(),
                             lambda s: cheap if s == "BBB" else _bars(),
                             start=pd.Timestamp("2018-09-01"), end=pd.Timestamp("2019-06-30"))
    assert summary["screen"]["symbols_screened"] == 1
    assert summary["screen"]["crosstab_CA"]["pass"]["fail"] == 0


# ------------------------------------------------------------------ Gewinner-Probe, Lizenz

def _trades():
    return pd.DataFrame({"symbol": ["BBB", "AAA", "ZZZ", "AAA"],
                         "entry_date": pd.to_datetime(["2018-12-04", "2018-12-04", "2019-01-08", "2017-09-19"]),
                         "exit_date": pd.to_datetime(["2019-03-01", "2019-03-01", "2019-02-01", "2017-12-01"]),
                         "avg_entry": [50.0, 50.0, 20.0, 50.0], "exit_price": [80.0, 60.0, 19.0, 55.0],
                         "shares": [100, 100, 10, 100], "return_pct": [60.0, 20.0, -5.0, 10.0]})


def test_winner_probe_shows_no_sf1_numbers(sources):
    text, summary, _ = _run(sources, trades=_trades())
    sec = text.split("## 3.")[1].split("## 4.")[0]
    assert "BBB" in sec and "2018-12-04" in sec and "2018-11-27" in sec          # Kaufdatum und 5 Tage davor
    w = summary["winners"]
    assert w["trades"] == 4 and w["rows"] == 8
    assert w["sf1_fails"].get("C-02", 0) >= 1
    # SF1-Spalten: nur Merkmale (gleich / abweichend (Richtung, Klasse oder Ursache) / fehlt / datekey gleich / +n Tage),
    # keine genauen Prozentwerte (sonst ließe sich der SF1-Wert aus EDGAR-Wert + Prozent zurückrechnen)
    header = [c.strip() for c in sec.split("\n| Ticker")[1].split("\n")[0].split("|")]
    header = ["Ticker"] + header[1:]
    table = [ln for ln in sec.splitlines() if ln.startswith("| ") and not ln.startswith("| Ticker")]
    sf1_cols = [i for i, h in enumerate(header) if h.startswith("SF1 ") and h != "SF1 C/A" and
                h != "SF1 scheitert an"]
    assert sf1_cols
    ok = re.compile(r"^(–|gleich|fehlt|abweichend \((höher|niedriger), (< 5 %|5–25 %|25–100 %|> 100 %|"
                    r"Split-Faktor|Vorzeichen|Einheitenfaktor)\)|datekey (gleich|früher|\+1–5 Tage|"
                    r"\+6–30 Tage|> \+30 Tage))$")
    for ln in table:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        for i in sf1_cols:
            assert ok.match(cells[i]), (header[i], cells[i])
    assert "abweichend (höher, > 100 %)" in sec                       # AAA 2018Q3 EPS weicht ab (+241 %)
    assert "abweichend (höher, Split-Faktor)" in sec                  # BBB Vorjahresquartal unbereinigt
    assert "datekey > +30 Tage" in sec                                # AAA 2017Q2: SF1 40 Tage später
    assert not re.search(r"Faktor \d", sec) and not re.search(r"datekey [+−]\d+ Tage", sec)
    assert "relativ" not in sec and not re.search(r"[+−]\d+ %", sec)


def test_report_contains_no_sf1_values(sources):
    text, summary, _ = _run(sources, trades=_trades())
    blob = text + json.dumps(summary)
    for needle in ("3.1415", "3,1415", "3.14", "271828", "271.8", "271,8", "2.718", "9.8765", "9.88", "9,88",
                   "9.87"):
        assert needle not in blob, needle


def test_stock_by_stock_memory(sources):
    edgar, sf1, _ = sources
    _, _, calls = _run(sources, trades=_trades())
    assert edgar.max_loaded == 1 and sf1.max_loaded == 1
    assert not edgar._frames and not sf1._frames and not edgar._cache and not sf1._cache
    assert calls.count("AAA") <= 2 and calls.count("BBB") <= 2        # Screen + Gewinner-Probe


# ------------------------------------------------------------------ Befehl und Ablage

def test_compare_fundamentals_writes_report(tmp_path, monkeypatch, sources):
    from canslim.pipeline import fundcheck

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    edgar, _, raw = sources
    cache = tmp_path / "sharadar_cache"
    (cache / "bars").mkdir(parents=True)
    raw.to_parquet(cache / "fundamentals.parquet", index=False)
    pd.DataFrame({"ticker": ["BBB"], "date": [SPLIT], "value": [2.0]}).to_parquet(cache / "splits.parquet")
    for s, b in {"AAA": _bars(), "BBB": _bars(drift=0.0015), "SPY": _bars(), "CCC": _bars()}.items():
        b.to_parquet(cache / "bars" / f"{s}.parquet")
    monkeypatch.setattr(fundcheck, "_make_edgar", lambda: edgar)
    trades = tmp_path / "t.parquet"
    _trades().to_parquet(trades)
    out = fundcheck.compare_fundamentals(start="2018-09-01", end="2019-06-30", screen_days="tue,thu",
                                         trades_path=str(trades))
    rep = tmp_path / "runs" / "sharadar_fundcheck.report.md"
    js = tmp_path / "runs" / "sharadar_fundcheck.summary.json"
    assert rep.exists() and js.exists() and out == rep
    s = json.loads(js.read_text())
    assert s["meta"]["symbols"] == 2                                   # CCC ohne SF1, SPY ohne Fundamentaldaten
    assert s["meta"]["screen_days"] == "tue,thu"
    assert "Bewertung" in rep.read_text()


def test_max_symbols_sample():
    from canslim.pipeline.fundcheck import sample_symbols

    syms = [f"S{i:03d}" for i in range(100)]
    s = sample_symbols(syms, 10)
    assert len(s) == 10 and s[0] == "S000" and len(set(s)) == 10
    assert sample_symbols(syms, None) == syms


def test_cli_passes_arguments(monkeypatch, tmp_path):
    from canslim import cli
    from canslim.pipeline import fundcheck

    seen = {}
    monkeypatch.setattr(fundcheck, "compare_fundamentals", lambda **kw: seen.update(kw) or tmp_path / "x.md")
    cli.main(["sharadar", "compare-fundamentals", "--start", "2018-01-02", "--end", "2019-01-01",
              "--screen-days", "mon,wed", "--symbols", "AAA,BBB", "--max-symbols", "5", "--trades", "t.parquet"])
    assert seen == {"start": "2018-01-02", "end": "2019-01-01", "screen_days": "mon,wed",
                    "symbols": ["AAA", "BBB"], "max_symbols": 5, "trades_path": "t.parquet",
                    "universe_filter": True}


# ------------------------------------------------------------------ Nachbesserung (Review)

def _sf1_frame_of(raw):
    from canslim.pipeline.fundamentals_source import sf1_to_frame
    return sf1_to_frame(raw)


def test_sf1_first_report_compared_and_corrections_counted(sources):
    """Punkt 1: SF1-Erstmeldung gegen EDGAR-Erstmeldung; eine spätere SF1-Korrektur wird getrennt gezählt."""
    from canslim.pipeline.fundcheck import compare_quarters

    edgar, _, raw = sources
    a = raw[raw["ticker"] == "AAA"]
    end = pd.Timestamp("2016-03-31")
    fix = a[(a["dimension"] == "ARQ") & (a["reportperiod"] == end)].copy()
    fix["datekey"] = fix["datekey"] + D(days=200)
    fix["epsdil"] = fix["epsdil"] * 1.37                                # SF1 korrigiert später
    a = pd.concat([a, fix], ignore_index=True)
    q = compare_quarters(edgar.frame("AAA"), a, _sf1_frame_of(a), pd.Timestamp("2014-01-01"),
                         pd.Timestamp("2020-06-30"))
    r = q[(q["metric"] == "eps_diluted") & (q["end"] == end)].iloc[0]
    assert r["status"] == "match"
    assert bool(r["sf1_changed"]) and r["sf1_change_cause"] == "restatement"
    assert int(q.loc[q["metric"] == "eps_diluted", "sf1_changed"].sum()) == 1


def test_sf1_corrections_in_summary_and_report(sources):
    from canslim.pipeline.fundcheck import run_compare

    edgar, sf1, raw = sources
    a = raw[raw["ticker"] == "AAA"]
    fix = a[(a["dimension"] == "ARQ") & (a["reportperiod"] == pd.Timestamp("2016-03-31"))].copy()
    fix["datekey"] = fix["datekey"] + D(days=200)
    fix["epsdil"] = fix["epsdil"] * 1.37
    sf1._rows["AAA"] = pd.concat([a, fix], ignore_index=True)
    text, s = run_compare(edgar, sf1, ["AAA"], [], lambda x: None, start=pd.Timestamp("2018-09-01"),
                          end=pd.Timestamp("2019-06-30"), quarters_from=pd.Timestamp("2014-01-01"))
    assert s["quarters"]["eps_diluted"]["sf1_changed_later"] == {"restatement": 1}
    assert "SF1 korrigiert später" in text


class _Client:
    def __init__(self, path):
        self.cache_dir = path


def test_failures_missing_and_fetched_are_counted(sources, tmp_path):
    """Punkt 2: Ausnahme je Aktie -> Lauf läuft weiter und zählt; Aktien ohne EDGAR; neu von der SEC geladen."""
    from canslim.pipeline.fundcheck import run_compare

    _, sf1, _ = sources
    edgar = FakeEdgar({"AAA": _edgar_frame(False), "BBB": _edgar_frame(True), "CCC": None,
                       "ERR": _edgar_frame(False)})
    edgar.client = _Client(tmp_path)
    (tmp_path / "facts_1.json.gz").write_bytes(b"x")                  # AAA im Cache
    (tmp_path / "facts_2.json.gz").write_bytes(b"x")                  # BBB im Cache
    (tmp_path / "facts_3.none").touch()                               # CCC: SEC ohne Daten, vermerkt
    sf1._rows["ERR"] = sf1._rows["AAA"].assign(ticker="ERR")

    def bars_fn(sym):
        if sym == "ERR":
            raise RuntimeError("kaputt")
        return _bars()

    text, s = run_compare(edgar, sf1, ["AAA", "BBB", "CCC", "ERR"], _screen_dates(), bars_fn,
                          start=pd.Timestamp("2018-09-01"), end=pd.Timestamp("2019-06-30"))
    m = s["meta"]
    assert m["symbols_failed"] == 1 and m["edgar_missing"] == 1 and m["edgar_fetched"] == 1
    assert s["screen"]["symbols_screened"] == 3                        # AAA, BBB, CCC; ERR fehlgeschlagen
    assert "fehlgeschlagen" in text and "neu von der SEC" in text


def test_forward_returns_delisted_last_price(sources):
    """Punkt 3: delistete Aktie mit letztem Kurs bewerten, sonst Fenster über das Datenende weglassen und zählen."""
    from canslim.pipeline.fundcheck import run_compare

    edgar, sf1, _ = sources
    short = _bars(end="2019-02-28", drift=0.0015)
    kw = dict(start=pd.Timestamp("2018-09-01"), end=pd.Timestamp("2019-06-30"))
    _, s1 = run_compare(edgar, sf1, ["BBB"], _screen_dates(), lambda x: short, delisted={"BBB"}, **kw)
    r1 = s1["screen"]["forward_returns"]["nur EDGAR"]
    assert r1["120"]["n"] == r1["20"]["n"] > 0
    assert s1["screen"]["forward_delisted_last_price"]["120"] > 0
    assert s1["screen"]["forward_beyond_data_end"]["120"] == 0
    _, s2 = run_compare(edgar, sf1, ["BBB"], _screen_dates(), lambda x: short, delisted=set(), **kw)
    r2 = s2["screen"]["forward_returns"]["nur EDGAR"]
    assert r2["120"]["n"] < r2["20"]["n"]
    assert s2["screen"]["forward_beyond_data_end"]["120"] > 0
    assert s2["screen"]["forward_delisted_last_price"]["120"] == 0


def test_period_shift_only_between_11_and_46_days(sources):
    """Punkt 5: „Periodenende verschoben“ nur bei 11–46 Tagen Abstand, sonst „ohne dieses Quartal“."""
    from canslim.pipeline.fundcheck import compare_quarters

    edgar, _, _ = sources
    rows = [("AAA", "ARQ", pd.Timestamp("2016-03-31"), pd.Timestamp("2016-05-05"), 1.69, 169e6, 1, np.nan, 1),
            ("AAA", "ARQ", pd.Timestamp("2016-04-05"), pd.Timestamp("2016-05-06"), 1.69, 169e6, 1, np.nan, 1),
            ("AAA", "ARQ", pd.Timestamp("2016-07-30"), pd.Timestamp("2016-08-30"), 1.7, 171e6, 1, np.nan, 1)]
    raw = pd.DataFrame(rows, columns=["ticker", "dimension", "reportperiod", "datekey", "epsdil", "revenue",
                                      "netinc", "ebt", "equity"])
    q = compare_quarters(edgar.frame("AAA"), raw, _sf1_frame_of(raw), pd.Timestamp("2015-10-01"),
                         pd.Timestamp("2016-12-31"))
    eps = q[q["metric"] == "eps_diluted"].set_index("end")
    assert eps.at[pd.Timestamp("2016-03-31"), "status"] == "match"
    dup = eps.loc[pd.Timestamp("2016-04-05")]                          # 5 Tage neben einem gepaarten Quartal
    assert dup["status"] == "sf1_only" and dup["cause"] == "EDGAR ohne dieses Quartal"
    assert eps.at[pd.Timestamp("2016-07-30"), "cause"] == "Periodenende verschoben"     # 30 Tage
    assert eps.at[pd.Timestamp("2016-06-30"), "cause"] == "Periodenende verschoben"
    assert eps.at[pd.Timestamp("2015-12-31"), "cause"] == "SF1 ohne dieses Quartal"     # > 46 Tage


def test_ratio_cause_categories():
    from canslim.pipeline.fundcheck import ratio_cause

    assert ratio_cause(1000 * 5.0e6, 5.0e6, "revenue") == "scale"
    assert ratio_cause(5.0e6, 1e6 * 5.0e6, "revenue") == "scale"
    assert ratio_cause(-2.5, 2.5, "eps_diluted") == "sign"
    assert ratio_cause(2.0, 1.0, "eps_diluted") == "split"
    assert ratio_cause(1.0, 3.0, "eps_diluted") == "split"
    assert ratio_cause(2.0e6, 1.0e6, "revenue") is None               # Umsatz kennt keine Splits
    assert ratio_cause(1.3, 1.0, "eps_diluted") is None


def test_deviation_cause_categories():
    from canslim.pipeline.fundcheck import _deviation_cause

    end = pd.Timestamp("2018-12-31")
    none = pd.Series(dtype=float)
    years = pd.Series([4.0], index=[end])
    # SF1-Q4 = Jahres-EPS bei abgeleitetem EDGAR-Q4: Q4 = Jahreswert, nicht Split-Faktor 4
    assert _deviation_cause("eps_diluted", "q4_derived", end, 4.0, 1.0, 1.0, years, False) == "Q4 = Jahreswert"
    assert _deviation_cause("eps_diluted", "quarter", end, 2.0, 1.0, 1.0, none, False) == "Split-Faktor"
    assert _deviation_cause("eps_diluted", "quarter", end, -1.0, 1.0, 1.0, none, False) == "Vorzeichen"
    assert _deviation_cause("revenue", "quarter", end, 5e9, 5e6, 5e6, none, False) == "Faktor 1000/1e6"
    assert _deviation_cause("revenue", "quarter", end, 1.3e6, 1e6, 1.3e6, none, False) == "SF1 = späterer EDGAR-Wert"
    assert _deviation_cause("revenue", "quarter", end, 1.3e6, 1e6, 1e6, none, True).startswith("Finanzwerte")
    assert _deviation_cause("eps_diluted", "q4_derived", end, 1.3, 1.0, 1.0, years, False) == "Q4-Ableitung"
    assert _deviation_cause("eps_diluted", "quarter", end, 1.3, 1.0, 1.0, none, False) == "sonstige"

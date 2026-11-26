"""C16: point-in-time Split-Bereinigung der SF1-EPS (Sharadar ARQ/ARY sind „as reported“, nicht split-bereinigt).

Offline mit synthetischen Mini-Tabellen. Wahre EPS (heutige Aktienbasis) wachsen ~30 % p. a.; SF1 meldet vor einem
Split die Werte in der alten Aktienbasis (× Verhältnis aller späteren Splits). ACTIONS.value = neue Aktien je alte
Aktie (3:1-Split = 3.0, 1:10-Reverse-Split = 0.1; wie AAPL 2020-08-31 = 4.0 in test_sharadar.py).
"""

import numpy as np
import pandas as pd
import pytest

from canslim.config import P
from canslim.pipeline.fundamentals_source import EdgarFundamentals, SharadarFundamentals, sf1_to_frame

QE = pd.date_range("2019-03-31", periods=20, freq="QE")          # 2019Q1 .. 2023Q4
SPLIT = pd.Timestamp("2022-09-14")
COLS = ["ticker", "dimension", "reportperiod", "datekey", "epsdil", "revenue", "netinc", "ebt", "equity"]


def _true_eps(i):
    return 1.0 + 0.15 * i + 0.004 * i ** 2                     # wachsend, Wachstumsraten ohne Gleichstände


def _dk(end):
    return end + pd.Timedelta(days=60 if end.month == 12 else 40)


def _rows(ticker="SPL", splits=((SPLIT, 3.0),), reported=True) -> pd.DataFrame:
    """reported=True: wie SF1 (vor einem Split in alter Aktienbasis); False: alles in heutiger Basis."""
    def f(dk):
        return float(np.prod([v for d, v in splits if dk < d])) if reported else 1.0

    rows = []
    for i, end in enumerate(QE):
        dk = _dk(end)
        rows.append((ticker, "ARQ", end, dk, _true_eps(i) * f(dk), 100e6 * 1.3 ** (i // 4), 20e6, 25e6, 400e6))
        if end.month == 12:
            ys = sum(_true_eps(j) for j in range(i - 3, i + 1))
            rows.append((ticker, "ARY", end, dk, ys * f(dk), 400e6 * 1.3 ** (i // 4), 80e6, 100e6, 400e6))
    return pd.DataFrame(rows, columns=COLS)


def _splits(entries) -> pd.DataFrame:
    return pd.DataFrame({"ticker": [t for t, _, _ in entries], "date": pd.to_datetime([d for _, d, _ in entries]),
                         "value": [float(v) for _, _, v in entries]})


def _write(tmp_path, rows: pd.DataFrame, splits: pd.DataFrame | None, name="c"):
    d = tmp_path / name
    d.mkdir()
    rows.to_parquet(d / "fundamentals.parquet", index=False)
    if splits is not None:
        splits.to_parquet(d / "splits.parquet", index=False)
    return d / "fundamentals.parquet"


@pytest.fixture
def switch(monkeypatch):
    """Schalter implementation.data.sharadar_split_adjust setzen (nur für diesen Test)."""
    data = P("implementation", "data")

    def set_(v):
        monkeypatch.setitem(data, "sharadar_split_adjust", v)
    return set_


def _same(a, b):
    """Gleiche Prüfergebnisse; Kennzahlen gleich bis auf Rundungsrauschen (x · 3 / 3 ist nicht immer bitgleich x)."""
    assert a is not None and b is not None
    assert a.checks == b.checks
    assert a.metrics.keys() == b.metrics.keys()
    for k, v in a.metrics.items():
        w = b.metrics[k]
        if isinstance(v, (float, np.floating)) and isinstance(w, (float, np.floating)):
            assert v == pytest.approx(w, rel=1e-9, nan_ok=True), k
        else:
            assert v == w, k


def test_default_switch_is_true():
    assert P("implementation", "data", "sharadar_split_adjust") is True


# ---------------------------------------------------------------- Bereinigung

def test_split_between_prior_and_current_quarter_c02_like_adjusted(tmp_path):
    """3:1-Split zwischen Vorjahresquartal (alt gemeldet) und aktuellem Quartal -> C-02 wie mit bereinigten Werten."""
    fund = SharadarFundamentals(_write(tmp_path, _rows(), _splits([("SPL", SPLIT, 3)])))
    ref = SharadarFundamentals(_write(tmp_path, _rows(reported=False), _splits([]), "ref"))
    as_of = pd.Timestamp("2022-12-01")                  # letztes Quartal 2022Q3 (nach dem Split gemeldet)
    r, e = fund("SPL", as_of), ref("SPL", as_of)
    _same(r, e)
    assert e.checks["C-02"] is True and r.metrics["eps_q_growth_last"] > 20
    # ohne Bereinigung: Einbruch (rund -60 %), C-02 nicht erfüllt
    old = SharadarFundamentals(_write(tmp_path, _rows(), None, "old"), split_adjust=False)("SPL", as_of)
    assert old.checks["C-02"] is False and old.metrics["eps_q_growth_last"] < -50


def test_annual_series_without_collapse(tmp_path):
    fund = SharadarFundamentals(_write(tmp_path, _rows(), _splits([("SPL", SPLIT, 3)])))
    ref = SharadarFundamentals(_write(tmp_path, _rows(reported=False), _splits([]), "ref"))
    as_of = pd.Timestamp("2023-04-01")                  # GJ 2022 nach dem Split gemeldet, GJ 2019–2021 davor
    r = fund("SPL", as_of)
    _same(r, ref("SPL", as_of))
    assert all(g is not None and g > 20 for g in r.metrics["eps_annual_growth"])
    assert r.checks["A-01"] is True
    old = SharadarFundamentals(_write(tmp_path, _rows(), None, "old"), split_adjust=False)("SPL", as_of)
    assert min(g for g in old.metrics["eps_annual_growth"] if g is not None) < -50


def test_adjusted_values_exact_and_only_eps(tmp_path):
    fund = SharadarFundamentals(_write(tmp_path, _rows(), _splits([("SPL", SPLIT, 3)])))
    raw = fund.frame("SPL")
    adj = fund.frame_at("SPL", pd.Timestamp("2023-04-01"))
    eps_raw, eps_adj = raw[raw["metric"] == "eps_diluted"], adj[adj["metric"] == "eps_diluted"]
    pre = (eps_raw["filed"] < SPLIT).to_numpy()
    np.testing.assert_allclose(eps_adj["value"].to_numpy()[pre], eps_raw["value"].to_numpy()[pre] / 3)
    np.testing.assert_array_equal(eps_adj["value"].to_numpy()[~pre], eps_raw["value"].to_numpy()[~pre])
    other = raw["metric"] != "eps_diluted"                 # Umsatz, Gewinn, Eigenkapital: nicht je Aktie
    pd.testing.assert_frame_equal(adj[other], raw[other])
    assert fund.frame("SPL") is raw                        # Rohtabelle bleibt unverändert


def test_split_after_as_of_not_applied(tmp_path):
    fund = SharadarFundamentals(_write(tmp_path, _rows(), _splits([("SPL", SPLIT, 3)])))
    old = SharadarFundamentals(_write(tmp_path, _rows(), None, "old"), split_adjust=False)
    for as_of in (pd.Timestamp("2022-08-01"), SPLIT - pd.Timedelta(days=1)):
        _same(fund("SPL", as_of), old("SPL", as_of))
        f = fund.frame_at("SPL", as_of)
        pd.testing.assert_frame_equal(f, fund.frame("SPL"))
    # am Split-Tag selbst gilt der Split
    on = fund.frame_at("SPL", SPLIT)
    raw = fund.frame("SPL")
    m = (raw["metric"] == "eps_diluted").to_numpy()
    assert on.loc[m, "value"].sum() < raw.loc[m, "value"].sum()


def test_reverse_split(tmp_path):
    """1:10-Reverse-Split (value 0.1): Alt-EPS × 10."""
    sp = [(SPLIT, 0.1)]
    fund = SharadarFundamentals(_write(tmp_path, _rows(splits=sp), _splits([("SPL", SPLIT, 0.1)])))
    ref = SharadarFundamentals(_write(tmp_path, _rows(reported=False), _splits([]), "ref"))
    for as_of in (pd.Timestamp("2022-12-01"), pd.Timestamp("2023-04-01")):
        _same(fund("SPL", as_of), ref("SPL", as_of))
    raw, adj = fund.frame("SPL"), fund.frame_at("SPL", pd.Timestamp("2023-04-01"))
    i = raw.index[(raw["metric"] == "eps_diluted") & (raw["filed"] < SPLIT)][0]
    assert adj.loc[i, "value"] == pytest.approx(raw.loc[i, "value"] * 10)


def test_value_reported_after_split_not_adjusted_twice_and_cumulative(tmp_path):
    """Zwei Splits (2:1, später 3:1) kumulieren; eine nach dem Split eingereichte ARQ-Zeile eines alten Quartals
    (schon bereinigt) wird nicht noch einmal geteilt."""
    s1, s2 = pd.Timestamp("2021-06-15"), SPLIT
    sp = [(s1, 2.0), (s2, 3.0)]
    rows = _rows(splits=sp)
    # Sharadar meldet 2021Q1 nach dem 2. Split noch einmal – schon in heutiger Basis
    q = QE.get_loc(pd.Timestamp("2021-03-31"))
    extra = rows[(rows["dimension"] == "ARQ") & (rows["reportperiod"] == QE[q])].copy()
    extra["datekey"], extra["epsdil"] = pd.Timestamp("2022-11-01"), _true_eps(q)
    rows = pd.concat([rows, extra], ignore_index=True)
    sdf = _splits([("SPL", s1, 2), ("SPL", s2, 3)])
    fund = SharadarFundamentals(_write(tmp_path, rows, sdf))
    ref = SharadarFundamentals(_write(tmp_path, _rows(reported=False), _splits([]), "ref"))
    for as_of in (pd.Timestamp("2021-09-01"), pd.Timestamp("2022-12-01"), pd.Timestamp("2023-04-01")):
        _same(fund("SPL", as_of), ref("SPL", as_of))
    adj = fund.frame_at("SPL", pd.Timestamp("2023-04-01"))
    eps = adj[(adj["metric"] == "eps_diluted") & (adj["end"] == QE[q])]
    np.testing.assert_allclose(eps["value"], _true_eps(q))     # alte Zeile ÷ 6, neue Zeile unverändert


def test_other_tickers_and_empty_splits_unchanged(tmp_path, switch):
    rows = pd.concat([_rows("SPL"), _rows("OTH", splits=())], ignore_index=True)
    fund = SharadarFundamentals(_write(tmp_path, rows, _splits([("SPL", SPLIT, 3)])))
    old = SharadarFundamentals(_write(tmp_path, rows, None, "old"), split_adjust=False)
    _same(fund("OTH", pd.Timestamp("2023-04-01")), old("OTH", pd.Timestamp("2023-04-01")))


# ---------------------------------------------------------------- Cache

def test_cache_invalidated_by_split_event(tmp_path):
    """Zwischen zwei Stichtagen ohne neue Einreichung, aber mit einem Split: neu auswerten."""
    fund = SharadarFundamentals(_write(tmp_path, _rows(), _splits([("SPL", SPLIT, 3)])))
    calls = []
    orig = fund._evaluate

    def spy(symbol, f, as_of):
        calls.append(as_of)
        return orig(symbol, f, as_of)

    fund._evaluate = spy
    before, on = SPLIT - pd.Timedelta(days=1), SPLIT
    assert not ((fund.frame("SPL")["filed"] > before) & (fund.frame("SPL")["filed"] <= on)).any()
    fund("SPL", before)
    fund("SPL", before + pd.Timedelta(hours=1))
    assert len(calls) == 1                                     # gleicher Stand -> Cache
    fund("SPL", on)
    assert len(calls) == 2                                     # Split ist ein Ereignis
    fresh = SharadarFundamentals(_write(tmp_path, _rows(), _splits([("SPL", SPLIT, 3)]), "fresh"))
    _same(fund("SPL", on), fresh("SPL", on))


# ---------------------------------------------------------------- Schalter und andere Quellen

class _OldSharadar(EdgarFundamentals):
    """Bisheriges Verhalten (vor C16): SF1-Tabelle ohne Bereinigung durch die EDGAR-Auswertung."""

    def __init__(self, rows):
        self.client, self._ciks = None, {}
        self._rows = {str(t): g for t, g in rows.groupby("ticker", sort=False)}
        self._frames, self._filed, self._cache = {}, {}, {}

    def frame(self, symbol):
        if symbol not in self._frames:
            self._frames[symbol] = sf1_to_frame(self._rows.get(symbol))
        return self._frames[symbol]


def test_switch_false_is_old_behaviour_bit_exact(tmp_path, switch):
    switch(False)
    rows = _rows()
    p = _write(tmp_path, rows, None)                        # ohne splits.parquet lauffähig
    fund, old = SharadarFundamentals(p), _OldSharadar(rows)
    for as_of in pd.date_range("2019-06-01", "2024-06-01", freq="17D"):
        a, b = fund("SPL", as_of), old("SPL", as_of)
        if b is None:
            assert a is None
            continue
        assert a.checks == b.checks and a.metrics == b.metrics and a.notes == b.notes


def test_switch_true_requires_splits_file(tmp_path, switch):
    switch(True)
    p = _write(tmp_path, _rows(), None)
    with pytest.raises(SystemExit) as ei:
        SharadarFundamentals(p)
    assert "splits.parquet" in str(ei.value) and "canslim sharadar build-cache" in str(ei.value)


def test_edgar_path_unchanged(tmp_path, switch):
    """EdgarFundamentals (EDGAR/Alpaca-Pfad) wird nicht bereinigt – gleiche Ergebnisse mit beiden Schalterwerten."""
    rows = _rows()

    class FakeEdgar(_OldSharadar):
        pass

    out = {}
    for v in (True, False):
        switch(v)
        e = FakeEdgar(rows)
        assert not hasattr(e, "frame_at")
        out[v] = [e("SPL", d) for d in pd.date_range("2021-01-01", "2024-01-01", freq="61D")]
    for a, b in zip(out[True], out[False]):
        assert (a is None and b is None) or (a.checks == b.checks and a.metrics == b.metrics)


# ---------------------------------------------------------------- build-cache

def test_build_cache_writes_splits(tmp_path):
    from canslim.data import sharadar_cache as sc
    from tests.test_sharadar_cache import _write_tables

    src, dest = tmp_path / "sharadar", tmp_path / "cache"
    _write_tables(src)
    actions = pd.DataFrame({
        "date": pd.to_datetime(["2000-01-10", "2000-01-12", "2000-01-20", "2000-01-14", "2000-01-18"]),
        "action": ["split", "dividend", "split", "split", "split"],
        "ticker": ["AAA", "AAA", "MKT", "ETFX", "AAA"],                 # ETFX nicht im Universum
        "value": [2.0, 0.5, 0.25, 3.0, np.nan]})                      # NaN-Verhältnis: unbrauchbar
    actions.to_parquet(src / "ACTIONS.parquet", index=False)
    info = sc.build_cache(src=src, dest=dest, buckets=2)
    s = pd.read_parquet(dest / "splits.parquet")
    assert list(s.columns) == ["ticker", "date", "value"]
    assert s.sort_values(["ticker", "date"]).values.tolist() == [
        ["AAA", pd.Timestamp("2000-01-10"), 2.0], ["MKT", pd.Timestamp("2000-01-20"), 0.25]]
    assert info["splits"] == 2 and sum(info["splits_check"].values()) == 2
    assert sc.splits_path(dest) == dest / "splits.parquet"


def test_check_splits_against_prices(tmp_path):
    """Kursprüfung der Bedeutung von ACTIONS.value: close_raw/close springt am Split-Tag um das Verhältnis."""
    from canslim.data import sharadar_cache as sc

    idx = pd.bdate_range("2022-09-01", periods=20)
    raw = np.where(idx < SPLIT, 150.0, 50.0)                    # 3:1: vorher dreifacher Rohkurs
    pd.DataFrame({"close": np.full(20, 50.0), "close_raw": raw}, index=idx).to_parquet(tmp_path / "SPL.parquet")
    s = _splits([("SPL", SPLIT, 3), ("SPL", pd.Timestamp("2022-09-20"), 2)])
    assert sc._check_splits(s, tmp_path) == {"ok": 1, "inverted": 0, "other": 1, "no_prices": 0}
    inv = _splits([("SPL", SPLIT, 1 / 3), ("XXX", SPLIT, 2)])
    assert sc._check_splits(inv, tmp_path) == {"ok": 0, "inverted": 1, "other": 0, "no_prices": 1}


def test_build_cache_requires_actions(tmp_path):
    from canslim.data import sharadar_cache as sc
    from tests.test_sharadar_cache import _write_tables

    src = tmp_path / "sharadar"
    _write_tables(src)
    (src / "ACTIONS.parquet").unlink()
    with pytest.raises(SystemExit) as ei:
        sc.build_cache(src=src, dest=tmp_path / "cache", buckets=2)
    assert "ACTIONS" in str(ei.value) and "canslim sharadar sync" in str(ei.value)


# ---------------------------------------------------------------- Abgleich (fundcheck)

def test_fundcheck_split_case_equal_after_adjustment(tmp_path):
    """BBB aus test_fundcheck (2:1-Split 01.07.2018): mit Bereinigung keine Screen-Abweichung mehr."""
    from canslim.pipeline.fundcheck import run_compare
    from tests import test_fundcheck as tf

    rows = pd.DataFrame(tf._sf1_rows("BBB", True), columns=COLS)
    p = _write(tmp_path, rows, _splits([("BBB", tf.SPLIT, 2)]))
    edgar = tf.FakeEdgar({"BBB": tf._edgar_frame(True)})
    _, summary = run_compare(edgar, SharadarFundamentals(p), ["BBB"], tf._screen_dates(),
                             lambda s: tf._bars(drift=0.0015), start=pd.Timestamp("2018-09-01"),
                             end=pd.Timestamp("2019-06-30"))
    sc = summary["screen"]
    assert sc["crosstab_CA"]["pass"]["fail"] == 0 and sc["crosstab_CA"]["fail"]["pass"] == 0
    assert sc["checks"]["C-02"].get("different", 0) == 0 and sc["checks"]["A-01"].get("different", 0) == 0
    assert sc["crosstab_CA"]["pass"]["pass"] > 0


def _bbb(tmp_path, rows, name="c"):
    from tests import test_fundcheck as tf

    p = _write(tmp_path, rows, _splits([("BBB", tf.SPLIT, 2)]), name)
    return tf.FakeEdgar({"BBB": tf._edgar_frame(True)}), SharadarFundamentals(p)


def test_fundcheck_reason_for_split_stock_with_other_deviation_is_not_split(tmp_path):
    """BBB mit zusätzlicher Abweichung im Vorjahresquartal 2017Q3 (SF1 bereinigt 2,5 × EDGAR, roh 5 ×):
    die Erklärung rechnet mit bereinigten SF1-EPS wie das Screen-Ergebnis -> „anderer Wert“, nicht „Split-Faktor“."""
    from canslim.pipeline.fundcheck import run_compare
    from tests import test_fundcheck as tf

    rows = pd.DataFrame(tf._sf1_rows("BBB", True), columns=COLS)
    q = (rows["dimension"] == "ARQ") & (rows["reportperiod"] == pd.Timestamp("2017-09-30"))
    rows.loc[q, "epsdil"] *= 2.5
    edgar, sf1 = _bbb(tmp_path, rows)
    _, summary = run_compare(edgar, sf1, ["BBB"], tf._screen_dates(), lambda s: tf._bars(drift=0.0015),
                             start=pd.Timestamp("2018-09-01"), end=pd.Timestamp("2019-06-30"))
    reasons = summary["screen"]["reasons"]
    assert reasons["C-02"].get("Vorjahresquartal anders: anderer Wert", 0) > 0
    assert not any("Split-Faktor" in r for per in reasons.values() for r in per)


def test_fundcheck_winner_probe_pure_split_shows_equal(tmp_path):
    from canslim.pipeline.fundcheck import _sf1_quarter_rows, _winner_row
    from tests import test_fundcheck as tf

    rows = pd.DataFrame(tf._sf1_rows("BBB", True), columns=COLS)
    edgar, sf1 = _bbb(tmp_path, rows)
    row, e_ca, s_ca, fails = _winner_row("BBB", pd.Timestamp("2018-12-04"), 60.0, edgar, sf1,
                                         _sf1_quarter_rows(rows))
    assert row["SF1 EPS"] == "gleich" and row["SF1 EPS Vorjahr"] == "gleich"
    assert e_ca == s_ca and not fails

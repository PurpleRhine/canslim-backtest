"""Sharadar-Download und Stichprobe (data/sharadar.py, Aufgabe C12a) – ohne Netzwerk."""

import io
import zipfile

import pandas as pd
import pytest

from canslim import config
from canslim.data import sharadar


# ---------------------------------------------------------------- Export-Ablauf (gemocktes requests)

class FakeResponse:
    def __init__(self, status_code=200, payload=None, content=b""):
        self.status_code = status_code
        self._payload = payload
        self._content = content

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i:i + chunk_size]

    def close(self):
        pass


def _zip_with_csv(name: str, csv: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(f"SHARADAR_{name}_abc123.csv", csv)
    return buf.getvalue()


class FakeSession:
    """Erste Abfrage: Status 'creating' ohne Link, zweite: 'fresh' mit Link; der Link liefert die Zip-Datei."""

    def __init__(self, csv_by_table: dict[str, str], creating_rounds: int = 1):
        self.csv = csv_by_table
        self.creating = {t: creating_rounds for t in csv_by_table}
        self.calls: list[tuple[str, dict | None]] = []

    def get(self, url, params=None, timeout=None, stream=False):
        self.calls.append((url, params))
        if url.startswith("https://files.example/"):
            table = url.rsplit("/", 1)[-1]
            return FakeResponse(content=_zip_with_csv(table, self.csv[table]))
        table = url.rsplit("/", 1)[-1].removesuffix(".json")
        if self.creating[table] > 0:
            self.creating[table] -= 1
            file = {"link": None, "status": "creating", "data_snapshot_time": None}
        else:
            file = {"link": f"https://files.example/{table}", "status": "fresh",
                    "data_snapshot_time": "2026-11-16 22:00:00 UTC"}
        return FakeResponse(payload={"datatable_bulk_download": {"file": file, "datatable": {}}})


SEP_CSV = (
    "ticker,date,open,high,low,close,volume,closeadj,closeunadj,lastupdated\n"
    "AAA,2024-01-02,10.5,11,10,10.75,1000,10.75,10.75,2024-01-03\n"
    "AAA,2024-01-03,10.8,11.2,10.6,11.0,1200,11.0,11.0,2024-01-04\n"
    "BBB,2024-01-02,20,21,19,20.5,500,20.5,20.5,2024-01-03\n"
)
TICKERS_CSV = (
    "table,permaticker,ticker,name,isdelisted,siccode,firstpricedate,lastpricedate\n"
    "SEP,1,AAA,A Corp,N,3571,2000-01-03,2024-01-03\n"
    "SEP,2,BBB,B Corp,Y,,2001-01-02,2024-01-02\n"
)


def test_sync_waits_while_creating_then_writes_parquet(tmp_path, monkeypatch):
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "geheim123")
    sess = FakeSession({"SEP": SEP_CSV, "TICKERS": TICKERS_CSV}, creating_rounds=2)
    sleeps = []
    out = sharadar.sync(tables=("TICKERS", "SEP"), dest=tmp_path, session=sess, sleep=sleeps.append,
                        poll_seconds=7, chunksize=2)

    assert len(sleeps) == 4 and all(s == 7 for s in sleeps)       # je Tabelle zweimal 'creating'
    api_calls = [c for c in sess.calls if "datatables/SHARADAR/" in c[0]]
    assert all(p["qopts.export"] == "true" and p["api_key"] == "geheim123" for _, p in api_calls)
    assert {c[0] for c in api_calls} == {f"{sharadar.API_BASE}/SEP.json", f"{sharadar.API_BASE}/TICKERS.json"}

    sep = pd.read_parquet(tmp_path / "SEP.parquet")
    assert len(sep) == 3 and set(sep["ticker"]) == {"AAA", "BBB"}
    assert pd.api.types.is_datetime64_any_dtype(sep["date"])
    assert out["SEP"]["rows"] == 3 and out["TICKERS"]["rows"] == 2
    tick = pd.read_parquet(tmp_path / "TICKERS.parquet")
    assert list(tick["ticker"]) == ["AAA", "BBB"]
    # keine Zip-Reste, keine halben Dateien
    assert sorted(p.name for p in tmp_path.iterdir()) == ["SEP.parquet", "TICKERS.parquet"]


def test_sync_chunks_with_changing_types_keep_one_schema(tmp_path, monkeypatch):
    """Spalte im ersten Teil leer, später Text; Zahl später leer – alle Teile landen in einer Datei."""
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "k")
    csv = ("ticker,action,date,value,contraticker\n"
           "AAA,split,2020-01-02,2,\n"
           "BBB,dividend,2020-01-03,,\n"
           "CCC,acquisitionby,2020-01-06,,DDD\n")
    sess = FakeSession({"ACTIONS": csv}, creating_rounds=0)
    sharadar.sync(tables=("ACTIONS",), dest=tmp_path, session=sess, sleep=lambda s: None, chunksize=2)
    df = pd.read_parquet(tmp_path / "ACTIONS.parquet")
    assert len(df) == 3
    assert df["contraticker"].iloc[2] == "DDD"
    assert df["value"].iloc[0] == 2


def test_sync_without_key_gives_clear_message(tmp_path, monkeypatch):
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    monkeypatch.setattr(config, "_load_dotenv", lambda: None)
    with pytest.raises(sharadar.SharadarError, match="NASDAQ_DATA_LINK_API_KEY"):
        sharadar.sync(tables=("SEP",), dest=tmp_path, session=FakeSession({"SEP": SEP_CSV}))


def test_http_error_does_not_leak_key(tmp_path, monkeypatch):
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "supergeheim")

    class Denied:
        def get(self, url, params=None, timeout=None, stream=False):
            return FakeResponse(status_code=403, payload={"quandl_error": {"message": "no access"}})

    with pytest.raises(sharadar.SharadarError) as ei:
        sharadar.sync(tables=("SF1",), dest=tmp_path, session=Denied(), sleep=lambda s: None)
    assert "403" in str(ei.value) and "supergeheim" not in str(ei.value)


def test_default_tables_and_sf3_option():
    assert sharadar.DEFAULT_TABLES == ("TICKERS", "SEP", "SF1", "ACTIONS", "SFP")
    assert "SF3" not in sharadar.resolve_tables(None, with_sf3=False)
    assert sharadar.resolve_tables(None, with_sf3=True)[-1] == "SF3"
    assert sharadar.resolve_tables(["sep", "SF2"], with_sf3=False) == ("SEP", "SF2")


# ---------------------------------------------------------------- check(): nur Zusammenfassungen

CLOSES = [4711.13, 8123.77, 6543.21, 3917.59, 2468.97, 5791.33]


def _write_synthetic(dest):
    tickers = pd.DataFrame({
        "table": ["SEP", "SEP", "SEP", "SEP", "SF1"],
        "permaticker": [1, 2, 3, 4, 5],
        "ticker": ["LEHMQ", "WM", "WAMUQ", "AAPL", "LEHMQ"],
        "name": ["Lehman Brothers Holdings Inc", "Waste Management Inc", "Washington Mutual Inc",
                 "Apple Inc", "Lehman Brothers Holdings Inc"],
        "isdelisted": ["Y", "N", "Y", "N", "Y"],
        "siccode": ["6211", "4953", None, "3571", "6211"],
        "secfilings": ["https://sec/1", "https://sec/2", None, "https://sec/4", None],
        "firstpricedate": pd.to_datetime(["1994-05-31", "1998-07-16", "1990-01-02", "1986-01-02", "1994-05-31"]),
        "lastpricedate": pd.to_datetime(["2008-09-17", "2026-11-13", "2008-09-26", "2026-11-13", "2008-09-17"]),
    })
    tickers.to_parquet(dest / "TICKERS.parquet")
    sep = pd.DataFrame({
        "ticker": ["LEHMQ", "LEHMQ", "WAMUQ", "AAPL", "AAPL", "WM"],
        "date": pd.to_datetime(["2008-09-15", "2008-09-16", "2008-09-25", "2026-11-12", "2026-11-13",
                                "2026-11-13"]),
        "open": CLOSES, "high": CLOSES, "low": CLOSES, "close": CLOSES,
        "volume": [1e6] * 6, "closeadj": CLOSES, "closeunadj": CLOSES,
    })
    sep.to_parquet(dest / "SEP.parquet")
    sf1 = pd.DataFrame({
        "ticker": ["AAPL", "AAPL", "AAPL", "LEHMQ"],
        "dimension": ["ARQ", "ARQ", "MRY", "ARQ"],
        "calendardate": pd.to_datetime(["2024-03-31", "2024-06-30", "2023-12-31", "2008-03-31"]),
        "reportperiod": pd.to_datetime(["2024-03-30", "2024-06-29", "2023-09-30", "2008-02-29"]),
        "datekey": pd.to_datetime(["2024-05-03", "2024-08-02", "2023-11-03", "2008-04-08"]),
        "revenue": [9.0e10, 8.5e10, 3.8e11, 1.0e10],
    })
    sf1.to_parquet(dest / "SF1.parquet")
    actions = pd.DataFrame({"date": pd.to_datetime(["2008-09-15", "2020-08-31"]),
                            "action": ["bankruptcyliquidation", "split"], "ticker": ["LEHMQ", "AAPL"],
                            "value": [None, 4.0]})
    actions.to_parquet(dest / "ACTIONS.parquet")


def test_check_report_has_counts_and_cases_but_no_prices(tmp_path, monkeypatch):
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path / "data"))
    dest = tmp_path / "sharadar"
    dest.mkdir()
    _write_synthetic(dest)
    rep = sharadar.check(dest)

    out = tmp_path / "data" / "runs" / "sharadar_check.report.md"
    assert out.exists() and out.read_text(encoding="utf-8") == rep

    # Zählungen
    assert "| SEP | 6 |" in rep
    assert "Ticker gesamt (SEP): 4" in rep and "aktiv: 2" in rep and "delistet: 2" in rep
    assert "| 2008 | 2 |" in rep                                   # Delisting-Jahre
    assert "ARQ" in rep and "MRY" in rep
    assert "100.0 %" in rep                                         # datekey >= calendardate überall
    # Prüffälle: gefunden / nicht gefunden
    lines = {l.split("|")[1].strip(): l for l in rep.splitlines() if l.startswith("| ") and "|" in l[2:]}
    assert "ja" in lines["LEH"] and "LEHMQ" in lines["LEH"] and "2008-09-15" in lines["LEH"]
    assert "ja" in lines["WM"] and "WAMUQ" in lines["WM"]
    assert lines["WM"].split("|")[3].strip() == "WAMUQ"            # nicht Waste Management (heute WM)
    for case in ("BSC", "CC", "SIVB", "FRC", "ENE", "WCOM"):
        assert "nein" in lines[case]
    # keine Kurswerte im Bericht
    for v in CLOSES:
        for s in (str(v), f"{v:.2f}", f"{v:,.2f}", f"{v:.1f}", f"{v:.0f}"):
            assert s not in rep, s


def test_check_handles_missing_tables(tmp_path, monkeypatch):
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path / "data"))
    dest = tmp_path / "leer"
    dest.mkdir()
    rep = sharadar.check(dest)
    assert "fehlt" in rep and "sharadar sync" in rep


def test_cli_sharadar_check_and_missing_key(tmp_path, monkeypatch, capsys):
    from canslim.cli import main

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    (tmp_path / "sharadar").mkdir()
    _write_synthetic(tmp_path / "sharadar")
    main(["sharadar", "check"])
    assert (tmp_path / "runs" / "sharadar_check.report.md").exists()

    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    monkeypatch.setattr(config, "_load_dotenv", lambda: None)
    with pytest.raises(SystemExit, match="NASDAQ_DATA_LINK_API_KEY"):
        main(["sharadar", "sync"])


# ---------------------------------------------------------------- Nachbesserung C12a

def test_text_in_later_chunk_is_not_lost(tmp_path, monkeypatch):
    """Reviewer-Fall: contraticker sieht im ersten Teil wie eine Zahl aus, später steht Text."""
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "k")
    sess = FakeSession({"ACTIONS": "ticker,contraticker\nA,1\nB,2\nC,XYZ\n"}, creating_rounds=0)
    sharadar.sync(tables=("ACTIONS",), dest=tmp_path, session=sess, sleep=lambda s: None, chunksize=2)
    df = pd.read_parquet(tmp_path / "ACTIONS.parquet")
    assert list(df["contraticker"]) == ["1", "2", "XYZ"]


def test_unknown_column_stays_text(tmp_path, monkeypatch):
    """Unbekannte Spalten werden nicht aus dem ersten Teil geraten, sondern als Text gespeichert."""
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "k")
    sess = FakeSession({"TICKERS": "ticker,foo\nA,1\nB,2\nC,XYZ\n"}, creating_rounds=0)
    sharadar.sync(tables=("TICKERS",), dest=tmp_path, session=sess, sleep=lambda s: None, chunksize=2)
    assert list(pd.read_parquet(tmp_path / "TICKERS.parquet")["foo"]) == ["1", "2", "XYZ"]


def test_conversion_loss_above_threshold_aborts(tmp_path, monkeypatch):
    """Bekannte Zahlspalte mit Text in einem späteren Teil: Verlust > 0,1 % → Abbruch mit Tabelle/Spalte/Anzahl."""
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "k")
    sess = FakeSession({"SEP": "ticker,date,close\nA,2024-01-02,1\nB,2024-01-02,2\nC,2024-01-02,XYZ\n"},
                       creating_rounds=0)
    with pytest.raises(sharadar.SharadarError, match=r"SEP.*close.*1 "):
        sharadar.sync(tables=("SEP",), dest=tmp_path, session=sess, sleep=lambda s: None, chunksize=2)
    assert not any(tmp_path.iterdir())                 # keine halbe Datei, kein Zip-Rest


def test_small_conversion_loss_is_reported(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("NASDAQ_DATA_LINK_API_KEY", "k")
    rows = "".join(f"T{i},2024-01-02\n" for i in range(3000)) + "X,kaputt\n"
    sess = FakeSession({"SEP": "ticker,date\n" + rows}, creating_rounds=0)
    with caplog.at_level("WARNING", logger="canslim.data.sharadar"):
        sharadar.sync(tables=("SEP",), dest=tmp_path, session=sess, sleep=lambda s: None, chunksize=1000)
    df = pd.read_parquet(tmp_path / "SEP.parquet")
    assert len(df) == 3001 and df["date"].isna().sum() == 1
    assert any("SEP" in r.getMessage() and "date" in r.getMessage() and "1 " in r.getMessage()
               for r in caplog.records)


def test_check_survives_missing_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path / "data"))
    dest = tmp_path / "sharadar"
    dest.mkdir()
    _write_synthetic(dest)
    pd.read_parquet(dest / "SEP.parquet").drop(columns=["date"]).to_parquet(dest / "SEP.parquet")
    pd.read_parquet(dest / "SF1.parquet").drop(columns=["datekey", "dimension"]).to_parquet(dest / "SF1.parquet")
    pd.read_parquet(dest / "ACTIONS.parquet").drop(columns=["action"]).to_parquet(dest / "ACTIONS.parquet")
    rep = sharadar.check(dest)
    assert "SEP ohne Spalte date – Kurstage nicht prüfbar" in rep
    assert "SF1 ohne Spalte datekey" in rep
    assert "ACTIONS ohne Spalte action" in rep

    t = pd.read_parquet(dest / "TICKERS.parquet").drop(columns=["ticker", "isdelisted", "lastpricedate"])
    t.to_parquet(dest / "TICKERS.parquet")
    rep = sharadar.check(dest)
    assert "TICKERS ohne Spalte ticker" in rep
    for v in CLOSES:
        assert f"{v:.2f}" not in rep

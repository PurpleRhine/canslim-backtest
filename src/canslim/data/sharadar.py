"""Sharadar Core US Equities Bundle (Nasdaq Data Link) laden und stichprobenartig prüfen (Aufgabe C12a).

Den Backtest bindet C12b an: `canslim sharadar build-cache` (data/sharadar_cache.py) übersetzt die Tabellen,
`implementation.data.source: sharadar` wählt sie. Das Screening (live) nutzt weiter Alpaca/EDGAR.

Lizenz (Personal Use): Rohdaten nur unter ``data/sharadar/`` ablegen, nie ins Repo, nie veröffentlichen und nie
einzelne Kurse ausgeben – Logs und Bericht enthalten nur Zählungen und Zeiträume. Der API-Schlüssel kommt aus
``NASDAQ_DATA_LINK_API_KEY`` (``.env``) und wird nie geloggt oder in Fehlermeldungen übernommen.

Ablauf je Tabelle (Bulk-Export der Tables API):
  1. ``GET /api/v3/datatables/SHARADAR/<NAME>.json?qopts.export=true&api_key=…`` → Status der Export-Datei;
     solange ``creating`` (oder noch kein Link): warten und erneut fragen.
  2. Link (Zip mit einer CSV) herunterladen, CSV in Teilen lesen und als ``<NAME>.parquet`` schreiben
     (ein Teil = eine Row Group, so reicht der Speicher auch für SEP mit zig Millionen Zeilen).
"""

from __future__ import annotations

import logging
import os
import time
import zipfile
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from canslim import config

log = logging.getLogger(__name__)

API_BASE = "https://data.nasdaq.com/api/v3/datatables/SHARADAR"
ENV_KEY = "NASDAQ_DATA_LINK_API_KEY"
DEFAULT_TABLES = ("TICKERS", "SEP", "SF1", "ACTIONS", "SFP")   # SFP: Index-ETFs SPY/QQQ/DIA (C12b)
SF3_TABLE = "SF3"                    # Institutionen – sehr groß, nur per Option (SF2 = Insider: über --tables)

# Spalten, die als Datum gespeichert werden (Sharadar-Bezeichnungen)
DATE_COLUMNS = {"date", "datekey", "calendardate", "reportperiod", "lastupdated", "firstadded",
                "firstpricedate", "lastpricedate", "firstquarter", "lastquarter", "filingdate",
                "transactiondate", "dateexercisable", "expirationdate"}
# Feste Typvorgaben statt Raten aus dem ersten Teil: bekannte Zahlspalten je Tabelle; alles Übrige ist Text.
_PRICE_COLUMNS = {"open", "high", "low", "close", "volume", "closeadj", "closeunadj"}
NUMERIC_COLUMNS: dict[str, set[str]] = {
    "SEP": _PRICE_COLUMNS,
    "SFP": _PRICE_COLUMNS,
    "ACTIONS": {"value"},
    "TICKERS": {"permaticker"},
    "SF3": {"value", "units", "price"},
    "SF2": {"sharesownedbeforetransaction", "transactionshares", "sharesownedfollowingtransaction",
            "transactionpricepershare", "transactionvalue", "priceexercisable", "rownum"},
}
# SF1 hat rund 100 Kennzahlen (alle Zahlen): dort ist umgekehrt alles Zahl außer diesen Textspalten
SF1_TEXT_COLUMNS = {"ticker", "dimension", "fiscalperiod"}
# Höchstens dieser Anteil der Nicht-Leerwerte je Spalte darf bei der Umwandlung verloren gehen, sonst Abbruch
MAX_LOSS_SHARE = 0.001

# Prüffälle (Survivorship Bias): Kurzname -> (mögliche Ticker, Namensbestandteil zur Unterscheidung)
CHECK_CASES: list[tuple[str, tuple[str, ...], str]] = [
    ("LEH", ("LEH", "LEHMQ"), "lehman brothers"),
    ("BSC", ("BSC",), "bear stearns"),
    ("WM", ("WM", "WAMUQ", "WAMU"), "washington mutual"),
    ("CC", ("CC", "CCTYQ"), "circuit city"),
    ("SIVB", ("SIVB", "SIVBQ"), "svb financial"),
    ("FRC", ("FRC", "FRCB"), "first republic"),
    ("ENE", ("ENE", "ENRNQ"), "enron"),
    ("WCOM", ("WCOM", "WCOEQ"), "worldcom"),
]


class SharadarError(RuntimeError):
    """Verständlicher Fehler ohne URL/Schlüssel."""


def default_dest() -> Path:
    return config.data_dir() / "sharadar"


def api_key() -> str:
    config._load_dotenv()
    key = os.getenv(ENV_KEY) or ""
    if not key.strip():
        raise SharadarError(f"Kein API-Schlüssel: {ENV_KEY} fehlt in der Umgebung bzw. in .env "
                            "(Nasdaq Data Link → Account Settings → API Key).")
    return key.strip()


def resolve_tables(tables: Iterable[str] | None, with_sf3: bool = False) -> tuple[str, ...]:
    out = [t.strip().upper() for t in (tables or DEFAULT_TABLES) if t.strip()]
    if with_sf3 and SF3_TABLE not in out:
        out.append(SF3_TABLE)
    return tuple(out)


# ---------------------------------------------------------------- Download

def _get(session, url: str, what: str, **kw):
    """GET ohne Schlüssel in Fehlermeldungen (requests nennt sonst die volle URL samt api_key)."""
    try:
        r = session.get(url, **kw)
    except requests.RequestException as e:
        raise SharadarError(f"{what}: Netzwerkfehler ({type(e).__name__})") from None
    if r.status_code != 200:
        msg = ""
        try:
            body = r.json()
            err = body.get("quandl_error") or body.get("error") or {}
            msg = f" – {err.get('code', '')} {err.get('message', '')}".rstrip() if isinstance(err, dict) else ""
        except Exception:  # noqa: BLE001 – Antwort ohne JSON
            pass
        raise SharadarError(f"{what}: HTTP {r.status_code}{msg}")
    return r


def export_link(table: str, key: str, session, sleep: Callable[[float], None] = time.sleep,
                poll_seconds: float = 30, max_wait_seconds: float = 3 * 3600) -> tuple[str, str | None]:
    """Fragt den Bulk-Export an und wartet, bis die Datei fertig ist. Gibt (Link, Datenstand) zurück."""
    url = f"{API_BASE}/{table}.json"
    waited = 0.0
    while True:
        r = _get(session, url, f"SHARADAR/{table} Export", params={"qopts.export": "true", "api_key": key},
                 timeout=60)
        try:
            f = r.json()["datatable_bulk_download"]["file"]
        except (ValueError, KeyError, TypeError):
            raise SharadarError(f"SHARADAR/{table}: unerwartete Antwort der Export-API") from None
        status = str(f.get("status") or "").lower()
        if status == "fresh" and f.get("link"):
            return f["link"], f.get("data_snapshot_time")
        if waited >= max_wait_seconds:
            raise SharadarError(f"SHARADAR/{table}: Export nach {waited / 60:.0f} min nicht fertig (Status {status})")
        log.info("SHARADAR/%s: Export-Status %s – warte %.0f s", table, status or "?", poll_seconds)
        sleep(poll_seconds)
        waited += poll_seconds


def _download(session, link: str, target: Path, table: str) -> None:
    r = _get(session, link, f"SHARADAR/{table} Download", stream=True, timeout=600)
    try:
        with open(target, "wb") as fh:
            for block in r.iter_content(chunk_size=1 << 20):
                if block:
                    fh.write(block)
    finally:
        r.close()


def column_kinds(table: str, columns: Iterable[str]) -> dict[str, str]:
    """Spaltenart nach festen Vorgaben: date (am Namen) / num (bekannte Zahlspalten) / text (alles Übrige)."""
    kinds = {}
    for c in columns:
        if c in DATE_COLUMNS:
            kinds[c] = "date"
        elif table == "SF1":
            kinds[c] = "text" if c in SF1_TEXT_COLUMNS else "num"
        else:
            kinds[c] = "num" if c in NUMERIC_COLUMNS.get(table, set()) else "text"
    return kinds


def _normalize(df: pd.DataFrame, kinds: dict[str, str], lost: dict[str, int], filled: dict[str, int]) -> pd.DataFrame:
    """Wandelt die Spalten um und zählt je Spalte Nicht-Leerwerte (filled) und dabei verlorene Werte (lost)."""
    out = {}
    for c, k in kinds.items():
        s = df[c] if c in df.columns else pd.Series([None] * len(df), index=df.index, dtype=object)
        if k == "date":
            conv = pd.to_datetime(s, errors="coerce", format="ISO8601").astype("datetime64[ns]")
        elif k == "num":
            conv = pd.to_numeric(s, errors="coerce").astype("float64")
        else:
            conv = s.astype(object).where(s.notna(), None)
        if k != "text":
            had = s.notna()
            filled[c] = filled.get(c, 0) + int(had.sum())
            lost[c] = lost.get(c, 0) + int((had & conv.isna()).sum())
        out[c] = conv
    return pd.DataFrame(out, index=df.index)


def _schema(kinds: dict[str, str]) -> pa.Schema:
    t = {"date": pa.timestamp("ns"), "num": pa.float64(), "text": pa.string()}
    return pa.schema([(c, t[k]) for c, k in kinds.items()])


def zip_to_parquet(zip_path: Path, target: Path, chunksize: int = 500_000, table: str | None = None,
                   max_loss_share: float = MAX_LOSS_SHARE) -> int:
    """Liest die CSV im Zip in Teilen und schreibt eine Parquet-Datei (eine Row Group je Teil). Gibt Zeilen zurück.
    Nicht umwandelbare Werte in Zahl-/Datumsspalten werden leer, gezählt und gemeldet; liegt ihr Anteil in einer
    Spalte über ``max_loss_share``, bricht die Tabelle ab (die alte Parquet-Datei bleibt dann unverändert)."""
    table = table or target.stem
    tmp = target.with_name(target.name + ".tmp")
    rows, writer, kinds, schema = 0, None, None, None
    lost: dict[str, int] = {}
    filled: dict[str, int] = {}
    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                raise SharadarError(f"{zip_path.name}: erwartet genau eine CSV im Zip, gefunden {len(members)}")
            with zf.open(members[0]) as fh:
                for chunk in pd.read_csv(fh, chunksize=chunksize, dtype=str, keep_default_na=False,
                                         na_values=[""]):
                    if kinds is None:
                        kinds = column_kinds(table, chunk.columns)
                        schema = _schema(kinds)
                        writer = pq.ParquetWriter(tmp, schema, compression="zstd")
                    tbl = pa.Table.from_pandas(_normalize(chunk, kinds, lost, filled), schema=schema, preserve_index=False)
                    writer.write_table(tbl)
                    rows += len(chunk)
        if writer is None:                     # leere CSV
            raise SharadarError(f"{zip_path.name}: CSV ohne Zeilen")
        writer.close()
        writer = None
        too_many = []
        for c, n in lost.items():
            if n:
                msg = f"SHARADAR/{table}: Spalte {c} – {n:,} von {filled[c]:,} Werten nicht umwandelbar (→ leer)"
                log.warning(msg)
                if n > max_loss_share * filled[c]:
                    too_many.append(msg)
        if too_many:
            raise SharadarError("; ".join(too_many) + f" – mehr als {max_loss_share:.1%}, Tabelle nicht gespeichert")
        tmp.replace(target)
    finally:
        if writer is not None:
            writer.close()
        if tmp.exists():
            tmp.unlink()
    return rows


def sync(tables: Iterable[str] = DEFAULT_TABLES, dest: Path | None = None, *, with_sf3: bool = False,
         session=None, sleep: Callable[[float], None] = time.sleep, poll_seconds: float = 30,
         chunksize: int = 500_000) -> dict[str, dict]:
    """Lädt jede Tabelle SHARADAR/<NAME> vollständig und speichert sie als ``dest/<NAME>.parquet``."""
    key = api_key()
    dest = Path(dest) if dest is not None else default_dest()
    dest.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    out = {}
    for table in resolve_tables(tables, with_sf3):
        t0 = time.time()
        link, snapshot = export_link(table, key, session, sleep=sleep, poll_seconds=poll_seconds)
        zip_path = dest / f"{table}.zip.part"
        try:
            _download(session, link, zip_path, table)
            rows = zip_to_parquet(zip_path, dest / f"{table}.parquet", chunksize=chunksize, table=table)
        finally:
            if zip_path.exists():
                zip_path.unlink()
        out[table] = {"rows": rows, "snapshot": snapshot, "seconds": round(time.time() - t0, 1)}
        log.info("SHARADAR/%s: %d Zeilen gespeichert (Datenstand %s)", table, rows, snapshot or "?")
    return out


# ---------------------------------------------------------------- Prüfung (nur Zusammenfassungen)

def _pf(dest: Path, table: str) -> pq.ParquetFile | None:
    p = dest / f"{table}.parquet"
    return pq.ParquetFile(p) if p.exists() else None


def _batches(pf: pq.ParquetFile, columns: list[str]):
    cols = [c for c in columns if c in pf.schema_arrow.names]
    if not cols:                               # keine der Spalten vorhanden: nur die Zeilenzahl
        yield pd.DataFrame(index=pd.RangeIndex(pf.metadata.num_rows))
        return
    for b in pf.iter_batches(columns=cols, batch_size=1_000_000):
        yield b.to_pandas()


def _d(x) -> str:
    return "–" if x is None or pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def _missing(table: str, have: Iterable[str], needed: Iterable[str], what: str) -> list[str]:
    """Hinweiszeilen für fehlende Spalten statt Absturz, z. B. „SEP ohne Spalte date – Kurstage nicht prüfbar“."""
    have = set(have)
    return [f"- {table} ohne Spalte {c} – {what}" for c in needed if c not in have]


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f} %" if b else "–"


def _table_overview(dest: Path) -> list[str]:
    date_col = {"SEP": "date", "SFP": "date", "SF1": "datekey", "ACTIONS": "date", "SF3": "calendardate",
                "SF2": "filingdate", "TICKERS": "lastpricedate"}
    lines = ["## Tabellen", "", "| Tabelle | Zeilen | von | bis | Datumsspalte | MB |", "|---|---|---|---|---|---|"]
    for table in sorted(set(DEFAULT_TABLES) | {p.stem for p in dest.glob("*.parquet")}):
        pf = _pf(dest, table)
        if pf is None:
            lines.append(f"| {table} | fehlt | | | | |")
            continue
        col = date_col.get(table)
        lo = hi = None
        if col and col in pf.schema_arrow.names:
            for b in _batches(pf, [col]):
                s = pd.to_datetime(b[col], errors="coerce")
                if s.notna().any():
                    lo = s.min() if lo is None else min(lo, s.min())
                    hi = s.max() if hi is None else max(hi, s.max())
        mb = (dest / f"{table}.parquet").stat().st_size / 1e6
        lines.append(f"| {table} | {pf.metadata.num_rows:,} | {_d(lo)} | {_d(hi)} | {col or '–'} | {mb:.1f} |")
    return lines + [""]


def _sep_tickers(dest: Path) -> pd.DataFrame | None:
    if not (dest / "TICKERS.parquet").exists():
        return None
    t = pd.read_parquet(dest / "TICKERS.parquet")
    if "table" in t.columns:
        t = t[t["table"] == "SEP"]
    return t


def _tickers_section(t: pd.DataFrame | None) -> list[str]:
    lines = ["## TICKERS (Kurstabelle SEP)", ""]
    if t is None:
        return lines + ["TICKERS fehlt.", ""]
    lines += _missing("TICKERS", t.columns, ["ticker"], "Prüffälle nicht prüfbar")
    lines += _missing("TICKERS", t.columns, ["isdelisted"], "aktiv/delistet nicht unterscheidbar")
    lines += _missing("TICKERS", t.columns, ["lastpricedate"], "Delisting-Jahre nicht prüfbar")
    delisted = t["isdelisted"].astype(str).str.upper().eq("Y") if "isdelisted" in t.columns else pd.Series(False, t.index)
    lines.append(f"- Ticker gesamt (SEP): {len(t):,} · aktiv: {int((~delisted).sum()):,} · "
                 f"delistet: {int(delisted.sum()):,}")
    for col, label in (("secfilings", "mit SEC-Verweis (`secfilings`)"), ("siccode", "mit SIC-Code (`siccode`)")):
        if col in t.columns:
            n = int(t[col].notna().sum() - t[col].astype(str).str.strip().eq("").sum())
            lines.append(f"- {label}: {n:,} ({_pct(n, len(t))})")
    if "lastpricedate" in t.columns and delisted.any():
        years = pd.to_datetime(t.loc[delisted, "lastpricedate"], errors="coerce").dt.year.dropna().astype(int)
        lines += ["", "Delisting-Jahre (letzter Kurstag der delisteten Ticker):", "",
                  "| Jahr | Anzahl |", "|---|---|"]
        lines += [f"| {y} | {n:,} |" for y, n in years.value_counts().sort_index().items()]
    return lines + [""]


def _cases_section(dest: Path, t: pd.DataFrame | None) -> list[str]:
    lines = ["## Prüffälle (Survivorship Bias)", "",
             "| Prüffall | gefunden | Ticker | erster Kurstag | letzter Kurstag | Kurstage | delistet |",
             "|---|---|---|---|---|---|---|"]
    matched: dict[str, list[str]] = {}
    for case, cands, name in CHECK_CASES:
        hits: list[str] = []
        if t is not None and "ticker" in t.columns:
            base = t["ticker"].astype(str).str.upper().str.replace(r"\d+$", "", regex=True)
            by_ticker = base.isin(cands)
            if "name" in t.columns:
                by_name = t["name"].astype(str).str.lower().str.contains(name, regex=False)
                sel = t[by_ticker & by_name]
                if sel.empty:
                    sel = t[by_name]
            else:
                sel = t[by_ticker]
            hits = sorted(sel["ticker"].astype(str).unique())
        matched[case] = hits
    stats: dict[str, list] = {}                # Ticker -> [erster, letzter, Anzahl]
    wanted = {x for h in matched.values() for x in h}
    pf = _pf(dest, "SEP")
    notes = _missing("SEP", pf.schema_arrow.names, ["ticker", "date"], "Kurstage nicht prüfbar") if pf else []
    if pf is not None and wanted and not notes:
        for b in _batches(pf, ["ticker", "date"]):
            b = b[b["ticker"].isin(wanted)]
            for tk, g in b.groupby("ticker"):
                s = stats.setdefault(tk, [None, None, 0])
                lo, hi = g["date"].min(), g["date"].max()
                s[0] = lo if s[0] is None else min(s[0], lo)
                s[1] = hi if s[1] is None else max(s[1], hi)
                s[2] += len(g)
    for case, _, _ in CHECK_CASES:
        hits = matched[case]
        if not hits:
            lines.append(f"| {case} | nein | – | – | – | 0 | – |")
            continue
        st = [stats.get(h, [None, None, 0]) for h in hits]
        firsts = [s[0] for s in st if s[0] is not None]
        lasts = [s[1] for s in st if s[1] is not None]
        n = sum(s[2] for s in st)
        dl = "–"
        if t is not None and "isdelisted" in t.columns:
            dl = ", ".join(sorted(set(t.loc[t["ticker"].isin(hits), "isdelisted"].astype(str))))
        lines.append(f"| {case} | ja | {', '.join(hits)} | {_d(min(firsts) if firsts else None)} | "
                     f"{_d(max(lasts) if lasts else None)} | {n:,} | {dl} |")
    lines += [""] + notes if notes else []
    lines += ["", "Gefunden = Eintrag in TICKERS (Tabelle SEP) mit passendem Ticker (auch mit Ziffern-Anhang) und "
              "Namen; Kurstage = Zeilen in SEP.", ""]
    return lines


def _sf1_section(dest: Path) -> list[str]:
    lines = ["## SF1 (Fundamentaldaten, point-in-time)", ""]
    pf = _pf(dest, "SF1")
    if pf is None:
        return lines + ["SF1 fehlt.", ""]
    lines += _missing("SF1", pf.schema_arrow.names, ["datekey"], "point-in-time nicht prüfbar")
    lines += _missing("SF1", pf.schema_arrow.names, ["calendardate", "reportperiod", "dimension", "ticker"],
                      "zugehörige Auswertung entfällt")
    n = ge_cal = ge_rep = n_cal = n_rep = 0
    gap_cal, gap_rep = [], []
    dims = pd.Series(dtype="int64")
    dims_ok = pd.Series(dtype="int64")         # je Dimension: Zeilen mit datekey und reportperiod
    dims_ge = pd.Series(dtype="int64")         # davon datekey >= reportperiod
    firms_by_year: dict[int, set] = {}
    for b in _batches(pf, ["ticker", "dimension", "calendardate", "reportperiod", "datekey"]):
        n += len(b)
        if "dimension" in b.columns:
            dims = dims.add(b["dimension"].value_counts(), fill_value=0)
        if "datekey" not in b.columns:
            continue
        dk = pd.to_datetime(b["datekey"], errors="coerce")
        for col, gaps in (("calendardate", gap_cal), ("reportperiod", gap_rep)):
            if col not in b.columns:
                continue
            ref = pd.to_datetime(b[col], errors="coerce")
            ok = dk.notna() & ref.notna()
            days = (dk[ok] - ref[ok]).dt.days.to_numpy(dtype="int32")
            gaps.append(days)
            if col == "calendardate":
                n_cal += int(ok.sum())
                ge_cal += int((days >= 0).sum())
            else:
                n_rep += int(ok.sum())
                ge_rep += int((days >= 0).sum())
                if "dimension" in b.columns:
                    dim = b.loc[ok, "dimension"]
                    dims_ok = dims_ok.add(dim.value_counts(), fill_value=0)
                    dims_ge = dims_ge.add(dim[days >= 0].value_counts(), fill_value=0)
        if "calendardate" in b.columns and "ticker" in b.columns:
            yr = pd.to_datetime(b["calendardate"], errors="coerce").dt.year
            for y, g in b.assign(_y=yr).dropna(subset=["_y"]).groupby("_y"):
                firms_by_year.setdefault(int(y), set()).update(g["ticker"].astype(str).unique())

    def med(parts):
        a = np.concatenate(parts) if parts else np.array([])
        return f"{float(np.median(a)):.0f}" if len(a) else "–"

    lines += [f"- Zeilen: {n:,}",
              f"- `datekey` (Einreichung) ≥ `calendardate`: {_pct(ge_cal, n_cal)} von {n_cal:,} Zeilen; "
              f"Median-Abstand {med(gap_cal)} Tage",
              f"- `datekey` ≥ `reportperiod`: {_pct(ge_rep, n_rep)} von {n_rep:,} Zeilen; "
              f"Median-Abstand {med(gap_rep)} Tage", "",
              "| Dimension | Zeilen | `datekey` ≥ `reportperiod` |", "|---|---|---|"]
    lines += [f"| {d} | {int(c):,} | {_pct(int(dims_ge.get(d, 0)), int(dims_ok.get(d, 0)))} |"
              for d, c in dims.sort_index().items()]
    lines += ["", "Firmen (Ticker) mit SF1-Daten je Jahr (`calendardate`):", "", "| Jahr | Firmen |", "|---|---|"]
    lines += [f"| {y} | {len(s):,} |" for y, s in sorted(firms_by_year.items())]
    return lines + [""]


def _actions_section(dest: Path) -> list[str]:
    pf = _pf(dest, "ACTIONS")
    if pf is None:
        return []
    if "action" not in pf.schema_arrow.names:
        return ["## ACTIONS", ""] + _missing("ACTIONS", pf.schema_arrow.names, ["action"],
                                             "Ereignisse nicht zählbar") + [""]
    counts = pd.Series(dtype="int64")
    for b in _batches(pf, ["action"]):
        counts = counts.add(b["action"].value_counts(), fill_value=0)
    lines = ["## ACTIONS (Ereignisse, häufigste 20)", "", "| Ereignis | Anzahl |", "|---|---|"]
    lines += [f"| {a} | {int(c):,} |" for a, c in counts.sort_values(ascending=False).head(20).items()]
    return lines + [""]


def check(dest: Path | None = None, report_path: Path | None = None) -> str:
    """Zusammengefasster Markdown-Bericht über die geladenen Tabellen – ohne einzelne Kurse oder Kennzahlen.
    Wird nach ``data/runs/sharadar_check.report.md`` geschrieben (vom Push-Skript veröffentlicht)."""
    dest = Path(dest) if dest is not None else default_dest()
    lines = ["# Sharadar – Stichprobe der geladenen Daten (C12a)", "",
             f"Stand: {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC. Nur Zählungen und Zeiträume, keine Kurse "
             "(Lizenz: Personal Use, Rohdaten nicht weitergeben).", ""]
    if not dest.exists() or not any(dest.glob("*.parquet")):
        lines += [f"Keine Tabellen unter `{dest.name}/` (alle fehlen) – zuerst `canslim sharadar sync`.", ""]
    lines += _table_overview(dest) if dest.exists() else []
    t = _sep_tickers(dest) if dest.exists() else None
    lines += _tickers_section(t)
    lines += _cases_section(dest, t) if dest.exists() else []
    lines += _sf1_section(dest) if dest.exists() else []
    lines += _actions_section(dest) if dest.exists() else []
    text = "\n".join(lines).rstrip() + "\n"
    report_path = report_path or config.data_dir() / "runs" / "sharadar_check.report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return text

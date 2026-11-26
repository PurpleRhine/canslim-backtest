"""Sharadar-Tabellen in die Formate übersetzen, die der Backtest schon kennt (Aufgabe C12b).

``canslim sharadar build-cache`` liest ``data/sharadar/*.parquet`` (aus ``canslim sharadar sync``) und schreibt
einmalig nach ``data/sharadar_cache/``:

    bars/<TICKER>.parquet   Tageskerzen wie ``store.save_bars`` (BAR_COLUMNS + close_raw, volume_raw) aus SEP,
                            Index-ETFs SPY/QQQ/DIA aus SFP
    exchanges.json          Symbol -> Börse (NYSE, NASDAQ, AMEX, OTC) wie ``store.save_exchanges``
    sic.json                Symbol -> {sic, name} wie ``store.save_sic_map`` (TICKERS siccode/sicindustry)
    fundamentals.parquet    SF1 ARQ/ARY point-in-time (datekey = ab wann bekannt), für SharadarFundamentals
    splits.parquet          Splits aus ACTIONS (ticker, date, value = neue Aktien je alte Aktie, z. B. 3:1 = 3.0,
                            1:10-Reverse-Split = 0.1) für die point-in-time Split-Bereinigung der SF1-EPS (C16)
    tickers.parquet         Universum mit permaticker (stabile ID), Kategorie, Börse, delistet ja/nein

Mit ``implementation.data.source: sharadar`` nimmt der Backtest dann diese Ablage statt ``data/bars`` + SEC EDGAR.

Adjustierung (Regelwerk §12.1): wie Alpaca ``Adjustment.ALL`` – open/high/low/close split- **und**
dividendenbereinigt (SEP-Preis × closeadj/close), Volumen splitbereinigt (SEP volume); ``close_raw`` = closeunadj,
``volume_raw`` = damals gehandelte Stückzahl (volume / (closeunadj/close)).

Speicher: SEP (~46 Mio. Zeilen) wird in Teilen gelesen und nach Ticker auf ``buckets`` Zwischendateien verteilt;
danach wird je Zwischendatei ein Bruchteil der Kurse gleichzeitig verarbeitet.

Lizenz: alles bleibt unter ``data/`` auf dem Server; Logs enthalten nur Zählungen, keine Kurse.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from canslim import config
from canslim.config import P
from canslim.data import BAR_COLUMNS, RAW_COLUMNS

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume", "closeadj", "closeunadj"]
SF1_DIMENSIONS = ("ARQ", "ARY")                   # as reported: Quartale, Geschäftsjahre (keine Restatements)
SF1_FIELDS = ["epsdil", "revenue", "netinc", "ebt", "equity"]
EXCHANGE_NAMES = {"NYSEMKT": "AMEX"}              # Sharadar -> Bezeichnung wie bei Alpaca
BUILD_HINT = "canslim sharadar build-cache"


def cache_dir() -> Path:
    return config.data_dir() / "sharadar_cache"


def source_dir() -> Path:
    return config.data_dir() / "sharadar"


def missing_cache_message(dest: Path | None = None) -> str:
    return (f"Kein Sharadar-Cache mit SPY unter {dest or cache_dir()}. Erst '{BUILD_HINT}' laufen lassen "
            "(braucht data/sharadar/ aus 'canslim sharadar sync').")


# ---------------------------------------------------------------- Universum

def _cfg(key: str, default):
    return P("implementation", "data", key, default=default) or default


def select_universe(tickers: pd.DataFrame) -> pd.DataFrame:
    """Stammaktien wie beim Alpaca-Universum (NYSE/NASDAQ/AMEX, keine ETFs/Fonds/Vorzugsaktien), inklusive
    delisteter Firmen. Delistete Firmen, die zuletzt außerbörslich gehandelt wurden (z. B. nach einer Insolvenz),
    bleiben drin – sonst fehlten genau die Verlierer. Ticker wie in Sharadar (wiederverwendete mit Ziffer, z. B.
    ``XYZ1``), ``permaticker`` als stabile ID."""
    t = tickers
    if "table" in t.columns:
        t = t[t["table"] == "SEP"]
    cats = set(_cfg("sharadar_categories", ["Domestic Common Stock", "Domestic Common Stock Primary Class",
                                            "Domestic Common Stock Secondary Class"]))
    listed = set(_cfg("sharadar_exchanges", ["NYSE", "NASDAQ", "NYSEMKT"]))
    otc = set(_cfg("sharadar_delisted_exchanges", ["OTC"]))
    exch = t["exchange"].astype(str).str.upper()
    delisted = t["isdelisted"].astype(str).str.upper().eq("Y")
    ok = t["category"].isin(cats) & (exch.isin(listed) | (delisted & exch.isin(otc)))
    tick = t["ticker"].astype(str)
    ok &= tick.str.len().gt(0) & ~tick.str.contains("/", regex=False) & t["ticker"].notna()
    u = t[ok].copy()
    if "lastpricedate" in u.columns:                 # doppelte Ticker: der zuletzt gehandelte gilt
        u = u.sort_values("lastpricedate", na_position="first")
    u = u.drop_duplicates("ticker", keep="last")
    u["exchange"] = u["exchange"].astype(str).str.upper().map(lambda e: EXCHANGE_NAMES.get(e, e))
    u["isdelisted"] = np.where(u["isdelisted"].astype(str).str.upper().eq("Y"), "Y", "N")
    keep = [c for c in ("ticker", "permaticker", "name", "exchange", "isdelisted", "category", "siccode",
                        "sicindustry", "firstpricedate", "lastpricedate") if c in u.columns]
    return u[keep].sort_values("ticker").reset_index(drop=True)


def _sic_code(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if not s.isdigit():
        return None
    return s.zfill(4)


# ---------------------------------------------------------------- Kurse

def sep_to_bars(g: pd.DataFrame) -> pd.DataFrame:
    """SEP/SFP-Zeilen eines Tickers -> Bars im Format von store.save_bars (Adjustierung wie Alpaca ALL)."""
    g = g.sort_values("date").drop_duplicates("date", keep="last")
    g = g[g["close"].notna() & (g["close"] > 0)]
    close = g["close"].to_numpy(dtype="float64")
    adj = g["closeadj"].to_numpy(dtype="float64") / close
    adj = np.where(np.isfinite(adj) & (adj > 0), adj, 1.0)         # fehlt closeadj: nur splitbereinigt
    unadj = g["closeunadj"].to_numpy(dtype="float64")
    split = unadj / close
    ok_split = np.isfinite(split) & (split > 0)
    split = np.where(ok_split, split, 1.0)

    def px(col):
        v = g[col].to_numpy(dtype="float64")
        return np.where(np.isfinite(v), v, close) * adj

    volume = np.nan_to_num(g["volume"].to_numpy(dtype="float64"), nan=0.0)
    out = pd.DataFrame({"open": px("open"), "high": px("high"), "low": px("low"), "close": close * adj,
                        "volume": volume, "close_raw": np.where(ok_split, unadj, close),
                        "volume_raw": volume / split},
                       index=pd.DatetimeIndex(g["date"].to_numpy(), name="timestamp"))
    return out[BAR_COLUMNS + RAW_COLUMNS]


def _iter_filtered(path: Path, columns: list[str], tickers: list[str],
                   extra=None) -> Iterator[tuple[pd.DataFrame, int, int]]:
    """Liest eine Parquet-Datei in Teilen, nur Zeilen der gewünschten Ticker. Gibt (Teil, gelesen, gesamt)."""
    pf = pq.ParquetFile(path)
    have = pf.schema_arrow.names
    miss = [c for c in columns if c not in have]
    if miss:
        raise SystemExit(f"{path.name}: Spalten fehlen ({', '.join(miss)}) – Datei neu laden mit 'canslim sharadar sync'.")
    total, seen = pf.metadata.num_rows, 0
    values = pa.array(tickers, type=pa.string())
    # je Row Group (C12a: ein Teil à 500 000 Zeilen); iter_batches behielt im Test bis zum Ende alle gelesenen
    # Puffer im Speicher (~60 MB je Mio. Zeilen, bei SEP mehrere GB)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=columns)
        seen += tbl.num_rows
        mask = pc.is_in(tbl["ticker"].cast(pa.string()), value_set=values)
        if extra is not None:
            mask = pc.and_(mask, extra(tbl))
        tbl = tbl.filter(mask)
        yield (tbl.to_pandas() if tbl.num_rows else None), seen, total


def _write_stock_bars(sep: Path, tickers: list[str], out: Path, work: Path, buckets: int) -> dict[str, int]:
    """Durchgang 1: SEP in Teilen lesen und nach Ticker auf Zwischendateien verteilen.
    Durchgang 2: je Zwischendatei alle Ticker zu Bars umwandeln. Gibt {Ticker: Zeilen}."""
    bucket_of = {t: i % buckets for i, t in enumerate(tickers)}
    work.mkdir(parents=True, exist_ok=True)
    writers: dict[int, pq.ParquetWriter] = {}
    schema = None
    last_log = 0.0
    try:
        for df, seen, total in _iter_filtered(sep, PRICE_COLUMNS, tickers):
            if df is not None:
                for k, part in df.groupby(df["ticker"].map(bucket_of), sort=False):
                    tbl = pa.Table.from_pandas(part, preserve_index=False)
                    schema = schema or tbl.schema
                    if k not in writers:
                        writers[k] = pq.ParquetWriter(work / f"b{int(k):03d}.parquet", schema)
                    writers[k].write_table(tbl.cast(schema))
            if time.time() - last_log > 30 or seen == total:
                log.info("SEP verteilen: %d/%d Zeilen (%.0f %%)", seen, total, 100 * seen / max(total, 1))
                last_log = time.time()
    finally:
        for w in writers.values():
            w.close()
    rows: dict[str, int] = {}
    files = sorted(work.glob("b*.parquet"))
    for i, f in enumerate(files, 1):
        df = pd.read_parquet(f)
        for t, g in df.groupby("ticker", sort=False):
            bars = sep_to_bars(g)
            if len(bars):
                bars.to_parquet(out / f"{t}.parquet")
                rows[str(t)] = len(bars)
        del df
        f.unlink()
        log.info("Bars schreiben: Teil %d/%d, %d Aktien bisher", i, len(files), len(rows))
    return rows


# ---------------------------------------------------------------- Fundamentaldaten

def _fundamentals(sf1: Path, tickers: list[str]) -> pd.DataFrame:
    have = pq.ParquetFile(sf1).schema_arrow.names
    fields = [c for c in SF1_FIELDS if c in have]
    if not fields:
        raise SystemExit(f"{sf1.name}: keine der Kennzahlen {', '.join(SF1_FIELDS)} – 'canslim sharadar sync'.")
    dims = pa.array(list(SF1_DIMENSIONS), type=pa.string())
    parts = [df for df, _, _ in _iter_filtered(
        sf1, ["ticker", "dimension", "reportperiod", "datekey"] + fields, tickers,
        extra=lambda t: pc.is_in(t["dimension"].cast(pa.string()), value_set=dims)) if df is not None]
    cols = ["ticker", "dimension", "reportperiod", "datekey"] + SF1_FIELDS
    if not parts:
        return pd.DataFrame(columns=cols)
    df = pd.concat(parts, ignore_index=True)
    for c in SF1_FIELDS:
        df[c] = df[c].astype("float64") if c in df else np.nan
    df = df[df["reportperiod"].notna() & df["datekey"].notna()]
    return df[cols].sort_values(["ticker", "dimension", "reportperiod", "datekey"]).reset_index(drop=True)


# ---------------------------------------------------------------- Splits (C16)

SPLIT_COLUMNS = ["ticker", "date", "value"]


def _splits(actions: Path, tickers: list[str]) -> pd.DataFrame:
    """Split-Ereignisse der Universums-Ticker aus ACTIONS (action == "split"). value = Verhältnis neue/alte
    Aktien (Sharadar: 3:1-Split = 3.0, Reverse-Split 1:10 = 0.1); Zeilen ohne gültiges Verhältnis (≤ 0, NaN, 1)
    fallen weg."""
    have = pq.ParquetFile(actions).schema_arrow.names
    if miss := [c for c in ("date", "action", "ticker", "value") if c not in have]:
        raise SystemExit(f"{actions.name}: Spalten fehlen ({', '.join(miss)}) – "
                         "'canslim sharadar sync --tables ACTIONS' laufen lassen.")
    parts = [df for df, _, _ in _iter_filtered(
        actions, ["ticker", "date", "action", "value"], tickers,
        extra=lambda t: pc.equal(pc.utf8_lower(t["action"].cast(pa.string())), "split")) if df is not None]
    if not parts:
        return pd.DataFrame({"ticker": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                             "value": pd.Series(dtype="float64")})
    df = pd.concat(parts, ignore_index=True)
    df["ticker"] = df["ticker"].astype(str)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    df = df[df["date"].notna() & np.isfinite(df["value"]) & (df["value"] > 0) & (df["value"] != 1.0)]
    df = df.drop_duplicates(["ticker", "date"], keep="last")
    return df[SPLIT_COLUMNS].sort_values(["ticker", "date"]).reset_index(drop=True)


def _check_splits(splits: pd.DataFrame, bars: Path, tol: float = 0.05) -> dict[str, int]:
    """Plausibilität von ACTIONS.value an den Kursen: (close_raw/close) am Handelstag vor dem Split geteilt durch
    denselben Quotienten am Split-Tag = Split-Verhältnis. Zählt passend / umgekehrt (1/value) / anders / ohne
    Kurse. Nur Zählungen (Log und build_info), keine Kurse."""
    out = {"ok": 0, "inverted": 0, "other": 0, "no_prices": 0}
    for t, g in splits.groupby("ticker", sort=False):
        f = bars / f"{t}.parquet"
        if not f.exists():
            out["no_prices"] += len(g)
            continue
        b = pd.read_parquet(f, columns=["close", "close_raw"])
        ratio = (b["close_raw"] / b["close"]).to_numpy(dtype="float64")
        idx = b.index.to_numpy()
        for d, v in zip(g["date"].to_numpy(), g["value"].to_numpy(dtype="float64")):
            i = int(np.searchsorted(idx, d, side="left"))
            if i == 0 or i >= len(idx):
                out["no_prices"] += 1
                continue
            implied = ratio[i - 1] / ratio[i]
            if not np.isfinite(implied) or implied <= 0:
                out["other"] += 1
            elif abs(implied / v - 1) <= tol:
                out["ok"] += 1
            elif abs(implied * v - 1) <= tol:
                out["inverted"] += 1
            else:
                out["other"] += 1
    return out


def splits_path(dest: Path | None = None) -> Path:
    return Path(dest or cache_dir()) / "splits.parquet"


# ---------------------------------------------------------------- build-cache

def build_cache(src: Path | None = None, dest: Path | None = None, buckets: int = 32) -> dict:
    """Schreibt den Cache neu (alte Bars werden ersetzt). Gibt Zählungen zurück (keine Kurse)."""
    t0 = time.time()
    src, dest = Path(src or source_dir()), Path(dest or cache_dir())
    if not (src / "SFP.parquet").exists():
        raise SystemExit(f"SFP fehlt unter {src} (Index-ETFs SPY/QQQ/DIA). "
                         "Erst 'canslim sharadar sync --tables SFP' laufen lassen.")
    for table in ("TICKERS", "SEP", "SF1", "ACTIONS"):
        if not (src / f"{table}.parquet").exists():
            raise SystemExit(f"{table} fehlt unter {src}. Erst 'canslim sharadar sync' laufen lassen.")
    uni = select_universe(pd.read_parquet(src / "TICKERS.parquet"))
    tickers = uni["ticker"].tolist()
    log.info("Universum: %d Stammaktien, davon %d delistet", len(uni), int((uni["isdelisted"] == "Y").sum()))
    idx_syms = list(P("implementation", "market", "index_symbols", default=["SPY", "QQQ", "DIA"]))

    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "bars.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    rows = _write_stock_bars(src / "SEP.parquet", tickers, tmp, dest / "_work", buckets)
    shutil.rmtree(dest / "_work", ignore_errors=True)

    sfp = [df for df, _, _ in _iter_filtered(src / "SFP.parquet", PRICE_COLUMNS, idx_syms)
           if df is not None]
    sfp_df = pd.concat(sfp, ignore_index=True) if sfp else pd.DataFrame(columns=PRICE_COLUMNS)
    found_idx = []
    for t, g in sfp_df.groupby("ticker"):
        sep_to_bars(g).to_parquet(tmp / f"{t}.parquet")
        found_idx.append(str(t))
    if idx_syms and idx_syms[0] not in found_idx:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit(f"{idx_syms[0]} fehlt in SFP – 'canslim sharadar sync --tables SFP' erneut laufen lassen.")
    if missing := sorted(set(idx_syms) - set(found_idx)):
        log.warning("Index-ETFs ohne Kurse in SFP: %s", ", ".join(missing))

    shutil.rmtree(dest / "bars", ignore_errors=True)
    tmp.rename(dest / "bars")

    uni = uni[uni["ticker"].isin(rows)].reset_index(drop=True)
    (dest / "exchanges.json").write_text(json.dumps(dict(zip(uni["ticker"], uni["exchange"])), indent=0,
                                                    sort_keys=True))
    sic = {}
    for r in uni.itertuples():
        code = _sic_code(getattr(r, "siccode", None))
        if code:
            name = getattr(r, "sicindustry", None)
            sic[r.ticker] = {"sic": code, "name": name if isinstance(name, str) and name else None}
    (dest / "sic.json").write_text(json.dumps(sic, indent=0, sort_keys=True))
    uni.to_parquet(dest / "tickers.parquet", index=False)

    fund = _fundamentals(src / "SF1.parquet", tickers)
    fund.to_parquet(dest / "fundamentals.parquet", index=False)
    splits = _splits(src / "ACTIONS.parquet", tickers)
    splits.to_parquet(splits_path(dest), index=False)
    check = _check_splits(splits, dest / "bars")
    log.info("Splits: %d (Kursprüfung ACTIONS.value: %s)", len(splits), check)
    if check["inverted"] > check["ok"]:
        log.warning("ACTIONS.value wirkt umgekehrt (alte/neue Aktien) – Split-Bereinigung der SF1-EPS prüfen!")
    info = {"stocks": len(uni), "delisted": int((uni["isdelisted"] == "Y").sum()), "index_etfs": len(found_idx),
            "bar_rows": int(sum(rows.values())), "sic_codes": len(sic), "fundamental_rows": len(fund),
            "fundamental_tickers": int(fund["ticker"].nunique()), "splits": len(splits),
            "splits_check": check, "seconds": round(time.time() - t0, 1)}
    (dest / "build_info.json").write_text(json.dumps({**info, "built": pd.Timestamp.now().isoformat()}, indent=1))
    log.info("Sharadar-Cache fertig: %s", info)
    return info


# ---------------------------------------------------------------- Laden (Backtest)

def load_cache_bars(since: pd.Timestamp | None = None, columns: list[str] | None = None,
                    dtype: str | None = None, dest: Path | None = None,
                    symbols: set[str] | None = None) -> dict[str, pd.DataFrame]:
    """Wie store.load_all_bars, aber aus dem Sharadar-Cache und nur ab ``since`` (spart Speicher bei spätem
    Start). Aktien, deren Kurse vor ``since`` enden, fallen weg; ``symbols``: nur diese lesen (C14
    sharadar_universe, None = alle). Fehlt der Cache: SystemExit mit dem Befehl."""
    d = Path(dest or cache_dir()) / "bars"
    if not (d / "SPY.parquet").exists():
        raise SystemExit(missing_cache_message(dest))
    out: dict[str, pd.DataFrame] = {}
    for f in sorted(d.glob("*.parquet")):
        if symbols is not None and f.stem not in symbols:
            continue
        df = pd.read_parquet(f)
        if since is not None:
            df = df.loc[pd.Timestamp(since):]
        if df.empty:
            continue
        if columns is not None:
            df = df[[c for c in columns if c in df.columns]]
        out[f.stem] = df.astype(dtype) if dtype else df
    return out


def cache_symbols(dest: Path | None = None) -> list[str]:
    """Alle Symbole mit Kursen im Cache (Dateinamen, ohne sie zu lesen)."""
    return sorted(f.stem for f in (Path(dest or cache_dir()) / "bars").glob("*.parquet"))


def load_exchanges(dest: Path | None = None) -> dict[str, str]:
    f = Path(dest or cache_dir()) / "exchanges.json"
    return json.loads(f.read_text()) if f.exists() else {}


def load_sic_map(dest: Path | None = None) -> dict[str, dict]:
    f = Path(dest or cache_dir()) / "sic.json"
    return json.loads(f.read_text()) if f.exists() else {}


def fundamentals_path(dest: Path | None = None) -> Path:
    return Path(dest or cache_dir()) / "fundamentals.parquet"


def load_delisted(dest: Path | None = None) -> set[str]:
    """Ticker, die laut TICKERS delistet sind (isdelisted == "Y"). Nur sie schließt der Backtest als DELIST –
    endet eine aktive Aktie früher als SPY (SEP- und SFP-Datenstand einen Tag auseinander), bleibt sie offen."""
    f = Path(dest or cache_dir()) / "tickers.parquet"
    if not f.exists():
        return set()
    t = pd.read_parquet(f, columns=["ticker", "isdelisted"])
    return set(t.loc[t["isdelisted"].astype(str).str.upper() == "Y", "ticker"].astype(str))


# ---------------------------------------------------------------- Auswertung gespeicherter Läufe

def run_meta(name: str, runs: Path | None = None) -> dict:
    """meta aus data/runs/<name>.summary.json (leer, wenn nicht vorhanden oder unlesbar)."""
    f = Path(runs or config.data_dir() / "runs") / f"{name}.summary.json"
    try:
        return (json.loads(f.read_text(encoding="utf-8")).get("meta") or {}) if f.exists() else {}
    except (ValueError, AttributeError):
        return {}


def bars_dir_for_run(meta: dict | None) -> Path:
    """Kursablage, mit der ein Lauf gerechnet wurde: Sharadar-Cache bei meta.data_source == "sharadar",
    sonst data/bars (Alpaca, alle älteren Läufe). Für Bericht, Diagnose, Analyse-Dateien und compare."""
    if (meta or {}).get("data_source") == "sharadar":
        return cache_dir() / "bars"
    return config.data_dir() / "bars"

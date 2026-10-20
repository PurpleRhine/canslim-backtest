"""Lokale Ablage: eine Parquet-Datei pro Symbol, Ergebnisse pro Lauf."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from canslim.config import data_dir
from canslim.data import BAR_COLUMNS, RAW_COLUMNS

# Spalten mit Listen/Dicts werden als JSON-Text gespeichert (Parquet-kompatibel)
JSON_COLUMNS = ["must_failed", "must_missing", "should_passed", "should_failed", "warnings",
                "fund_metrics", "checks"]


def _bars_dir() -> Path:
    p = data_dir() / "bars"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_bars(symbol: str, df: pd.DataFrame) -> None:
    df[BAR_COLUMNS + [c for c in RAW_COLUMNS if c in df]].to_parquet(_bars_dir() / f"{symbol}.parquet")


def load_bars(symbol: str) -> pd.DataFrame | None:
    f = _bars_dir() / f"{symbol}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def load_all_bars(symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    files = sorted(_bars_dir().glob("*.parquet"))
    for f in files:
        sym = f.stem
        if symbols is None or sym in symbols:
            out[sym] = pd.read_parquet(f)
    return out


def save_exchanges(exchanges: dict[str, str]) -> None:
    """Symbol -> Börse; wird beim Screening gespeichert und vom Backtest wiederverwendet."""
    if exchanges:
        f = data_dir() / "exchanges.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        f.write_text(json.dumps({**old, **exchanges}, indent=0, sort_keys=True))


def load_exchanges() -> dict[str, str]:
    f = data_dir() / "exchanges.json"
    return json.loads(f.read_text()) if f.exists() else {}


def runs_dir() -> Path:
    p = data_dir() / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_run(as_of: date, results: pd.DataFrame, market: dict) -> Path:
    """Speichert einen Screening-Lauf (Tabelle + Marktzustand) für das Dashboard."""
    stem = runs_dir() / f"screen_{as_of.isoformat()}"
    out = results.copy()
    for c in JSON_COLUMNS:
        if c in out:
            out[c] = out[c].map(lambda v: json.dumps(v, default=str))
    out.to_parquet(stem.with_suffix(".parquet"))
    stem.with_suffix(".json").write_text(json.dumps(market, default=str, indent=2))
    return stem.with_suffix(".parquet")


def latest_run() -> tuple[pd.DataFrame, dict] | None:
    files = sorted(runs_dir().glob("screen_*.parquet"))
    if not files:
        return None
    f = files[-1]
    meta = json.loads(f.with_suffix(".json").read_text()) if f.with_suffix(".json").exists() else {}
    df = pd.read_parquet(f)
    for c in JSON_COLUMNS:
        if c in df:
            df[c] = df[c].map(json.loads)
    return df, meta

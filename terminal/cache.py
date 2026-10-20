"""Einziger Schreibzugriff des Terminals: eigener Zwischenspeicher unter data/terminal_cache/ (SPEC §1.2).

Für teure Auswertungen über die ganze Kursablage (Marktbreite, neue Hochs/Tiefs). Der Schlüssel
hängt am Stand der Kursablage, ein neuer Lauf des Kerns macht den Cache also automatisch ungültig.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from canslim.config import data_dir


def cache_dir() -> Path:
    p = data_dir() / "terminal_cache"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def _safe(name: str) -> Path:
    path = (cache_dir() / name).resolve()
    if cache_dir().resolve() not in path.parents:
        raise ValueError(f"Cache-Pfad außerhalb von data/terminal_cache: {name}")
    return path


def read_series(name: str, key: str) -> pd.Series | None:
    meta, data = _safe(f"{name}.json"), _safe(f"{name}.parquet")
    if not meta.exists() or not data.exists():
        return None
    try:
        if json.loads(meta.read_text()).get("key") != key:
            return None
        return pd.read_parquet(data).iloc[:, 0]
    except (OSError, ValueError):
        return None


def write_series(name: str, key: str, s: pd.Series) -> None:
    """Schreibt in den Cache; scheitert das (z. B. Verzeichnis schreibgeschützt), rechnet das Terminal
    beim nächsten Mal einfach neu – der Cache ist nur eine Abkürzung."""
    try:
        s.rename("value").to_frame().to_parquet(_safe(f"{name}.parquet"))
        with open(_safe(f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump({"key": key}, f)
    except OSError:
        pass

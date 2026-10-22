"""Lädt config/params.yaml und Umgebungsvariablen (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = PROJECT_ROOT / "config" / "params.yaml"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv ist optional
        return
    load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Secrets:
    alpaca_key: str | None
    alpaca_secret: str | None
    alpaca_paper: bool
    sec_user_agent: str | None
    anthropic_key: str | None

    @property
    def has_alpaca(self) -> bool:
        return bool(self.alpaca_key and self.alpaca_secret)

    @property
    def has_anthropic(self) -> bool:
        return bool(self.anthropic_key)


def load_secrets() -> Secrets:
    _load_dotenv()
    return Secrets(
        alpaca_key=os.getenv("ALPACA_API_KEY") or None,
        alpaca_secret=os.getenv("ALPACA_SECRET_KEY") or None,
        alpaca_paper=os.getenv("ALPACA_PAPER", "true").lower() != "false",
        sec_user_agent=os.getenv("SEC_USER_AGENT") or None,
        anthropic_key=os.getenv("ANTHROPIC_API_KEY") or None,
    )


def market_today(now: datetime | None = None) -> date:
    """Aktueller Handelstag nach New-York-Zeit. Der Server läuft in UTC; die Läufe nach 20:00 New York
    liegen dort schon am nächsten Kalendertag, date.today() wäre also der falsche Tag."""
    now = now or datetime.now(timezone.utc)
    return now.astimezone(ZoneInfo("America/New_York")).date()


def data_dir() -> Path:
    _load_dotenv()
    p = Path(os.getenv("CANSLIM_DATA_DIR", PROJECT_ROOT / "data"))
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=4)
def load_params(path: str | None = None) -> dict[str, Any]:
    """Gibt das komplette Parameter-Dict zurück: {'canslim_params': ..., 'implementation': ...}."""
    with open(path or DEFAULT_PARAMS, encoding="utf-8") as f:
        return yaml.safe_load(f)


def P(*keys: str, default: Any = None, path: str | None = None) -> Any:
    """Kurzer Zugriff, z. B. P('canslim_params', 'exit_loss', 'max_loss_pct')."""
    node: Any = load_params(path)
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def set_override(assignment: str, path: str | None = None) -> tuple[list[str], Any]:
    """Überschreibt einen Parameter nur für diesen Prozess, z. B. für Backtest-Varianten:
    "implementation.market.ftd_min_gain_pct=1.25". Der Wert wird als YAML gelesen (Zahl, Liste, true …).
    params.yaml selbst bleibt unverändert."""
    key, _, raw = assignment.partition("=")
    keys = [k for k in key.strip().split(".") if k]
    if not keys or not _:
        raise ValueError(f"Erwartet schluessel.pfad=wert, bekommen: {assignment!r}")
    node = load_params(path)
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            raise KeyError(f"Unbekannter Parameterpfad: {key}")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Unbekannter Parameter: {key}")
    value = yaml.safe_load(raw)
    node[keys[-1]] = value
    return keys, value

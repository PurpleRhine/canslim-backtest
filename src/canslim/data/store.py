"""Lokale Ablage: eine Parquet-Datei pro Symbol, Ergebnisse pro Lauf."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd

from canslim.config import data_dir
from canslim.data import BAR_COLUMNS, RAW_COLUMNS

# Spalten mit Listen/Dicts werden als JSON-Text gespeichert (Parquet-kompatibel)
JSON_COLUMNS = ["must_failed", "must_missing", "should_passed", "should_failed", "warnings",
                "fund_metrics", "checks", "llm_review"]


def _bars_dir() -> Path:
    p = data_dir() / "bars"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_bars(symbol: str, df: pd.DataFrame) -> None:
    df[BAR_COLUMNS + [c for c in RAW_COLUMNS if c in df]].to_parquet(_bars_dir() / f"{symbol}.parquet")


def load_bars(symbol: str) -> pd.DataFrame | None:
    f = _bars_dir() / f"{symbol}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def load_all_bars(symbols: list[str] | None = None, columns: list[str] | None = None,
                  dtype: str | None = None) -> dict[str, pd.DataFrame]:
    """columns: nur diese Spalten behalten (fehlende werden ausgelassen); dtype z. B. "float32" (Backtest)."""
    out: dict[str, pd.DataFrame] = {}
    files = sorted(_bars_dir().glob("*.parquet"))
    for f in files:
        sym = f.stem
        if symbols is None or sym in symbols:
            df = pd.read_parquet(f)
            if columns is not None:
                df = df[[c for c in columns if c in df.columns]]
            out[sym] = df.astype(dtype) if dtype else df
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


def save_sic_map(sic_map: dict[str, dict]) -> None:
    """Symbol -> {sic, name, fetched}; SIC-Codes der SEC für die Industriegruppen (screen/groups.py)."""
    f = data_dir() / "sic.json"
    tmp = f.with_name(f"sic.{os.getpid()}.tmp")      # eindeutig: parallele Backtests (run_jobs) kollidieren nicht
    tmp.write_text(json.dumps(sic_map, indent=0, sort_keys=True))
    tmp.replace(f)


def load_sic_map() -> dict[str, dict]:
    f = data_dir() / "sic.json"
    return json.loads(f.read_text()) if f.exists() else {}


def save_market_indexes(frames: dict[str, pd.DataFrame]) -> None:
    """Index-Kurse mit dem Volumen, das die Marktrichtung nutzt (Börsenvolumen, M1) – vom Screen gespeichert,
    damit täglicher Check und Terminal denselben Marktzustand rechnen, ohne alle Aktien zu laden."""
    if not frames:
        return
    rows = [df[["open", "high", "low", "close", "volume"]].assign(symbol=s) for s, df in frames.items()]
    out = pd.concat(rows)
    out.index.name = "timestamp"
    out.to_parquet(data_dir() / "market_indexes.parquet")


def load_market_indexes() -> dict[str, pd.DataFrame]:
    f = data_dir() / "market_indexes.parquet"
    if not f.exists():
        return {}
    df = pd.read_parquet(f)
    return {s: g.drop(columns="symbol") for s, g in df.groupby("symbol")}


def runs_dir() -> Path:
    p = data_dir() / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_run(as_of: date, results: pd.DataFrame, market: dict, groups: pd.DataFrame | None = None,
             group_members: dict[str, str] | None = None) -> Path:
    """Speichert einen Screening-Lauf (Tabelle + Marktzustand, optional Gruppenrangliste und die
    Gruppenzuordnung aller Aktien im Universum – für die Gruppengrenze A6 im täglichen Check)."""
    stem = runs_dir() / f"screen_{as_of.isoformat()}"
    if groups is not None and not groups.empty:
        groups.to_parquet(runs_dir() / f"groups_{as_of.isoformat()}.parquet")
    if group_members:
        (runs_dir() / f"group_members_{as_of.isoformat()}.json").write_text(json.dumps(group_members, sort_keys=True))
    out = results.copy()
    for c in JSON_COLUMNS:
        if c in out:
            out[c] = out[c].map(lambda v: json.dumps(v, default=str))
    out.to_parquet(stem.with_suffix(".parquet"))
    stem.with_suffix(".json").write_text(json.dumps(market, default=str, indent=2))
    return stem.with_suffix(".parquet")


def save_rs(as_of: date, rs: pd.Series) -> None:
    """RS Rating aller Aktien eines Screens (der Screen selbst speichert nur RS >= 80); für WEAK-06 im täglichen Check."""
    rs.dropna().rename("rs_rating").to_frame().to_parquet(runs_dir() / f"rs_{as_of.isoformat()}.parquet")


def load_latest_rs(as_of: date | None = None) -> tuple[date, dict[str, float]] | None:
    files = sorted(f for f in runs_dir().glob("rs_*.parquet")
                   if as_of is None or date.fromisoformat(f.stem[3:]) <= as_of)
    if not files:
        return None
    return date.fromisoformat(files[-1].stem[3:]), pd.read_parquet(files[-1])["rs_rating"].to_dict()


def load_latest_group_members(as_of: date | None = None) -> dict[str, str]:
    files = sorted(f for f in runs_dir().glob("group_members_*.json")
                   if as_of is None or date.fromisoformat(f.stem[14:]) <= as_of)
    return json.loads(files[-1].read_text()) if files else {}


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


def append_llm_usage(as_of: date, usage: dict) -> None:
    """Token und Kosten je Claude-Review (eine JSON-Zeile pro Lauf) für Terminal/Kostenkontrolle."""
    with open(data_dir() / "llm_usage.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"date": as_of.isoformat(), **usage}, default=str) + "\n")


def load_llm_usage() -> list[dict]:
    f = data_dir() / "llm_usage.jsonl"
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


# --------------------------------------------------------------------------- Portfolio-Zustand
def _portfolio_file() -> Path:
    return data_dir() / "portfolio.json"


def load_portfolio():
    """Gespeicherter Zustand der Positionsverwaltung (trading.manager.Portfolio)."""
    from canslim.trading.manager import Portfolio
    from canslim.trading.risk import Position

    f = _portfolio_file()
    if not f.exists():
        return Portfolio()
    raw = json.loads(f.read_text())
    positions = {}
    for sym, p in raw.get("positions", {}).items():
        for k in ("entry_date", "eight_week_hold_until"):
            p[k] = pd.Timestamp(p[k]) if p.get(k) else None
        positions[sym] = Position(**p)
    return Portfolio(positions, raw.get("pending_buys", {}), raw.get("pending_sells", {}), raw.get("exits", {}),
                     raw.get("swap_buys", {}), raw.get("equity_peak"), bool(raw.get("halted", False)),
                     bool(raw.get("halt_saw_weak", False)), raw.get("watch_seen", {}))


def save_portfolio(pf) -> None:
    from dataclasses import asdict

    out = {"positions": {s: asdict(p) for s, p in pf.positions.items()}, "pending_buys": pf.pending_buys,
           "pending_sells": pf.pending_sells, "exits": pf.exits, "swap_buys": pf.swap_buys,
           "equity_peak": pf.equity_peak, "halted": pf.halted, "halt_saw_weak": pf.halt_saw_weak,
           "watch_seen": pf.watch_seen}
    tmp = _portfolio_file().with_suffix(".tmp")
    tmp.write_text(json.dumps(out, default=str, indent=1))
    tmp.replace(_portfolio_file())            # atomar: kein halb geschriebener Zustand


def append_journal(as_of: date, market: dict, events: list[dict]) -> None:
    """Tagesprotokoll der Positionsverwaltung (eine JSON-Zeile pro Lauf)."""
    with open(data_dir() / "journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"date": as_of.isoformat(), "market": market.get("state"), "events": events},
                           default=str) + "\n")

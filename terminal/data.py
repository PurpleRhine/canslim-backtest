"""Alle Lesezugriffe des Terminals (SPEC §3). Nichts hier schreibt – außer cache.py in data/terminal_cache/.

Erlaubte Importe aus canslim (SPEC §1.4 und die dort dokumentierten Ausnahmen):
    canslim.config            P, load_params, data_dir
    canslim.data.store        load_*, runs_dir
    canslim.screen.technicals Indikatoren
    canslim.market.direction  compute_market_timeline
    canslim.data.edgar        facts_to_frame, quarterly_series, annual_series   (F4 Quartale/Jahre)
    canslim.screen.fundamentals yoy_growth                                      (F4, gleiche Regel C-01)
    canslim.data.prices       SyntheticPriceProvider – NUR im Demo-Modus, vorübergehend bis zum Handelsstart
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from canslim.config import data_dir, load_params
from canslim.data import store
from canslim.market.direction import compute_market_timeline
from terminal import analytics as A
from terminal import cache
from terminal.readonly_broker import connect

log = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEXES = ["SPY", "QQQ", "DIA"]
NY = ZoneInfo("America/New_York")
TTL = 300


def is_demo() -> bool:
    return os.environ.get("TERMINAL_DEMO", "") == "1"


def root() -> str:
    return str(data_dir())


# --------------------------------------------------------------------------- Screening-Läufe
def _decode(df: pd.DataFrame) -> pd.DataFrame:
    """JSON-Textspalten (checks, fund_metrics, must_failed …) zurück in Listen/Dicts. Unabhängig vom
    Spaltentyp: neuere pandas-Versionen liefern Text als 'str' statt 'object'."""
    for c in df.columns:
        if len(df) and isinstance(df[c].iloc[0], str) and df[c].iloc[0][:1] in "[{":
            try:
                df[c] = df[c].map(lambda v: json.loads(v) if isinstance(v, str) else v).astype(object)
            except ValueError:
                pass
    return df


def run_files(root_dir: str) -> list[tuple[pd.Timestamp, Path]]:
    d = Path(root_dir) / "runs"
    if not d.exists():
        return []
    out = []
    for f in d.glob("screen_*.parquet"):
        m = re.match(r"screen_(\d{4}-\d{2}-\d{2})", f.stem)
        if m:
            out.append((pd.Timestamp(m.group(1)), f))
    return sorted(out)


@st.cache_data(ttl=TTL, show_spinner=False)
def load_run(path: str) -> tuple[pd.DataFrame, dict]:
    f = Path(path)
    df = _decode(pd.read_parquet(f))
    meta_f = f.with_suffix(".json")
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    return df, meta


def runs(root_dir: str, limit: int = 60) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    return [(d, load_run(str(p))[0]) for d, p in run_files(root_dir)[-limit:]]


def latest_run(root_dir: str) -> tuple[pd.Timestamp, pd.DataFrame, dict] | None:
    files = run_files(root_dir)
    if not files:
        return None
    d, p = files[-1]
    df, meta = load_run(str(p))
    return d, df, meta


def previous_run(root_dir: str) -> tuple[pd.Timestamp, pd.DataFrame] | None:
    files = run_files(root_dir)
    if len(files) < 2:
        return None
    d, p = files[-2]
    return d, load_run(str(p))[0]


# --------------------------------------------------------------------------- Backtests
def backtest_stems(root_dir: str) -> list[str]:
    d = Path(root_dir) / "runs"
    # jeder Lauf mit Trades-Datei, egal wie er heißt (canslim backtest --name …)
    return sorted({f.name[: -len(".trades.parquet")] for f in d.glob("*.trades.parquet")}) if d.exists() else []


@st.cache_data(ttl=TTL, show_spinner=False)
def load_backtest(root_dir: str, stem: str) -> dict:
    d = Path(root_dir) / "runs"
    out: dict = {"stem": stem}
    eq_f, tr_f, st_f = d / f"{stem}.equity.parquet", d / f"{stem}.trades.parquet", d / f"{stem}.stats.json"
    out["equity"] = pd.read_parquet(eq_f).iloc[:, 0] if eq_f.exists() else pd.Series(dtype=float)
    out["trades"] = pd.read_parquet(tr_f) if tr_f.exists() else pd.DataFrame()
    out["stats"] = json.loads(st_f.read_text()) if st_f.exists() else {}
    rep = d / f"{stem}.report.md"                     # Diagnose-Bericht (canslim backtest)
    out["report"] = rep.read_text(encoding="utf-8") if rep.exists() else None
    dg = d / f"{stem}.diagnose.md"                    # Diagnose ohne Verkaufsregeln (canslim report <name>)
    out["diagnose"] = dg.read_text(encoding="utf-8") if dg.exists() else None
    dh = d / f"{stem}.diagnose.html"                  # dieselbe Diagnose als Seite mit Grafiken
    out["diagnose_html"] = dh.read_text(encoding="utf-8") if dh.exists() else None
    return out


def backtest_summary(root_dir: str, stem: str) -> dict:
    """Kennzahlen eines Backtests aus <stem>.summary.json (canslim backtest), leer bei älteren Läufen."""
    f = Path(root_dir) / "runs" / f"{stem}.summary.json"
    try:
        return json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        return {}


def run_spy(root_dir: str, stem: str | None) -> pd.DataFrame | None:
    """SPY passend zur Datenquelle des Laufs: Sharadar-Läufe (meta.data_source = sharadar, z. B. ab 1999)
    lesen SPY aus data/sharadar_cache/bars – die Alpaca-Ablage beginnt erst 2016. Sonst None (= wie bisher)."""
    if not stem or (backtest_summary(root_dir, stem).get("meta") or {}).get("data_source") != "sharadar":
        return None
    f = Path(root_dir) / "sharadar_cache" / "bars" / "SPY.parquet"
    try:
        return pd.read_parquet(f) if f.exists() else None
    except (OSError, ValueError):
        return None


def backtests_by_age(root_dir: str) -> list[str]:
    """Backtest-Namen, neuester zuerst."""
    d = Path(root_dir) / "runs"
    return sorted(backtest_stems(root_dir), key=lambda s: -(d / f"{s}.trades.parquet").stat().st_mtime)


def latest_backtest(root_dir: str) -> dict | None:
    stems = backtest_stems(root_dir)
    if not stems:
        return None
    by_mtime = sorted(stems, key=lambda s: (Path(root_dir) / "runs" / f"{s}.trades.parquet").stat().st_mtime)
    return load_backtest(root_dir, by_mtime[-1])


# --------------------------------------------------------------------------- F7 Watchlist-Historie
SCREEN_READ_COLS = ["date", "symbol", "tier", "timing", "score", "rs_rating", "close", "pivot", "pct_from_pivot",
                    "base_type", "base_weeks", "base_depth_pct", "group", "group_rank", "group_count", "eps_q", "sales_q"]


def screen_stems(root_dir: str) -> list[str]:
    """Backtests mit gespeicherten Screens (<name>.screens.parquet), neuester zuerst."""
    d = Path(root_dir) / "runs"
    if not d.exists():
        return []
    files = sorted(d.glob("*.screens.parquet"), key=lambda f: -f.stat().st_mtime)
    return [f.name[: -len(".screens.parquet")] for f in files]


def _open_close(root_dir: str, symbols) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eröffnung und Schluss als breite Tabellen (float32, nur diese zwei Spalten: wenig RAM auf dem Server)."""
    opens, closes = {}, {}
    if is_demo():
        src = _demo_bars("backtest")
        for s in symbols:
            if s in src:
                opens[s], closes[s] = src[s]["open"], src[s]["close"]
    else:
        d = Path(root_dir) / "bars"
        for s in symbols:
            f = d / f"{s}.parquet"
            if f.exists():
                try:
                    b = pd.read_parquet(f, columns=["open", "close"])
                except (ValueError, OSError, KeyError):
                    continue
                opens[s], closes[s] = b["open"].astype("float32"), b["close"].astype("float32")
    if not closes:
        return pd.DataFrame(), pd.DataFrame()
    return pd.DataFrame(opens).sort_index(), pd.DataFrame(closes).sort_index()


@st.cache_data(ttl=3600, show_spinner="Watchlist-Historie wird geladen …", max_entries=2)
def watchlist_history(root_dir: str, stem: str, mtime: float) -> dict:
    """Alle Watchlist-Zeilen eines Backtests mit Rang, Kursentwicklung danach und Kauf im Lauf.
    mtime: Änderungszeit der Screens-Datei (neuer Lauf -> neu laden)."""
    d = Path(root_dir) / "runs"
    try:
        scr = pd.read_parquet(d / f"{stem}.screens.parquet")
    except (ValueError, OSError):
        return {"rows": pd.DataFrame(), "market": pd.Series(dtype=object)}
    scr = scr[[c for c in SCREEN_READ_COLS if c in scr.columns]]
    w = A.watchlist_ranked(scr)
    if w.empty:
        return {"rows": w, "market": pd.Series(dtype=object)}
    opens, closes = _open_close(root_dir, sorted(set(w["symbol"]) | {"SPY"}))
    w = A.add_forward_returns(w, opens, closes)
    tr_f = d / f"{stem}.trades.parquet"
    w = A.mark_bought(w, pd.read_parquet(tr_f) if tr_f.exists() else None)
    cv_f = d / f"{stem}.curves.parquet"
    market = pd.Series(dtype=object)
    if cv_f.exists():
        try:
            market = pd.read_parquet(cv_f, columns=["market"])["market"].dropna()
        except (ValueError, KeyError, OSError):
            pass
    return {"rows": w, "market": market}


# --------------------------------------------------------------------------- JSON-Dateien des Kerns
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


@st.cache_data(ttl=TTL, show_spinner=False)
def signals(root_dir: str) -> list[dict]:
    return read_jsonl(Path(root_dir) / "signals.jsonl")


@st.cache_data(ttl=TTL, show_spinner=False)
def journal(root_dir: str) -> list[dict]:
    return read_jsonl(Path(root_dir) / "journal.jsonl")


@st.cache_data(ttl=TTL, show_spinner=False)
def portfolio(root_dir: str) -> dict:
    """data/portfolio.json direkt als JSON: store.load_portfolio zieht intern die Handelsmodule nach."""
    f = Path(root_dir) / "portfolio.json"
    try:
        return json.loads(f.read_text()) if f.exists() else {}
    except ValueError:
        return {}


# --------------------------------------------------------------------------- Parameter, Git, Modus
@st.cache_data(ttl=TTL, show_spinner=False)
def params() -> dict:
    return load_params()


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-c", f"safe.directory={PROJECT_ROOT}", *args], cwd=PROJECT_ROOT,
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


@st.cache_data(ttl=TTL, show_spinner=False)
def git_info() -> dict:
    return {"commit": _git("rev-parse", "--short", "HEAD"),
            "params_changed": _git("log", "-1", "--format=%cs", "--", "config/params.yaml")}


def _dotenv() -> dict:
    try:
        from dotenv import dotenv_values
        return dict(dotenv_values(PROJECT_ROOT / ".env"))
    except ImportError:
        return {}


def trading_mode() -> str:
    if is_demo():
        return "demo"
    mode = os.environ.get("CANSLIM_TRADING_MODE") or _dotenv().get("CANSLIM_TRADING_MODE")
    return mode or params().get("implementation", {}).get("trading", {}).get("mode", "signals_only")


def _parse_timer(path: Path) -> tuple[list[int], int, int] | None:
    """OnCalendar=Mon,Thu *-*-* 20:10:00 America/New_York -> (Wochentage, Stunde, Minute)."""
    if not path.exists():
        return None
    m = re.search(r"^OnCalendar=(\S+)\s+\S+\s+(\d{1,2}):(\d{2})", path.read_text(), re.M)
    if not m:
        return None
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    days: list[int] = []
    for part in m.group(1).split(","):
        if ".." in part:
            a, b = part.split("..")
            days += list(range(names.index(a), names.index(b) + 1))
        elif part in names:
            days.append(names.index(part))
    return days, int(m.group(2)), int(m.group(3))


def next_run(unit: str, now: datetime | None = None) -> datetime | None:
    spec = _parse_timer(PROJECT_ROOT / "deploy" / f"{unit}.timer")
    if not spec:
        return None
    days, hh, mm = spec
    now = (now or datetime.now(NY)).astimezone(NY)
    for i in range(8):
        d = (now + timedelta(days=i)).replace(hour=hh, minute=mm, second=0, microsecond=0)
        if d.weekday() in days and d > now:
            return d
    return None


# --------------------------------------------------------------------------- Kurse
@st.cache_data(ttl=3600, show_spinner=False)
def _demo_bars(kind: str) -> dict[str, pd.DataFrame]:
    # VORÜBERGEHEND (SPEC §1.4, Ausnahme bis zum Handelsstart): synthetische Kurse nur im Demo-Modus.
    # Gleiche Parameter wie `canslim screen --demo` (600 Tage) bzw. `canslim backtest --demo` (900 Tage).
    from canslim.data.prices import SyntheticPriceProvider

    return SyntheticPriceProvider(n_symbols=60, days=900 if kind == "backtest" else 600).get_bars()


@st.cache_data(ttl=TTL, show_spinner=False)
def bars(root_dir: str, symbol: str, kind: str = "screen") -> pd.DataFrame | None:
    if is_demo():
        return _demo_bars(kind).get(symbol)
    return store.load_bars(symbol)


def bars_many(root_dir: str, symbols, kind: str = "screen") -> dict[str, pd.DataFrame]:
    out = {}
    for s in symbols:
        b = bars(root_dir, s, kind)
        if b is not None and len(b):
            out[s] = b
    return out


def index_bars(root_dir: str, kind: str = "screen") -> dict[str, pd.DataFrame]:
    return bars_many(root_dir, INDEXES, kind)


def _saved_market_indexes(root_dir: str, kind: str) -> dict[str, pd.DataFrame]:
    if kind != "screen" or is_demo():
        return {}
    try:
        return store.load_market_indexes()
    except (OSError, ValueError):
        return {}


@st.cache_data(ttl=TTL, show_spinner=False)
def direction_bars(root_dir: str, kind: str = "screen") -> dict[str, pd.DataFrame]:
    """Indizes der Marktrichtung (M2: implementation.market.direction_indexes), live mit dem Börsenvolumen
    (NYSE/Nasdaq), das der letzte Screen gespeichert hat (M1) – derselbe Marktzustand wie im Kern."""
    names = params().get("implementation", {}).get("market", {}).get("direction_indexes", INDEXES)
    saved = _saved_market_indexes(root_dir, kind)
    src = saved or index_bars(root_dir, kind)
    return {s: src[s] for s in names if s in src}


def volume_source(root_dir: str, kind: str = "screen") -> str:
    return ("Börsenvolumen NYSE / Nasdaq (letzter Screen)" if _saved_market_indexes(root_dir, kind)
            else "ETF-Volumen (kein Screen mit Börsenvolumen)")


@st.cache_data(ttl=TTL, show_spinner=False)
def market(root_dir: str, kind: str = "screen"):
    """Marktzustand-Historie (compute_market_timeline auf den Indizes der Marktrichtung, siehe direction_bars)."""
    idx = direction_bars(root_dir, kind)
    if not idx:
        return None
    return compute_market_timeline(idx)


def _bars_key(root_dir: str) -> tuple[str, list[Path]]:
    files = sorted((Path(root_dir) / "bars").glob("*.parquet")) if not is_demo() else []
    mt = max((f.stat().st_mtime for f in files), default=0)
    return f"{'demo' if is_demo() else 'live'}:{len(files)}:{mt:.0f}", files


@st.cache_data(ttl=3600, show_spinner=False)
def universe_breadth(root_dir: str) -> dict:
    """Marktbreite und neue Hochs/Tiefs über die ganze Kursablage (teuer -> data/terminal_cache)."""
    key, files = _bars_key(root_dir)
    breadth = cache.read_series("breadth", key)
    nhl = cache.read_series("highs_lows", key)
    if breadth is None or nhl is None:
        if is_demo():
            allb = {s: b for s, b in _demo_bars("screen").items() if s not in INDEXES}
        else:
            allb = {f.stem: pd.read_parquet(f) for f in files if f.stem not in INDEXES}
        if not allb:
            return {"breadth": pd.Series(dtype=float), "new_highs": np.nan, "new_lows": np.nan, "n": 0}
        breadth = A.breadth_series(allb)
        nh, nl = A.highs_lows(allb)
        nhl = pd.Series({"new_highs": nh, "new_lows": nl, "n": float(len(allb))})
        cache.write_series("breadth", key, breadth)
        cache.write_series("highs_lows", key, nhl)
    return {"breadth": breadth, "new_highs": nhl.get("new_highs"), "new_lows": nhl.get("new_lows"),
            "n": int(nhl.get("n", 0))}


# --------------------------------------------------------------------------- Alpaca (nur lesend)
@st.cache_data(ttl=TTL, show_spinner=False)
def alpaca_snapshot() -> dict | None:
    """Konto, Positionen, offene Orders, Portfolio-Historie, Fills. None = nicht verbunden."""
    if is_demo():
        return None
    client = connect()
    if client is None:
        return None
    try:
        snap = {"paper": client.paper, "account": client.get_account(),
                "positions": client.get_all_positions(), "open_orders": client.get_orders("open"),
                "closed_orders": client.get_orders("closed", limit=500)}
    except Exception as e:  # noqa: BLE001
        log.warning("Alpaca-Abfrage fehlgeschlagen: %s", e)
        return None
    for key, fn in (("history", client.get_portfolio_history), ("fills", client.get_activities)):
        try:
            snap[key] = fn()
        except Exception as e:  # noqa: BLE001 – einzelne Teile dürfen fehlen
            log.warning("Alpaca %s fehlt: %s", key, e)
            snap[key] = None
    return snap


def history_series(hist: dict | None) -> pd.Series:
    if not hist or not hist.get("timestamp"):
        return pd.Series(dtype=float)
    idx = pd.to_datetime(hist["timestamp"], unit="s", utc=True).tz_convert(NY).tz_localize(None).normalize()
    s = pd.Series(hist["equity"], index=idx, dtype=float)
    return s[s > 0]


def open_stops(orders: list[dict] | None) -> dict[str, float]:
    out = {}
    for o in orders or []:
        if o.get("side") == "sell" and o.get("type") in ("stop", "stop_limit") and o.get("stop_price"):
            out[o["symbol"]] = float(o["stop_price"])
    return out


# --------------------------------------------------------------------------- Trades (Journal)
@st.cache_data(ttl=TTL, show_spinner=False)
def trades(root_dir: str, source: str, stem: str | None = None) -> pd.DataFrame:
    """source: live | paper | backtest | signal -> angereicherte Trade-Tabelle (analytics.enrich_trades).
    stem: bestimmter Backtest (sonst der neueste)."""
    P = params()
    kind = "screen"
    if source == "backtest":
        bt = load_backtest(root_dir, stem) if stem else latest_backtest(root_dir)
        t = A.round_trips_from_backtest(bt["trades"]) if bt else A.round_trips_from_backtest(None)
        kind = "backtest"
    elif source == "signal":
        sig = signals(root_dir)
        syms = {s.get("symbol") for s in sig if s.get("symbol")}
        t = A.round_trips_from_signals(sig, bars_many(root_dir, syms))
    else:
        snap = alpaca_snapshot()
        if not snap or (source == "paper") != snap["paper"]:
            return A.enrich_trades(A.round_trips_from_backtest(None), {}, [], None, P)
        fills = A.fills_from_activities(snap.get("fills") or [])
        t = A.round_trips_from_fills(fills, source=source)
        t = A.exit_reasons_from_orders(t, snap.get("closed_orders"), journal(root_dir))
    if t.empty:
        return A.enrich_trades(t, {}, [], None, P)
    b = bars_many(root_dir, set(t["symbol"]), kind)
    tl = market(root_dir, kind)
    return A.enrich_trades(t, b, runs(root_dir), tl.states if tl is not None else None, P)


def available_sources(root_dir: str) -> list[str]:
    out = []
    snap = alpaca_snapshot()
    if snap:
        out.append("paper" if snap["paper"] else "live")
    if latest_backtest(root_dir):
        out.append("backtest")
    if signals(root_dir):
        out.append("signal")
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def load_exchanges_safe(root_dir: str) -> dict[str, str]:
    """Symbol -> Börse aus data/exchanges.json (leer, wenn nicht vorhanden)."""
    try:
        return store.load_exchanges()
    except (OSError, ValueError):
        return {}


def llm_usage_safe(root_dir: str) -> list[dict]:
    """Claude-Token/Kosten je Lauf aus data/llm_usage.jsonl (leer, wenn nicht vorhanden)."""
    try:
        return store.load_llm_usage()
    except (OSError, ValueError):
        return []


def load_sic_safe(root_dir: str) -> dict[str, dict]:
    """Symbol -> {sic, name} aus data/sic.json (leer, wenn nicht vorhanden)."""
    try:
        return store.load_sic_map()
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------- Regeltexte, SEC
@st.cache_data(ttl=3600, show_spinner=False)
def rule_texts() -> dict[str, str]:
    """Regel-ID -> Regeltext aus docs/CANSLIM_Regelwerk.md (für Tooltips)."""
    f = PROJECT_ROOT / "docs" / "CANSLIM_Regelwerk.md"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"[A-Z]+-\d+", cells[0]):
            text = cells[2] if cells[1] in ("MUST", "SHOULD", "HINT", "AVOID", "⚠ VAGE") else f"{cells[1]}: {cells[2]}"
            out[cells[0]] = re.sub(r"\*\*|`", "", text)
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def company(root_dir: str, symbol: str) -> dict:
    """Name und CIK aus dem SEC-Zwischenspeicher (data/edgar/company_tickers.json)."""
    f = Path(root_dir) / "edgar" / "company_tickers.json"
    if not f.exists():
        return {}
    try:
        for v in json.loads(f.read_text()).values():
            if v.get("ticker", "").upper() == symbol.upper().replace(".", "-"):
                return {"name": v.get("title"), "cik": int(v["cik_str"])}
    except (ValueError, KeyError):
        pass
    return {}


@st.cache_data(ttl=3600, show_spinner=False)
def fundamentals_history(root_dir: str, symbol: str) -> dict | None:
    """Quartalswachstum EPS/Umsatz (8 Quartale) und Jahres-EPS aus data/edgar/facts_<CIK>.json(.gz).
    Nur lesend; nutzt die reinen Funktionen des Kerns (SPEC §1.4, dokumentierte Ausnahme)."""
    from canslim.data.edgar import annual_series, facts_to_frame, quarterly_series
    from canslim.screen.fundamentals import yoy_growth

    cik = company(root_dir, symbol).get("cik")
    if not cik:
        return None
    gz, plain = Path(root_dir) / "edgar" / f"facts_{cik}.json.gz", Path(root_dir) / "edgar" / f"facts_{cik}.json"
    try:                                     # der Kern legt die Dateien gzip-komprimiert ab (ältere: unkomprimiert)
        if gz.exists():
            raw = gzip.decompress(gz.read_bytes())
        elif plain.exists():
            raw = plain.read_text()
        else:
            return None
        frame = facts_to_frame(json.loads(raw))
    except (ValueError, OSError):
        return None
    if frame.empty:
        return None
    eps_q = quarterly_series(frame, "eps_diluted")
    rev_q = quarterly_series(frame, "revenue")
    eps_y = annual_series(frame, "eps_diluted")
    return {"eps_growth": yoy_growth(eps_q["value"]).iloc[-8:] if len(eps_q) else pd.Series(dtype=float),
            "rev_growth": yoy_growth(rev_q["value"]).iloc[-8:] if len(rev_q) else pd.Series(dtype=float),
            "eps_annual": eps_y["value"].iloc[-4:] if len(eps_y) else pd.Series(dtype=float),
            "derived_q4": bool(eps_q["derived"].iloc[-8:].any()) if len(eps_q) else False}


# --------------------------------------------------------------------------- Laufprotokoll (F6)
def systemd_runs(days: int = 14) -> list[dict] | None:
    """Läufe aus dem systemd-Journal (lesend). None, wenn journalctl nicht verfügbar/erlaubt ist."""
    try:
        r = subprocess.run(["journalctl", "-u", "canslim-screen", "-u", "canslim-daily", "-o", "json",
                            "--since", f"-{days}d", "--no-pager"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    runs_: dict[tuple, dict] = {}
    for line in r.stdout.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        unit = (e.get("_SYSTEMD_UNIT") or e.get("UNIT") or "").replace(".service", "")
        msg = str(e.get("MESSAGE", ""))
        ts = datetime.fromtimestamp(int(e.get("__REALTIME_TIMESTAMP", 0)) / 1e6, tz=NY)
        job = "screen" if "screen" in unit else "daily" if "daily" in unit else None
        if job is None:
            continue
        if msg.startswith("Starting"):
            runs_[(job, ts)] = {"job": job, "start": ts, "status": "LÄUFT", "end": None, "msg": ""}
        elif msg.startswith(("Finished", "Failed")) or "Failed with result" in msg:
            open_ = [k for k, v in runs_.items() if k[0] == job and v["end"] is None]
            if open_:
                v = runs_[open_[-1]]
                v["end"] = ts
                v["status"] = "OK" if msg.startswith("Finished") else "FEHLER"
        elif "Kurse:" in msg or "Universum" in msg or "Traceback" in msg:
            open_ = [k for k, v in runs_.items() if k[0] == job and v["end"] is None]
            if open_:
                runs_[open_[-1]]["msg"] = msg.split(": ", 1)[-1][:90]
    return sorted(runs_.values(), key=lambda v: v["start"], reverse=True)

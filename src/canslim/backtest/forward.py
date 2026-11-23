"""Analyse-Dateien zu `canslim report <name>` (BACKLOG C4, Grundlage für die Gewinner-Analyse A2 und B1).

    <name>.forward.analysis.parquet  jede Zeile der Backtest-Screens (alle Merkmal-Spalten unverändert) plus die
                                     Rendite 21/63/126 Handelstage danach, gemessen ab dem Schluss am Screen-Tag
                                     (ret_<h>, in %), und SPY im selben Fenster (spy_ret_<h>).
    <name>.market.analysis.parquet   je Handelstag des Laufs: SPY-Schluss, 200-Tage-Linie, deren Steigung über
                                     20 Tage (%), Abstand zum 52-Wochen-Hoch (%, <= 0) und Marktzustand (M).

Handelstage zählen im SPY-Kalender, damit Aktie und SPY genau dasselbe Fenster haben. Fehlt der Kurs am Screen-Tag
oder am Zieltag (Datenende, Lücke, Symbol ohne Kurse), bleibt der Wert NaN – es wird nichts geschätzt.
Die Merkmale kommen 1:1 aus den Screens (Stand am Screen-Tag); nur die ret-Spalten blicken in die Zukunft.
Reine Auswertung, keine Regel wird geändert, keine Claude-API.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from canslim.config import data_dir

FORWARD_HORIZONS = (21, 63, 126)    # Handelstage ≈ 1, 3, 6 Monate
SMA_DAYS = 200
SLOPE_DAYS = 20
HIGH_DAYS = 252                     # 52 Wochen


def _closes(symbol: str, bars_dir: Path | None = None) -> pd.Series | None:
    f = (bars_dir or data_dir() / "bars") / f"{symbol}.parquet"
    if not f.exists():
        return None
    s = pd.read_parquet(f, columns=["close"])["close"].astype("float64").sort_index()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None) if getattr(s.index, "tz", None) else pd.DatetimeIndex(s.index)
    return s[~s.index.duplicated(keep="last")]


def _window_returns(close: pd.Series, start: np.ndarray, targets: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Rendite in % von close[start] bis close[target] je Horizont; fehlender Kurs (oder NaT) -> NaN."""
    c0 = close.reindex(pd.DatetimeIndex(start)).to_numpy()
    out = {}
    for h, t in targets.items():
        c1 = close.reindex(pd.DatetimeIndex(t)).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (c1 / c0 - 1) * 100
        out[h] = np.where(np.isfinite(r) & (c0 > 0), r, np.nan)
    return out


def _targets(calendar: pd.DatetimeIndex, dates: np.ndarray, horizons=FORWARD_HORIZONS) -> dict[int, np.ndarray]:
    """Zieldatum h Handelstage nach dem Screen-Tag im Kalender; Screen-Tag nicht im Kalender oder zu spät -> NaT."""
    d = pd.DatetimeIndex(dates)
    pos = calendar.get_indexer(d)
    out = {}
    for h in horizons:
        j = pos + h
        ok = (pos >= 0) & (j < len(calendar))
        t = np.full(len(d), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        t[ok] = calendar.to_numpy()[j[ok]]
        out[h] = t
    return out


def forward_analysis(screens: pd.DataFrame, horizons=FORWARD_HORIZONS, bars_dir: Path | None = None) -> pd.DataFrame:
    """Screens + ret_<h> und spy_ret_<h>. Je Symbol wird die Kursdatei genau einmal gelesen.
    bars_dir: Kursablage des Laufs (Standard data/bars)."""
    out = screens.reset_index(drop=True).copy()
    dates = pd.to_datetime(out["date"]).to_numpy(dtype="datetime64[ns]")
    ret = {h: np.full(len(out), np.nan) for h in horizons}
    spy = _closes("SPY", bars_dir)
    if spy is not None:
        spy_t = _targets(spy.index, dates, horizons)
        r = _window_returns(spy, dates, spy_t)
        for h in horizons:
            out[f"spy_ret_{h}"] = r[h]
    else:
        for h in horizons:
            out[f"spy_ret_{h}"] = np.nan
    for sym, rows in out.groupby("symbol", sort=False).groups.items():
        close = _closes(str(sym), bars_dir)
        if close is None or close.empty:
            continue
        pos = np.asarray(rows)
        d = dates[pos]
        # Kalender: SPY (gleiches Fenster wie spy_ret); ohne SPY die eigenen Handelstage der Aktie
        t = {h: v[pos] for h, v in spy_t.items()} if spy is not None else _targets(close.index, d, horizons)
        r = _window_returns(close, d, t)
        for h in horizons:
            ret[h][pos] = r[h]
    for h in horizons:
        out[f"ret_{h}"] = ret[h]
    return out[list(screens.columns) + [f"{p}_{h}" for p in ("ret", "spy_ret") for h in horizons]]


def _is_sharadar(name: str) -> bool:
    from canslim.data.sharadar_cache import run_meta

    return run_meta(name).get("data_source") == "sharadar"


def _run_bars_dir(name: str) -> Path:
    from canslim.data.sharadar_cache import bars_dir_for_run, run_meta

    return bars_dir_for_run(run_meta(name))


def _run_period(name: str, screens: pd.DataFrame | None) -> tuple[pd.Timestamp | None, pd.Timestamp | None, pd.Series]:
    """Zeitraum des Laufs (Equity-Kurve, sonst Screens) und Marktzustand je Tag aus curves.parquet."""
    cv_f = data_dir() / "runs" / f"{name}.curves.parquet"
    curves = pd.read_parquet(cv_f) if cv_f.exists() else pd.DataFrame()
    if len(curves):
        idx = pd.DatetimeIndex(curves.index)
        market = curves["market"] if "market" in curves else pd.Series(dtype=object)
        return idx.min(), idx.max(), market
    if screens is not None and len(screens):
        d = pd.to_datetime(screens["date"])
        return d.min(), d.max(), pd.Series(dtype=object)
    return None, None, pd.Series(dtype=object)


def _timeline_states(bars_dir: Path | None = None) -> pd.Series:
    """Ersatz, wenn curves.parquet keinen Marktzustand hat: Marktrichtung aus market_indexes.parquet bzw. den
    Index-Kursen der Ablage (mit ETF-Volumen) – kann vom Zustand im Lauf abweichen. Mit bars_dir (Sharadar-Lauf)
    nur die Index-Kurse dieser Ablage (market_indexes.parquet stammt aus dem Live-Screen mit Alpaca-Daten)."""
    from canslim.config import P
    from canslim.data.store import load_market_indexes
    from canslim.market.direction import compute_market_timeline

    idx = {} if bars_dir is not None else load_market_indexes()
    if not idx:
        d = bars_dir or data_dir() / "bars"
        syms = P("implementation", "market", "direction_indexes", default=["SPY", "QQQ"]) or ["SPY", "QQQ"]
        idx = {s: pd.read_parquet(d / f"{s}.parquet") for s in syms if (d / f"{s}.parquet").exists()}
    if not idx:
        return pd.Series(dtype=object)
    return compute_market_timeline(idx).states


def market_analysis(name: str, screens: pd.DataFrame | None = None) -> pd.DataFrame:
    """Eine Zeile je SPY-Handelstag im Zeitraum des Laufs (SPY aus der Kursablage des Laufs)."""
    cols = ["date", "spy_close", "spy_sma200", "spy_sma200_slope_20_pct", "spy_pct_from_52w_high", "market"]
    bars_dir = _run_bars_dir(name)
    spy = _closes("SPY", bars_dir)
    start, end, market = _run_period(name, screens)
    if spy is None or start is None:
        return pd.DataFrame(columns=cols)
    # Kennzahlen über die ganze Historie (Vorlauf vor dem Start zählt mit), danach auf den Lauf schneiden
    sma = spy.rolling(SMA_DAYS, min_periods=SMA_DAYS).mean()
    df = pd.DataFrame({
        "spy_close": spy, "spy_sma200": sma,
        "spy_sma200_slope_20_pct": (sma / sma.shift(SLOPE_DAYS) - 1) * 100,
        "spy_pct_from_52w_high": (spy / spy.rolling(HIGH_DAYS, min_periods=HIGH_DAYS).max() - 1) * 100,
    }).loc[start:end]
    if not len(market.dropna()):
        market = _timeline_states(bars_dir if _is_sharadar(name) else None)
    m = market.copy()
    m.index = pd.DatetimeIndex(m.index)
    m = m[~m.index.duplicated(keep="last")].dropna()
    # Zustand am Tag (bzw. letzter bekannter Zustand davor, nie danach)
    df["market"] = m.reindex(df.index, method="ffill") if len(m) else None
    df.index.name = "date"
    return df.reset_index()[cols]


def save_analysis(name: str) -> list[Path]:
    """Schreibt beide Analyse-Dateien; ohne <name>.screens.parquet wird nichts geschrieben (kein Abbruch)."""
    runs = data_dir() / "runs"
    scr_f = runs / f"{name}.screens.parquet"
    if not scr_f.exists():
        return []
    screens = pd.read_parquet(scr_f)
    out = [runs / f"{name}.forward.analysis.parquet", runs / f"{name}.market.analysis.parquet"]
    forward_analysis(screens, bars_dir=_run_bars_dir(name)).to_parquet(out[0])
    market_analysis(name, screens).to_parquet(out[1])
    return out

"""L – technische Kennzahlen: gleitende Durchschnitte, Volumen-Durchschnitt, 52W-Hoch, RS.

Alle Indikatoren sind kausal (rollierend über Vergangenheit) und können deshalb einmal
vorberechnet und im Backtest per Datum geschnitten werden.

RS Rating: Das Buch definiert es als 12-Monats-Kursperformance vs. alle Aktien, Perzentil 1-99
(Regelwerk §9). Die Quartalsgewichtung (40/20/20/20) ist eine verbreitete Annäherung an IBD und
eine Implementierungsentscheidung (config: implementation.technicals.rs_weights).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from canslim.config import P


def add_indicators(bars: pd.DataFrame, avg_vol_days: int | None = None) -> pd.DataFrame:
    avg_vol_days = avg_vol_days or P("implementation", "technicals", "avg_volume_days", default=50)
    df = bars.copy()
    c = df["close"]
    df["sma50"] = c.rolling(50, min_periods=50).mean()
    df["sma200"] = c.rolling(200, min_periods=200).mean()
    df["sma200_slope_20d"] = df["sma200"] - df["sma200"].shift(20)
    df["avg_vol"] = df["volume"].rolling(avg_vol_days, min_periods=avg_vol_days).mean().shift(1)
    df["vol_pct_vs_avg"] = (df["volume"] / df["avg_vol"] - 1) * 100
    df["dollar_vol_avg"] = (c * df["volume"]).rolling(50, min_periods=50).mean()
    # Für Preis- und Stückzahl-Filter: damals gehandelte Werte (siehe canslim.data.RAW_COLUMNS)
    df["price_raw"] = df["close_raw"] if "close_raw" in df else c
    vol_raw = df["volume_raw"] if "volume_raw" in df else df["volume"]
    df["avg_vol_shares"] = vol_raw.rolling(avg_vol_days, min_periods=avg_vol_days).mean().shift(1)
    df["high_52w"] = df["high"].rolling(252, min_periods=120).max()
    df["pct_off_high"] = (c / df["high_52w"] - 1) * 100
    df["daily_pct"] = c.pct_change() * 100
    return df


def weekly(bars: pd.DataFrame) -> pd.DataFrame:
    """Wochenbalken (Freitag). Die laufende Woche bleibt drin – sie ist zum Stichtag bekannt."""
    w = bars.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                    "volume": "sum"}).dropna(subset=["close"])
    w["sma10w"] = w["close"].rolling(10, min_periods=10).mean()
    w["avg_vol10w"] = w["volume"].rolling(10, min_periods=10).mean()
    return w


def rs_raw(close: pd.Series, weights: list[float] | None = None) -> pd.Series:
    weights = weights or P("implementation", "technicals", "rs_weights", default=[0.4, 0.2, 0.2, 0.2])
    r = sum(w * (close / close.shift(63 * (i + 1)) - 1) for i, w in enumerate(weights))
    return r


def rs_ratings(closes: pd.DataFrame) -> pd.DataFrame:
    """closes: Spalten = Symbole, Index = Datum. Rückgabe: RS Rating 1-99 je Tag (Perzentil im Querschnitt)."""
    raw = closes.apply(rs_raw)
    pct = raw.rank(axis=1, pct=True)
    return np.clip(np.ceil(pct * 99), 1, 99)


def rs_line(close: pd.Series, index_close: pd.Series) -> pd.DataFrame:
    """RS-Linie = Aktie / Index; Flag, ob sie auf einem 52-Wochen-Hoch steht."""
    line = (close / index_close.reindex(close.index).ffill())
    hi = line.rolling(252, min_periods=120).max()
    return pd.DataFrame({"rs_line": line, "rs_line_new_high": line >= hi * 0.999,
                         "rs_line_slope_126d": line / line.shift(126) - 1})

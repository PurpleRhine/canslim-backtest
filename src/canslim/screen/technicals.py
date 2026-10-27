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


WEEK_COLS = ["open", "high", "low", "close", "volume"]


def week_label(d: pd.Timestamp) -> pd.Timestamp:
    """Freitag der Woche (W-FRI) eines Tages – so beschriftet resample("W-FRI") die Woche."""
    day = np.datetime64(d, "D")
    wd = (day.astype("int64") + 3) % 7                  # 1970-01-01 war ein Donnerstag (Mo = 0)
    return pd.Timestamp(day + np.timedelta64(int((4 - wd) % 7), "D"))


def _kahan_sum(x: np.ndarray):
    """Summe wie pandas' resample().sum(): Kahan-Summation im Datentyp der Spalte (bitgleich)."""
    t = x.dtype.type
    total, comp = t(0), t(0)
    for v in x:
        y = t(v - comp)
        s = t(total + y)
        comp = t((s - total) - y)
        total = s
    return total


def weekly_upto(wk_full: pd.DataFrame, daily_upto: pd.DataFrame) -> pd.DataFrame:
    """Wie weekly(daily_upto), aber aus den einmal vorberechneten Wochen wk_full = weekly(ganze Historie):
    abgeschlossene Wochen werden übernommen, die laufende Woche nur aus den Tagen bis zum Stichtag gebildet
    (kein Blick in die Zukunft). Viel schneller als ein resample je Stichtag."""
    if daily_upto.empty:
        return wk_full.iloc[:0]
    label = week_label(daily_upto.index[-1])
    done = wk_full.iloc[: int(wk_full.index.searchsorted(label, side="left"))]
    cur = daily_upto.iloc[int(daily_upto.index.searchsorted(label - pd.Timedelta(days=6), side="left")):]
    if cur.empty:
        return done
    o, h, l, c, v = (cur[k].to_numpy() for k in WEEK_COLS)
    closes = np.append(done["close"].to_numpy(dtype=float)[-9:], float(c[-1]))      # Mittel in float64 wie rolling()
    vsum = float(_kahan_sum(v))
    vols = np.append(done["volume"].to_numpy(dtype=float)[-9:], vsum)
    last = {"open": o[0], "high": h.max(), "low": l.min(), "close": c[-1], "volume": vsum,
            "sma10w": closes.mean() if len(closes) >= 10 else np.nan,
            "avg_vol10w": vols.mean() if len(vols) >= 10 else np.nan}
    # direkt aus Arrays (pd.concat kostete ~5 ms je Aufruf); Spaltentypen wie in wk_full
    cols = {k: np.append(done[k].to_numpy(), np.asarray(last[k], dtype=done[k].dtype)) for k in done.columns}
    return pd.DataFrame(cols, index=done.index.append(pd.DatetimeIndex([label])))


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

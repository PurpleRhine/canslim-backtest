"""Prüft, was in einer Alpaca-Tageskerze steckt: `canslim check-bars`.

Die Regeln im Buch beziehen sich auf die reguläre Sitzung (9:30-16:00 New York): Distribution Days
und Breakouts auf deren Volumen, Pivot und Stops auf deren Hoch/Tief. Enthält der Alpaca-Tagesbalken
auch Vor- und Nachbörse, wären Volumen, Hoch und Tief verfälscht. Verglichen wird deshalb der
Tagesbalken (unbereinigt) mit denselben Tagen, zusammengesetzt aus Minutenbalken:
    rth = 9:30-16:00 inkl. der Minute 16:00 (Schlussauktion), ext = 4:00-20:00 (inkl. Vor-/Nachbörse).
Dazu die Volumenanteile von Vorbörse (pre) und Nachbörse (post) am Tagesvolumen.

Ergebnis des ersten Laufs (10/2026, SIP): Preise = reguläre Sitzung, Volumen = ganzer Tag inkl.
Vor- und Nachbörse (siehe Regelwerk §12).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from canslim.config import market_today
from canslim.data.prices import _bars_end

NY = "America/New_York"


def aggregate_minutes(minutes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """minutes: Spalten t (UTC-Zeitstempel), o, h, l, c, v. Rückgabe {'rth': ..., 'ext': ...} je Handelstag."""
    m = minutes.copy()
    m["ts"] = pd.to_datetime(m["t"], utc=True).dt.tz_convert(NY)
    m["day"] = m["ts"].dt.tz_localize(None).dt.normalize()
    tod = m["ts"].dt.hour * 60 + m["ts"].dt.minute
    out = {}
    segments = (("rth", (tod >= 9 * 60 + 30) & (tod <= 16 * 60)), ("ext", tod >= 0),
                ("pre", tod < 9 * 60 + 30), ("post", tod > 16 * 60))
    for name, mask in segments:
        g = m[mask].sort_values("ts").groupby("day")
        out[name] = pd.DataFrame({"open": g["o"].first(), "high": g["h"].max(), "low": g["l"].min(),
                                  "close": g["c"].last(), "volume": g["v"].sum()})
    return out


def compare(daily: pd.DataFrame, agg: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Abweichung des Tagesbalkens von rth bzw. ext in % (Preise) und % (Volumen)."""
    rows = []
    for day, d in daily.iterrows():
        row = {"day": day.date().isoformat(), "volume_daily": int(d["volume"])}
        for name in ("pre", "post"):
            seg = agg.get(name)
            vol = float(seg.loc[day, "volume"]) if seg is not None and day in seg.index else 0.0
            row[f"{name}_share_%"] = round(vol / d["volume"] * 100, 2)
        for name in ("rth", "ext"):
            a = agg.get(name)
            if a is None or day not in a.index:
                continue
            x = a.loc[day]
            for col in ("open", "high", "low", "close"):
                row[f"{col}_vs_{name}_%"] = round((d[col] / x[col] - 1) * 100, 3)
            row[f"volume_vs_{name}_%"] = round((d["volume"] / x["volume"] - 1) * 100, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def check_bars(api_key: str, secret_key: str, symbols: list[str], days: int = 5, feed: str = "sip") -> dict:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = StockHistoricalDataClient(api_key, secret_key, raw_data=True)
    today = market_today()
    end = _bars_end(today)
    start = datetime.combine(today - timedelta(days=days + 4), datetime.min.time())
    fd = DataFeed.SIP if feed == "sip" else DataFeed.IEX

    def get(tf):
        return client.get_stock_bars(StockBarsRequest(symbol_or_symbols=symbols, timeframe=tf, start=start,
                                                      end=end, adjustment=Adjustment.RAW, feed=fd))

    daily_raw, minute_raw = get(TimeFrame.Day), get(TimeFrame.Minute)
    out = {}
    for s in symbols:
        d = pd.DataFrame(daily_raw.get(s, []))
        m = pd.DataFrame(minute_raw.get(s, []))
        if d.empty or m.empty:
            out[s] = pd.DataFrame()
            continue
        d.index = pd.to_datetime(d["t"], utc=True).dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
        d = d.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        out[s] = compare(d.tail(days), aggregate_minutes(m))
    return out

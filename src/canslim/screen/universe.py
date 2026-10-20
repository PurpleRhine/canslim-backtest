"""Stufe 1 – Universum: billige, illiquide und exotische Titel raus (Regelwerk §1 universe, R1, R10)."""

from __future__ import annotations

import pandas as pd

from canslim.config import P


def universe_filter(ind: pd.DataFrame, exchange: str | None = None) -> dict:
    """ind = Indikator-DataFrame einer Aktie, bereits auf den Stichtag geschnitten.

    Gibt {'pass': bool, 'reasons': [...]} zurück.
    """
    u = P("canslim_params", "universe", default={})
    impl = P("implementation", "universe", default={})
    reasons = []
    if len(ind) < 200:
        return {"pass": False, "reasons": ["zu wenig Historie (<200 Tage)"]}
    last = ind.iloc[-1]
    min_price = impl.get("min_price_usd")  # Implementierungsentscheidung: ein Wert für alle Börsen
    if min_price is None:                  # sonst Buchwerte je Börse
        min_price = u.get("min_price_nyse", 20) if (exchange or "").upper() == "NYSE" else u.get("min_price_nasdaq", 15)
    price = last["price_raw"] if "price_raw" in last else last["close"]
    if price < min_price:
        reasons.append(f"Preis < ${min_price}")
    if price > u.get("max_price", 300) * 3:  # max_price ist nur Richtwert
        reasons.append("Preis extrem hoch")
    shares = last["avg_vol_shares"] if "avg_vol_shares" in last else last["avg_vol"]
    if pd.isna(shares) or shares < impl.get("min_avg_volume_shares", 300_000):
        reasons.append("Ø-Volumen zu gering")
    if pd.isna(last["dollar_vol_avg"]) or last["dollar_vol_avg"] < impl.get("min_avg_dollar_volume", 5_000_000):
        reasons.append("Ø-Dollarvolumen zu gering")
    return {"pass": not reasons, "reasons": reasons}

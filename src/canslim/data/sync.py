"""Kursdaten inkrementell aktualisieren: lokal gespeicherte Balken + nur die neuen Tage von Alpaca.

Ein voller Screen brauchte sonst jedes Mal ~2,5 Jahre Historie für ~6.600 Aktien (~800 Seiten bei
Alpaca, Limit 200 Anfragen/Minute). Mit der lokalen Ablage holt der nächste Lauf nur die Tage seit
dem letzten Lauf.

Bereinigte Kurse (Adjustment.ALL) ändern sich rückwirkend bei jedem Split und jeder Dividende. Deshalb
wird ein Überlappungsfenster mitgeladen: Weicht der bereinigte Schlusskurs dort vom gespeicherten
ab, wird die Historie dieser Aktie komplett neu geladen.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd

from canslim.data import RAW_COLUMNS, store

log = logging.getLogger(__name__)

OVERLAP_DAYS = 10          # Kalendertage Überlappung zum Abgleich
MAX_GAP_DAYS = 30          # ältere Ablage -> komplett neu laden
REL_TOLERANCE = 1e-4       # bereinigter Kurs gilt als unverändert


def sync_bars(provider, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
    """Balken von start bis end für alle Symbole; aktualisiert die lokale Ablage."""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    full: list[str] = []
    incremental: dict[str, pd.DataFrame] = {}
    first_day: dict[str, pd.Timestamp] = {}     # Beginn der gespeicherten Historie (für Neuladen nach Splits)
    for s in symbols:
        old = store.load_bars(s)
        if old is not None and not old.empty:
            first_day[s] = old.index[0]
        if (old is None or old.empty or not set(RAW_COLUMNS) <= set(old.columns)
                or old.index[0] > start_ts + pd.Timedelta(days=7)
                or old.index[-1] < end_ts - pd.Timedelta(days=MAX_GAP_DAYS)):
            full.append(s)
        else:
            incremental[s] = old

    out: dict[str, pd.DataFrame] = {}
    if incremental:
        since = min(o.index[-1] for o in incremental.values()).date() - timedelta(days=OVERLAP_DAYS)
        new = provider.get_bars(sorted(incremental), since, end)
        for s, old in incremental.items():
            n = new.get(s)
            if n is None or n.empty:            # z. B. Handelsaussetzung: Bestand behalten
                out[s] = old.loc[start_ts:end_ts]
                continue
            common = old.index.intersection(n.index)
            if len(common) == 0 or not np.allclose(old.loc[common, "close"], n.loc[common, "close"],
                                                   rtol=REL_TOLERANCE):
                full.append(s)                  # Split/Dividende -> Historie neu
                continue
            merged = pd.concat([old[old.index < n.index[0]], n])
            store.save_bars(s, merged)
            out[s] = merged.loc[start_ts:end_ts]

    n_incremental = len(out)
    if full:
        # Nach Split/Dividende die GANZE gespeicherte Historie neu laden (z. B. ab 2016 für den Backtest),
        # nicht nur das Fenster dieses Laufs – sonst ginge die ältere Historie verloren.
        early = sorted(s for s in full if first_day.get(s, start_ts) < start_ts)
        normal = sorted(s for s in full if s not in early)
        batches = [(normal, start)] if normal else []
        if early:
            batches.append((early, min(first_day[s] for s in early).date()))
        for syms, since in batches:
            fetched = provider.get_bars(syms, since, end)
            for s, b in fetched.items():
                store.save_bars(s, b)
                out[s] = b.loc[start_ts:end_ts]
    log.info("Kurse: %d inkrementell, %d komplett geladen", n_incremental, len(out) - n_incremental)
    return out

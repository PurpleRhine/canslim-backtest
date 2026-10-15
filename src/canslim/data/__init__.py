"""Datenschicht: Kurse (Alpaca), Fundamentaldaten (SEC EDGAR), lokale Ablage.

Konvention für Kursdaten ("bars"): pandas.DataFrame mit DatetimeIndex (tz-naiv, Handelstag)
und den Spalten open, high, low, close, volume – split-/dividendenbereinigt.
"""

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]

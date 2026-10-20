"""Datenschicht: Kurse (Alpaca), Fundamentaldaten (SEC EDGAR), lokale Ablage.

Konvention für Kursdaten ("bars"): pandas.DataFrame mit DatetimeIndex (tz-naiv, Handelstag)
und den Spalten open, high, low, close, volume – split-/dividendenbereinigt.
Optional zusätzlich close_raw, volume_raw: der damals tatsächlich gehandelte Kurs bzw. die Stückzahl.
Bereinigte Kurse sind vor späteren Splits künstlich niedrig (NVIDIA 2016: < $1 statt ~$30), deshalb
nutzen Preis- und Stückvolumen-Filter die Rohwerte.
"""

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]
RAW_COLUMNS = ["close_raw", "volume_raw"]

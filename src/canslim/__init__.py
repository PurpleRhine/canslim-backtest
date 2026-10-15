"""CAN SLIM – regelbasiertes Screening- und Trading-System für US-Aktien.

Architektur (Trichter):
    0  market.direction     Marktzustand aus Indexdaten (M)
    1  screen.universe      Preis-/Volumen-/Listing-Filter
    2  screen.fundamentals  C und A aus SEC-EDGAR-Daten (point-in-time)
    3  screen.technicals    RS-Rating, 52W-Hoch, gleitende Durchschnitte (L)
    4  screen.bases         Base-Erkennung, Pivot, Stage
    5  screen.ranking       Qualitäts-Tier + Timing-Zustand
    6  llm.claude_review    nur für die Endkandidaten (optional, nie im Backtest)
    7  trading.risk         Stops, Gewinnziele, 8-Wochen-Regel, Pyramiding
"""

__version__ = "0.1.0"

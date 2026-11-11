# Rauschanalyse der Backtests (Stand 11.11.2026)

Frage: Wie stark schwanken Backtest-Ergebnisse **ohne** Regeländerung – und ab welcher Verbesserung ist eine Variante
belastbar? Datenbasis: Forschungsbasis (v6_ohne_nachkauf-Regeln) bis 31.10.2025 in 4 Screen-Rhythmen
(v9_basis Mo/Do, v10_basis_tf Di/Fr, v11_basis_di_do, v11_basis_mo_mi) und 6 Varianten mit je denselben 4 Rhythmen
(v12_lim1, v12_lim5, v12_ausbruch, v13_stop15, v13_stop25, v14_bau10).

## 1. Gleiche Regeln, anderer Screen-Rhythmus

| Rhythmus | p. a. | bis 2021 | ab 2022 | Max. DD | Sharpe |
|---|---|---|---|---|---|
| Mo/Do | +11,9 % | +19,8 % | +3,0 % | −37 % | 0,57 |
| Di/Fr | +8,7 % | +16,2 % | +0,2 % | −36 % | 0,46 |
| Di/Do | +13,7 % | +23,6 % | +3,0 % | −39 % | 0,64 |
| Mo/Mi | +15,0 % | +24,4 % | +4,9 % | −37 % | 0,67 |
| **Mittel ± Std** | **+12,3 ± 2,7** | **+21,0 ± 3,8** | **+2,8 ± 1,9** | **−37,3 ± 1,3** | **0,58 ± 0,09** |

Spanne 6,3 Punkte p. a. Der Drawdown ist stabil (±1,3), die Rendite nicht.

## 2. Wie genau ist ein Vergleich Variante gegen Basis?

Paarweise Differenz (Variante − Basis im selben Rhythmus), gepoolte Standardabweichung über die 6 Varianten:

| Kennzahl | Std je Rhythmus | Standardfehler Mittel aus 4 Rhythmen | Mindest-Effekt (95 %, t mit 3 FG) |
|---|---|---|---|
| p. a. | 2,8 Punkte | 1,4 | **≈ 4,4 Punkte** |
| bis 2021 | 3,6 | 1,8 | ≈ 5,6 |
| ab 2022 | 3,4 | 1,7 | ≈ 5,5 |
| Max. DD | 4,0 | 2,0 | ≈ 6,4 |

Folgerung: Mit 4 Rhythmen sind nur Effekte ab etwa **4–5 Punkten p. a.** sicher von Zufall zu unterscheiden. Klar
belastbar waren bisher nur zwei **Verschlechterungen**: „nur beim Ausbruch“ (−5,4 ± 2,8) und „Base höchstens 10 %
unter Pivot“ (−4,5, sehr gleichmäßig ±0,7). Alle anderen Unterschiede (lim1, lim5, stop15, stop25 und die
Einzelläufe v9/v10) liegen im Rauschen – auch frühere Entscheidungen im Fahrplan (Schritt 2: Stop 15/20/25 %,
„ohne Nachkäufe“) beruhten auf Unterschieden dieser Größe.

Mehr Rhythmen helfen nur langsam: 8 Rhythmen → Standardfehler ≈ 1,0, Mindest-Effekt ≈ 2,3 Punkte (doppelte Rechenzeit).

## 3. Woher kommt das Rauschen?

- **Andere Aktien:** Gleiche Regeln kaufen je nach Screen-Tag überwiegend **andere** Aktien. Überlappung (gleiche Aktie im
  gleichen Monat) zwischen zwei Rhythmen im Mittel nur 34 %; nur 102 von 261 Aktien werden in allen 4 Rhythmen gekauft.
- **Wenige große Gewinner tragen alles:** Die 10 besten Trades bringen **114–153 % des Gesamtgewinns** (von ~220 Trades);
  die übrigen ~210 Trades verlieren in Summe Geld. Ob ein Rhythmus einen der großen Gewinner erwischt, entscheidet
  über mehrere Prozentpunkte p. a.
- **Konzentration:** 5 Positionen à 20 % – ein einzelner Gewinner oder Stop-Verlust bewegt das Depot stark.
- **Datenstand:** Gleiche Regeln, gleicher Rhythmus, Kursdaten vom 28.10. statt 08.11.: +13,5 % statt +11,9 % p. a.
  (bis 2021 +23,3 % statt +19,8 %). Nur Läufe derselben Runde vergleichen.

## 4. Konsequenzen für die Forschung

1. Backtests einer 5-Positionen-Strategie sind ein **grobes Messinstrument**. Parameter-Feinjustierung (Kaufzone, Limit,
   Stop) ist damit nicht sinnvoll messbar – die Suche ist beendet (Nutzer-Entscheidung 11.11.).
2. **Auswahlregeln** (Fahrplan 4/5) zuerst an der **ganzen Watchlist** messen (Aufgabe C4/A2: Rendite nach 1/3/6 Monaten
   für jede Watchlist-Aktie, Tausende Beobachtungen statt ~220 Trades) – viel weniger Rauschen. Erst die Gewinner-Regel
   im Backtest bestätigen.
3. Für die Übernahme einer Variante gilt zusätzlich: Mittel über 4 Rhythmen **≥ 2 × Standardfehler** (≈ 2,8 Punkte p. a.)
   besser **oder** weniger, aber dann in allen 4 Rhythmen besser.
4. Große Gewinner sind der Kern: Regeln, die sie zuverlässiger erwischen oder länger halten, haben den größten Hebel –
   Regeln, die kleine Verluste vermeiden, kaum.

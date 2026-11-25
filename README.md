# CAN SLIM System

**Fahrplan zur Verbesserung der Strategie:** [`docs/FAHRPLAN.md`](docs/FAHRPLAN.md)

Regelbasiertes Screening- und Trading-System für **US-Aktien** nach William O'Neils *How to Make Money in Stocks* (4. Aufl.).
Erst rechnet der Code, Claude prüft nur die Endkandidaten. Der Backtest läuft **ohne** Claude.

> Status: **v0.1 – Gerüst.** Die Kernlogik (Marktrichtung, C/A, RS, Cup-with-Handle/Flat Base, Ranking, Stops, Backtest)
> läuft und ist getestet. Die Anbindungen an Alpaca, EDGAR und Claude sind geschrieben, aber erst getestet, wenn die Keys gesetzt sind.

## Architektur (Trichter)

| Stufe | Modul | Inhalt | Kosten |
|---|---|---|---|
| 0 | `market/direction.py` | Distribution Days, Rally-Versuch, Follow-Through Day → `confirmed_uptrend` / `uptrend_under_pressure` / `correction` | 0 |
| 1 | `screen/universe.py` | Preis ≥ $15/20, Volumen, Historie | 0 |
| 2 | `screen/fundamentals.py` + `data/edgar.py` | C und A aus SEC EDGAR, **point-in-time** (nur Werte mit `filed <= Stichtag`) | 0 |
| 3 | `screen/technicals.py` | RS-Rating (Perzentil), RS-Linie, 52W-Hoch, 50/200-Tage-Linie | 0 |
| 3b | `screen/groups.py` | Industriegruppen aus SIC-Codes (SEC), Gruppenrang nach 6 Monaten (G-02), Gruppenbestätigung (G-05) | 0 |
| 4 | `screen/bases.py` | Base-Erkennung, Pivot, Tiefe, Handle, Tightness, Volume Dry-up | 0 |
| 5 | `screen/ranking.py` | **Tier** (A/B/C nach MUST/SHOULD-Regeln) × **Timing** (near_pivot/building/extended/…) | 0 |
| 6 | `llm/claude_review.py` | nur Endkandidaten: N-Faktor, Einmaleffekte, Wettbewerber (Batch API) | Tokens |
| 7 | `trading/risk.py`, `trading/broker.py` | Stops 7–8 %, 8-Wochen-Regel, Gewinnziele, Pyramiding, Alpaca-Orders | 0 |

Alle Regeln und Schwellen stehen in `config/params.yaml`; Herleitung und Seitenangaben in `docs/CANSLIM_Regelwerk.md`.
Werte im Abschnitt `implementation:` sind **eigene Entscheidungen** (nicht aus dem Buch) und sollen per Backtest kalibriert werden.

## Schnellstart (ohne Keys, mit synthetischen Daten)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
pytest                         # Tests
canslim screen --demo          # Screening
canslim daily --demo           # täglicher Check
canslim backtest --demo        # Backtest
streamlit run dashboard/app.py # Dashboard
```

## Mit echten Daten

1. `cp .env.example .env` und ausfüllen:
   - `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER=true` (erst Paper Trading!)
   - `SEC_USER_AGENT="Name email@domain"` (Pflicht bei der SEC, kein Key nötig)
   - `ANTHROPIC_API_KEY` (optional; zusätzlich `implementation.llm.enabled: true` in `params.yaml`)
2. `canslim screen` – lädt Kurse (Alpaca) und Fundamentaldaten (EDGAR), speichert das Ergebnis in `data/runs/`.
3. `canslim backtest --start 2018-01-01 --end 2025-12-31` – nutzt die lokal gespeicherten Kurse.

## Langer Backtest mit Diagnose-Bericht

```bash
canslim history --start 2016-01-01      # Kurshistorie (Alpaca Basic: ab 2016), einmalig ~15–30 min
canslim backtest --name backtest_v1     # Start = erster Tag mit 300 Handelstagen Vorlauf (≈ April 2017)
```
Der Backtest nutzt dieselben Regeln wie der Live-Betrieb (Screen, Gruppen, Fondsregeln, Alpaca-ähnliche Ausführung),
Fundamentaldaten point-in-time aus EDGAR, **ohne Claude**. Am Ende entsteht `data/runs/<name>.report.md` – Ergebnis vs.
S&P 500, Jahre, Ausstiege je Regel mit Kursverlauf danach, Einstiege nach Merkmalen (Breakout-Volumen, Base-Tiefe, RS,
Abstand zum Pivot …), Marktrichtung, Screening-Trichter, Fondsregeln, verpasste Gewinner und automatisch erkannte
Auffälligkeiten. Der Bericht steht auch im Terminal (F6). Laufzeit über ~9 Jahre: einige Stunden, Speicher ~1–2 GB.
Seit 10/2026 rechnet der Backtest Universumsfilter, Wochenbalken und Gruppen einmal vor (`screener.Prepared`), die
Basis-Erkennung und die SEC-Auswertung auf numpy – mit bitgleichem Ergebnis (Tests vergleichen schnelle und
ursprüngliche Fassung); ein Screen braucht etwa ein Zehntel der Zeit. SEC-Daten sind im Backtest **eingefroren**:
gespeicherte Dateien in `data/edgar/` gelten unabhängig vom Alter (point-in-time filtert ohnehin nach Einreichungstag),
nur fehlende Firmen werden geladen; Firmen ohne SEC-Daten werden vermerkt (`facts_<cik>.none`). Der Live-Screen lädt
weiter frisch (24 h).
Bekannte Verzerrung: Alpaca liefert nur heute aktive Aktien (Survivorship Bias).

**Varianten vergleichen:** `--set pfad=wert` ändert Parameter nur für einen Lauf (params.yaml bleibt), z. B.
`canslim backtest --name ftd125 --set implementation.market.ftd_min_gain_pct=1.25`. `deploy/backtest_varianten.sh`
rechnet die Vergleichsläufe v2a–v2d nacheinander; das Terminal (F6) zeigt alle Läufe nebeneinander und den Bericht je Lauf.

### Backtests v3 (Schalter V1–V6, Regelwerk §12.1)

Nach der Diagnose von v2c_alles: Watchlist-Aktien direkt kaufen statt auf den Ausbruch mit Volumen zu warten (V1),
optional auch außerhalb des bestätigten Aufwärtstrends (V2), Stops nicht mehr auf 3–4 % nachziehen (V3), Gewinnziel
abschaltbar (V4), Cash-Quote in der Korrektur abschaltbar (V5), Kill-Switch hebt sich im Backtest selbst auf (V6).
Standard in `params.yaml` bleibt das Buch; die Varianten laufen über `--set`:

```bash
systemd-run --unit canslim-v3 -p OOMPolicy=continue --uid=canslim --working-directory=/opt/canslim-system sh deploy/backtest_v3.sh
```

Jeder Bericht vergleicht jetzt auch die Zeiträume bis 2021 und ab 2022 (Gegenprobe gegen Überanpassung). Das Skript
ist fortsetzbar: fertige Läufe werden übersprungen, ein abgebrochener Lauf (z. B. Speichermangel) stoppt die übrigen nicht.

### Backtests v4: Strategie L (lange halten) und K (6–12 Monate)

Beide: Watchlist direkt kaufen, in allen Marktzuständen, 5 Positionen à 20 % (fast immer voll investiert),
Stop 20 % unter Kauf (V7). **L** ohne Gewinnziel, große Gewinner ab +50 % erst unter der 30-Wochen-Linie verkaufen
(V9). **K** mit Gewinnziel +20 % (Buch) und Zeit-Ausstieg nach 26 bzw. 52 Wochen (V8). Messlatten: Watchlist kaufen
und 26/52 Wochen stur halten (V10). Standard in `params.yaml` bleibt das Buch.

```bash
systemd-run --unit canslim-v4 -p OOMPolicy=continue --uid=canslim --working-directory=/opt/canslim-system sh deploy/backtest_v4.sh
```

### Backtests v5: Strategie L mit Tausch von Verlustpositionen (V11)

Wie v4L_lang. Zusätzlich: Ist das Portfolio voll und kommt eine Aktie **neu** auf die Watchlist, wird die Position mit
dem größten Verlust seit Kauf komplett verkauft und der Neue am Folgetag gekauft (höchstens ein Tausch je Tag).
`v5L_tausch` tauscht jede Position im Minus, `v5L_tausch_m5` erst ab −5 %.

```bash
systemd-run --unit canslim-v5 -p OOMPolicy=continue --uid=canslim --working-directory=/opt/canslim-system sh deploy/backtest_v5.sh
```

### Backtests v6: Robustheit der Basis (Fahrplan Schritt 2)

Basis = v4L_lang **ohne** Tausch (v5: Tausch schadet in beiden Zeiträumen), mit Stop 20 % unter dem
Durchschnittspreis auch nach Nachkäufen. Jede Variante ändert genau eine Sache: Stop 15/25 %, 30-Wochen-Linie ab
+30/+100 %, Notbremse V12 (SPY unter fallender 200-Tage-Linie), keine Nachkäufe. Am Ende steht der Vergleich in
`data/runs/v6_vergleich.md`.

```bash
systemd-run --unit canslim-v6 -p OOMPolicy=continue --uid=canslim --working-directory=/opt/canslim-system sh deploy/backtest_v6.sh
```

### Backtests v7: Strategie „Mini-ETF“ (Regelwerk §12.2)

Statt 5 großer Positionen mit den Buch-Verkaufsregeln: wöchentlich (Montag) die obersten Watchlist-Aktien in ein
Depot mit 15 gleich großen Plätzen kaufen (höchstens 3 je Woche, je Gruppe höchstens 3). Raus nur bei −30 % vom
höchsten Schluss seit Kauf (ETF-01) oder wenn eine Aktie nach 13 Wochen mehr als 15 Punkte hinter dem SPY liegt
(ETF-02). Keine Nachkäufe, kein Trimmen – Gewinner laufen. Schalter: `implementation.strategy: etf`, Parameter unter
`implementation.etf`. Varianten: 10/15/20 Plätze, Trailing 25/30/35 %, ohne Nachzügler-Regel, mit Notbremse V12.

```bash
systemd-run --unit canslim-v7 -p OOMPolicy=continue --uid=canslim --working-directory=/opt/canslim-system sh deploy/backtest_v7.sh
```

### Backtests v8: Mini-ETF ohne verpasste Ausbrecher

Aktien, die die Kaufzone überspringen (> 5 % über dem Pivot), bleiben auf der Liste und sind kaufbar
(`implementation.etf.include_extended`), gekauft wird mit Market-Order statt Limit (`limit_above_close_pct: null`).
Drei Läufe trennen die beiden Effekte; Basis im Skript (`BASE`) nach v7 auf die beste Variante stellen.

```bash
systemd-run --unit canslim-v8 -p OOMPolicy=continue --uid=canslim --working-directory=/opt/canslim-system sh deploy/backtest_v8.sh
```

### Läufe vergleichen: `canslim compare <muster> …`

Eine Zeile je Lauf gegen die Messlatte aus `docs/FAHRPLAN.md` (p. a., Vorsprung zum SPY, Max. DD, Sharpe, beide
Zeiträume, rollierende 3 Jahre, Ampel), z. B. `canslim compare 'v6_*' v4L_lang`. Jeder neue Bericht beginnt außerdem
mit dem Abschnitt „Messlatte“; im Terminal F6 stehen Vorsprung, Zeiträume und Ampel im Backtest-Vergleich.

### Diagnose ohne neuen Lauf: `canslim report <name>`

Rechnet aus einem gespeicherten Backtest (`data/runs/<name>.*` plus `data/bars`) nach, wo Rendite liegen bleibt –
ohne Regeln zu ändern: **A** Watchlist ohne Verkaufsregeln 3/6/12 Monate gehalten vs. alle RS ≥ 80 und SPY (nach Jahr
und Marktzustand), **B** Kurs in den 6 Monaten nach jedem Verkauf je Regel, **C** Einstiegs-Varianten (sofort, erster
Schluss über Pivot, Pivot-Kreuzung ohne Volumen, Buchregel), **D** wie die großen Gewinner über das Pivot liefen.
Ergebnis: `data/runs/<name>.diagnose.html` (Grafiken mit Erklärungen, ohne Internet lesbar, im Browser als PDF
druckbar) sowie `.md/.json`; im Terminal F6 unter „Diagnose anzeigen“ mit Download-Knopf. Achtung Survivorship Bias:
„einfach halten“ wirkt zu gut, weil Pleiten in den Kursdaten fehlen.

Zusätzlich für eigene Auswertungen (Gewinner-Analyse, Bärenmarkt-Phasen): `data/runs/<name>.forward.analysis.parquet`
– jede Zeile der Backtest-Screens mit allen Merkmalen und der Rendite 21/63/126 Handelstage ab dem Schluss am
Screen-Tag (`ret_21/63/126`, SPY im selben Fenster `spy_ret_*`, NaN ohne Kurs) – und
`data/runs/<name>.market.analysis.parquet` – je Handelstag SPY-Schluss, 200-Tage-Linie, deren Steigung über 20 Tage,
Abstand zum 52-Wochen-Hoch und Marktzustand (M). Ohne `.screens.parquet` entfallen beide Dateien.

```bash
sudo -u canslim /opt/canslim-system/.venv/bin/canslim report v2c_alles
```

## Betrieb auf Hetzner

`deploy/setup_hetzner.sh` richtet einen frischen Ubuntu-Server ein (Firewall, Tailscale, venv, systemd-Timer):

- `canslim-screen.timer`: Mo–Fr 20:10 New-York-Zeit (voller Screen; speichert auch das Börsenvolumen für die Marktrichtung)
- `canslim-daily.timer`: Mo–Fr 21:30 New-York-Zeit (Marktzustand, Positionen, Käufe in der Kaufzone – ohne Claude)
- Beide nach 20:00 New York: Alpacas Tagesvolumen enthält die Nachbörse, erst dann ist der Tag vollständig (Regelwerk §12).
- `canslim-dashboard.service`: Streamlit, nur über die Tailscale-IP erreichbar

## Wichtige Verhaltensregeln

- **Käufe und Nachkäufe nur im `confirmed_uptrend`** (BUY-01, M-06). Bei `uptrend_under_pressure` werden keine neuen Breakouts gekauft.
- **Fehlende MUST-Daten deckeln das Tier auf C** (z. B. keine EDGAR-Daten, IPO mit < 4 Geschäftsjahren). Nur Demo-Läufe setzen `allow_missing_must`.
- **Marktzustand startet in `correction`**; erst ein Follow-Through Day erlaubt Käufe (M-24). Der Backtest warnt, wenn weniger als `warmup_days` Index-Historie vor dem Start liegt.
- **LOSS-03:** Ist der Markt unter Druck bzw. in Korrektur, wird der Stop offener Positionen auf 4 % bzw. 3 % unter Einstand angehoben (nie über einen schon höheren Breakeven-Stop hinweg gesenkt).
- **Nach der 8-Wochen-Regel** gibt es kein festes Gewinnziel mehr (PROFIT-03, HOLD-01); verkauft wird über die technischen Signale:
  RS < 70 (WEAK-06), Wochenschluss unter der 10-Wochen-Linie (BRK-05/06) und nach langem Lauf (≥ 18 Wochen) Exhaustion Gap,
  Climax-Run, Railroad Tracks (SELL-03/04/05) und eine nach unten drehende 200-Tage-Linie (BRK-04). SELL-10 und WEAK-05 sind nur Warnungen.
- **Industriegruppen (§8):** Gruppe = SIC-Code der SEC (kleine Gruppen zusammengefasst). Ohne Bestätigung durch eine andere
  Aktie der Gruppe mit RS ≥ 80 (G-05) und in den schwächsten ~10 % der Gruppen (G-02) gibt es höchstens Tier C. Die Codes
  liegen in `data/sic.json` (erster Screen lädt sie, ~0,13 s je Firma; danach 90 Tage wiederverwendet), die Gruppenrangliste
  je Lauf in `data/runs/groups_<datum>.parquet`. Der Backtest nutzt `data/sic.json` – ohne sie gibt es dort keine Käufe.
- **Mindestpreis $15 für alle Börsen** (Abweichung vom Buch: Nasdaq $15 / NYSE $20; einstellbar über `implementation.universe.min_price_usd`, `null` = Buchwerte). Geprüft wird der damals gehandelte Kurs, nicht der split-bereinigte – sonst fielen spätere Split-Aktien wie NVIDIA im Backtest als „Penny Stocks“ heraus.

## Claude-Review (optional)

Mit `implementation.llm.enabled: true` und `ANTHROPIC_API_KEY` in `.env` prüft Claude nach jedem Screen die Watchlist
(Tier A/B, Near Pivot/Building, höchstens `max_candidates_per_run`): neues Produkt/Management (N-01), Einmaleffekte (C-04),
Wettbewerber, Warnzeichen. Grundlage sind Auszüge aus dem letzten 10-Q/10-K (Finanzteil + MD&A) von der SEC. Das Ergebnis
steht im Screen (`llm_review`) und im Terminal (F4, Spalte AI in F3); es ändert kein Tier. Standard ist die Batch API
(50 % günstiger, Ergebnis kann einige Zeit dauern – der Screen ist vorher schon gespeichert). Token und Kosten je Lauf
stehen in `data/llm_usage.jsonl` (Terminal F1/F6). Größenordnung mit Haiku 5.5 und Batch: ~25 Kandidaten × ~16.000 Tokens Input plus Antwort ≈ 2–5 Cent je Lauf.

## Sharadar (optional)

Kurse inkl. delisteter Aktien und point-in-time-Fundamentaldaten aus dem „Sharadar Core US Equities Bundle“
(Nasdaq Data Link, Personal-Use-Lizenz) – Vorbereitung gegen den Survivorship Bias (Fahrplan Schritt 8).
**Noch nicht in Backtest oder Screening eingebunden.** Schlüssel als `NASDAQ_DATA_LINK_API_KEY` in `.env`.

```bash
canslim sharadar sync      # TICKERS, SEP, SF1, ACTIONS als Parquet nach data/sharadar/ (SF3 nur mit --with-sf3)
canslim sharadar check     # zusammengefasster Bericht nach data/runs/sharadar_check.report.md
# C15: Fundamentaldaten EDGAR vs. SF1 (Quartale, C/A je Screen-Tag, Folge-Renditen, Gewinner-Probe) – nur Zusammenfassung
canslim sharadar compare-fundamentals [--start 2017-03-14] [--end 2025-10-31] [--screen-days tue,thu] \
    [--symbols AAPL,NVDA] [--max-symbols 500] [--trades data/runs/<lauf>.trades.parquet]
                           # -> data/runs/sharadar_fundcheck.report.md und .summary.json
```

Lizenz: Rohdaten bleiben unter `data/sharadar/` auf dem Server – nie ins Repo, nie weitergeben oder veröffentlichen.
Bericht und Logs enthalten nur Zählungen und Zeiträume, keine Kurse.

## Fondsregeln (Positionen und Cash)

Rulebook §12.1 „Portfolio“, Werte in `implementation.portfolio` (`config/params.yaml`):

| Regel | Inhalt |
|---|---|
| A1/A2 | Erstkauf **20 %** des Kapitals, höchstens **5** Positionen; < 7 % freies Geld → kein Kauf |
| A3/B3 | Nachkäufe **+10 %** und **+5 %** bei +2–3 % (max. 5 % über Pivot), nicht in Positionen ≥ 30 % |
| A4 | Rangfolge bei mehreren Breakouts: Tier A vor B, RS, Gruppenrang, Breakout-Volumen |
| A6 | höchstens **2** Positionen je Industriegruppe |
| B1/B2 | Gewinner dürfen bis **60 %** wachsen; darüber Teilverkauf auf **50 %** |
| C3 | Kill-Switch bei **−25 %** vom Höchststand: keine Käufe, bis `canslim resume` |
| D2 | Marktkorrektur: mindestens **25 % Cash**, Verlierer zuerst, Positionen mit Breakeven-Stop bleiben |
| E1 | Tausch: fehlt einem Tier-A-Breakout Platz oder Geld, fliegt die schwächste Position ohne Bewegung (≥ 13 Wochen, −3 … +5 %) |
| E2 | Rückkauf binnen 4 Wochen nach einem Stop, wenn die Aktie die 50-Tage-Linie mit Volumen zurückerobert |
| F1/F2 | feste Reihenfolge, Käufe nur aus vorhandenem Cash, jede Entscheidung mit Regel-ID im Journal (`data/journal.jsonl`, Terminal F1/F5) |

**Orders bei Alpaca:** alles wird nach Börsenschluss eingestellt und zur nächsten Eröffnung ausgeführt – Verkäufe als
Market-Order, Käufe als Limit-Order (DAY), Stops als GTC-Stop. Vor jedem Verkauf storniert das System den Stop und wartet
die Bestätigung ab (sonst lehnt Alpaca den Verkauf ab, weil der Stop die Stücke reserviert). Beim Trimmen wird der Stop
danach nur für die verbleibenden Stücke neu gesetzt. Ein Order-Fehler stoppt den Lauf nicht, er steht als `order_error`
im Journal. Der Backtest führt dieselbe Routine mit einem simulierten Broker aus (`backtest/simbroker.py`).

**Ein- und Auszahlungen** verändern das Kapital ohne Handel. Nach einer Auszahlung könnte der Kill-Switch (C3) fälschlich
auslösen – danach einmal `canslim resume` ausführen, dann zählt der Höchststand ab dem nächsten Lauf neu.

## Täglicher Check und Trading-Modus

`canslim daily` läuft nach US-Börsenschluss und verwaltet die Positionen (`trading/manager.py`): Abgleich mit dem Broker,
Exit-Regeln, Stop-Orders (anheben, nie senken), Nachkäufe und Käufe von Breakouts aus der Watchlist des letzten Screens –
Käufe nur im `confirmed_uptrend`, als Limit-Order bei Pivot + 5 %. Zustand in `data/portfolio.json`, Protokoll in `data/journal.jsonl`.

`CANSLIM_TRADING_MODE` in `.env` (sonst `implementation.trading.mode` in `config/params.yaml`):
- `signals_only` (Standard): keine Orders, Signale nur in `data/signals.jsonl`
- `paper`: Orders ins Alpaca-Paper-Konto (verlangt `ALPACA_PAPER=true`)
- `live`: echtes Geld (verlangt `ALPACA_PAPER=false`) – erst nach ausreichend Paper-Erfahrung

## Terminal (Kontrollsystem, nur lesend)

`terminal/` ist ein interaktives Kontrollsystem nach `docs/terminal/SPEC.md` (Mockups in `docs/terminal/mockup/`):
F1 Cockpit · F2 Markt · F3 Screener · F4 Aktie · F5 Journal · F6 System · F7 Watchlist. Es **liest nur**: keine Orders,
keine Schreibzugriffe außer dem eigenen Cache `data/terminal_cache/`, Alpaca nur über `terminal/readonly_broker.py`.
Der Test `tests/test_terminal_readonly.py` sichert das ab; die systemd-Unit macht `data/` zusätzlich schreibgeschützt.

```bash
pip install -e ".[terminal]"
streamlit run terminal/app.py                                   # echte Daten aus data/ + Alpaca (read-only)
canslim screen --demo && canslim backtest --demo
TERMINAL_DEMO=1 streamlit run terminal/app.py                   # Demo-Daten
TERMINAL_OFFLINE=1 streamlit run terminal/app.py                # ohne Alpaca-Verbindung
```

Tasten F1–F7 wechseln die Ansicht; die Seite lädt alle 5 Minuten neu. Fehlt eine Datenquelle, zeigt das Panel
einen Leerzustand („Alpaca nicht verbunden“, „Noch keine Trades“) statt eines Fehlers.

**Auf dem Server** (nur über Tailscale, Port 8502):
```bash
cp deploy/canslim-terminal.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now canslim-terminal.service
# Laufprotokoll in F6 aus dem systemd-Journal (optional):
usermod -aG systemd-journal canslim && systemctl restart canslim-terminal.service
```
Dann `http://<Tailscale-IP>:8502`. Das alte Dashboard (`dashboard/app.py`, Port 8501) bleibt, bis das Terminal es ersetzt.

**Leerzustände, die nur der Kern füllen kann:** Trichterstufe „Liquidität“ (wird beim Screen nicht gespeichert), Base-Beginn/Handle-Details,
Stage-Zählung (M-07), Sektor-ETFs (M-09), Fed-Daten (M-10), Termine der nächsten Quartalszahlen. Im Signalmodus
hält der Kern keine Positionen und erzeugt deshalb keine Verkaufssignale – geschlossene Trades fürs Journal
entstehen erst im Paper- oder Live-Modus.

## Bekannte Grenzen / nächste Schritte

- [ ] **Survivorship Bias:** Alpaca liefert nur aktive Symbole. Für einen ehrlichen Backtest braucht es delistete Aktien (z. B. Norgate/Sharadar).
- [ ] Volumen-Feed prüfen (SIP vs. IEX) beim ersten echten Lauf.
- [ ] Weitere Muster: Double Bottom, High Tight Flag, Ascending Base, Stage-Zählung.
- [ ] I (institutionelle Eigner, 13F) ergänzen.
- [x] Industriegruppen-Ranking (SIC-Codes), G-02/G-05. Offen: G-03 (Sektoren mit den meisten neuen Hochs).
- [x] Verkaufsregeln Climax-Run, Railroad Tracks, RS < 70, 200-Tage-Linie dreht. Offen: Kanallinie (SELL-09),
  Gruppen-Wash-over (G-07), Split-Run-up (SELL-07), Stage-Zählung (WEAK-03, 12-Wochen-Grenze für Late-stage-Bases).
- [x] Claude-Review: 10-Q-Auszüge für Kandidaten laden und `review_candidates()` in `pipeline/runs.py` anbinden.
- [x] `daily_check`: Positionen vom Broker holen, `evaluate_exit()` anwenden, Stop-Orders setzen.
- [x] Performance: Backtest über ~6.000 Aktien (Vorfilter, Caching der Fundamentaldaten, float32, Base-Fenster).

## Struktur

```
config/params.yaml          alle Parameter (Buch + Implementierungsentscheidungen)
docs/CANSLIM_Regelwerk.md   Regelwerk mit IDs und Seitenangaben
src/canslim/
  data/       prices.py (Alpaca/lokal/synthetisch), edgar.py, store.py
  market/     direction.py
  screen/     universe.py, fundamentals.py, technicals.py, groups.py, bases.py, ranking.py, screener.py
  llm/        claude_review.py
  trading/    risk.py, broker.py
  backtest/   engine.py
  pipeline/   runs.py, fundamentals_source.py
  cli.py
dashboard/app.py
deploy/     systemd-Units, setup_hetzner.sh
tests/
```

Kein Anlageberater-Ersatz. Erst Paper Trading, dann mit kleinem Kapital.

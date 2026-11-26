---
title: CAN SLIM – maschinenlesbares Regelwerk
source: "William J. O'Neil – How to Make Money in Stocks, 4th Edition (McGraw-Hill, 2009), S. 3–427"
extracted_from: 423 Fotos (IMG_0560–IMG_0983; IMG_0616 fehlt)
purpose: Grundlage für ein regelbasiertes Screening-/Trading-System (Python + Claude API)
language: Deutsch (Prosa), Englisch (Keys/IDs)
version: 1.0
date: 2026-10-15
---

# CAN SLIM – Regelwerk für ein Investment-Coding-Projekt

## 0. Lesehinweise für Menschen und KI

- **Inhalt:** Alle quantifizierbaren Kauf-, Verkaufs-, Markt- und Money-Management-Regeln aus dem Buch, dazu Definitionen und Chartmuster-Parameter. Wie man die Zeitung Investor's Business Daily (IBD) bedient, ist bewusst weggelassen. Die IBD-Kennzahlen selbst (EPS Rating, RS Rating usw.) sind dagegen definiert (§9), weil man sie nachbauen muss.
- **Regel-IDs:** `<BEREICH>-<NR>`, z. B. `C-01`, `SELL-07`. Jede Regel trägt eine Seitenangabe `[S. xxx]`. Fehlt die Druckseite, steht die Foto-Nummer da (`[IMG_0657]`).
- **Verbindlichkeit:** `MUST` = harte Regel; `SHOULD` = starke Präferenz oder Schwellwert mit Spielraum; `HINT` = qualitativer Hinweis oder Warnsignal; `AVOID` = Ausschluss.
- **⚠ VAGE:** Das Buch nennt hier keinen exakten Wert. Gewählte Defaults stehen im Abschnitt §12 und sind als **Implementierungsentscheidung** markiert, nicht als Buchinhalt.
- **Zeitbezug:** Das Buch ist von 2009 und nutzt US-Daten. Werte wie die Mindestpreise ($15/$20) oder „197 Industriegruppen“ sind IBD-/US-spezifisch.
- **Spreads:** Bid/Ask-Spreads kommen nur einmal vor (`MISC-01`). Alle anderen „Spannen“ sind Preisspannen (Kaufzone, Base-Tiefe, Stop-Abstand, Wochen-Range). Sie stehen in den jeweiligen Abschnitten und im YAML.

---

## 1. Parameter-Block (YAML, direkt ladbar)

```yaml
canslim_params:
  universe:
    min_price_nasdaq: 15          # USD  [S.424 R1]
    min_price_nyse: 20            # USD  [S.424 R1; IMG_0579]
    max_price: 300                # USD  [S.424 R1]  (kein hartes Limit, Richtwert)
    avoid_price_below: 10         # "junk pile" [S.424; S.305]
    author_personal_min_price: 15 # [S.299]
    typical_breakout_price_range: [30, 100]  # Mehrheit der Modell-Gewinner [IMG_0579; S.299: 30–50]
    min_avg_daily_volume_shares: "several hundred thousand"  # ⚠ VAGE [S.425 R10]
    ipo_age_preferred_years: [1, 10]          # [S.294; S.425 R19 bis 15 J.]

  C_current_quarter:
    eps_yoy_min_pct: 18              # absolutes Minimum [S.156]
    eps_yoy_min_pct_alt: 20          # [S.156; S.233]
    eps_yoy_preferred_min_pct: 25    # viele Profis [S.156; S.424 R3: 25–30]
    eps_yoy_bull_market_range_pct: [40, 500]   # [S.424 R3]
    eps_yoy_best_range_pct: [100, 500]         # [S.160]
    compare_to: "same_quarter_prior_year"      # NIE Vorquartal [S.155]
    exclude_nonrecurring_gains: true           # [S.156]
    quarters_to_check_strong: [2, 3]           # letzte 2–3 Quartale [S.424 R3]
    sales_yoy_min_pct: 25                      # ODER Beschleunigung 3 Q in Folge [S.158; S.424 R4]
    sales_accel_quarters: 3
    acceleration_lookback_quarters: 10         # Beschleunigung irgendwann in letzten 10 Q [S.157]
    deceleration_warning:
      consecutive_quarters: 2
      drop_fraction_of_prior_rate: 0.667       # Rückgang um 2/3 der vorherigen Rate [S.159; S.270]
    after_tax_margin: "improving and near peak" # [S.424 R6]
    group_confirmation_min_other_stocks: 1     # [S.159]

  A_annual:
    eps_growth_each_year_min_pct: 25           # jedes der letzten 3 Jahre [S.424 R2]
    years_required: 3                          # (teilweise 5) [S.161]
    next_year_consensus_min_pct: 25            # [S.424 R2]
    median_growth_of_winners_pct: 36           # Referenz, kein Filter [S.161]
    allow_one_down_year_in_5: true             # wenn Folgejahr neues Hoch [S.162]
    roe_min_pct: 17                            # [S.162; S.424 R5]
    roe_preferred_range_pct: [25, 50]
    cash_flow_per_share_above_eps_pct: 20      # optional [S.162; S.424]
    earnings_stability_good_max: 25            # Skala 1–99, niedriger = stabiler [S.163]
    earnings_stability_cyclical_above: 30
    turnaround:
      annual_eps_growth_min_pct: [5, 10]
      sharp_recovery_quarters: 2               # 1 reicht bei sehr dramatischem Anstieg [S.164]
      ttm_eps_at_or_near_new_high: true

  N_new:
    require_new_product_mgmt_or_industry_change: true   # >95 % der Gewinner [S.171]
    buy_at_or_near_new_high_after_base: true            # [S.178]

  S_supply_demand:
    mgmt_ownership_min_pct_large_cap: [1, 3]   # [S.181]
    buyback_significant_pct: 10                # [S.183]; Ankündigung 5–10 % positiv [S.426 R22]
    split_preferred: ["2:1", "3:2"]            # große Splits (3:1, 5:1) = Warnung [S.182]
    debt_to_equity: "low and falling over 2–3 yrs"

  L_leader:
    rs_rating_min: 80                          # [S.189]
    rs_rating_bull_market_min: 85              # [S.425 R9]
    rs_rating_typical_winner_before_move: 87   # Ø [S.189; S.344]
    rs_rating_sell_below: 70                   # [S.189; S.269]
    rs_line_downtrend_warning_months: 7        # oder scharf über >=4 Mon. [S.189]
    rs_line_sharp_decline_months: 4
    composite_rating_min: 80                   # Startfilter [S.348]; Bull: 90+ [S.233]
    top_n_in_group: 3                          # beste 2–3 einer Gruppe [S.186]
    growth_stock_correction_multiple_of_index: [1.5, 2.5]  # normal [S.113; S.190]

  I_institutional:
    min_institutional_holders: 20              # sinnvolles Minimum [S.193]
    require_increasing_holders_recent_quarters: true
    min_top_performing_funds_buying_last_qtr: 1   # 1–2 [S.425 R14]
    overowned_warning: true                    # zu viele Institutionen = Risiko [S.196]

  G_groups:
    total_groups_ibd: 197                      # IBD-Subgruppen [S.324]
    top_groups: 20                             # bevorzugt Top 20 (≈ Top 10 %) [S.324, S.424 R7]
    avoid_bottom_groups: 20                    # nie etwas aus den Bottom 20 besitzen [S.324, S.361]
    ranking_period_months: 6                   # Gruppen-RS nach 6-Monats-Kursperformance [S.325, S.327]
    confirm_min_other_stocks: 1                # G-05: Bestätigung durch >= 1 andere wichtige Aktie [S.336]

  M_market:
    indexes: ["S&P500", "Nasdaq Composite", "DJIA", "NYSE Composite"]
    distribution_day:
      index_change_pct_lt: -0.2                # Rückgang MEHR als 0,2 % [S.210]
      volume_gt_prior_day: true
      also_count_stall_days: true              # Volumen höher, kaum Fortschritt [S.209; S.213]
    distribution_sell_threshold:
      count_range: [4, 6]
      window_weeks: [4, 5]                     # 5–6 in 4–5 Wo. → Cash [S.202]; 4 in 2–3 Wo. kann reichen [S.210]
      single_index_sufficient: true            # [S.210]
    follow_through_day:
      earliest_rally_day: 4                    # (selten 3) [S.220]
      strongest_days: [4, 7]
      volume_gt_prior_day: true                # immer
      volume_gt_avg_preferred: true            # "in most cases"
      min_gain_pct: null                       # ⚠ VAGE: "deutlich", nicht "barely 1.5 %"; Bsp. 2,1 % [S.220]
      day3_exception_each_day_gain_pct: [1.5, 2.0]
    intermediate_correction_pct: [8, 12]       # [S.199; S.212]; im 1.–2. Bull-Jahr bis 15 [S.224]
    bear_market_duration_months: [3, 9]        # selten 12–36 [S.122]
    rally_attempt_fail_signs:
      low_volume_on_days: [3, 4, 5]
      retrace_less_than_fraction_of_decline: 0.5
    fed_rate_hikes_warning_count: 3            # [S.227]

  base_patterns:                  # Details §5
    min_base_weeks_general: 7     # 7–8 Wochen [S.146; S.304]
    cup_with_handle:
      duration_weeks: [7, 65]     # meist 12–26 (3–6 Monate) [S.112]
      depth_pct: [12, 33]         # bis 40–50 in schweren Bärenmärkten [S.112–113]
      prior_uptrend_min_pct: 30   # [S.112; IMG_0595]
      handle_min_weeks: 1         # meist >1–2 [S.116]
      handle_max_depth_pct: 12    # 8–12 % normal (Bull) [S.116; IMG_0599]
      handle_in_upper_half: true
      handle_above_10w_ma: true
      handle_drifts_down: true    # kein Wedging nach oben
      pivot: "handle_high + 0.10"  # ⚠ +$0.10 = Konvention, nicht im Buch
    double_bottom:
      second_low_undercuts_first: true  # um ca. 1–2 Punkte [S.123]
      pivot: "middle_peak_of_W (C) or handle_high (E)"
    flat_base:
      min_weeks: 5                # 5–6 [S.127]
      max_depth_pct: 15           # 10–15
      prior_advance_min_pct: 20
    square_box:
      duration_weeks: [4, 7]
      depth_pct: [10, 15]         # [S.128]
    high_tight_flag:
      prior_run_pct: [100, 120]   # in 4–8 Wochen [S.131; IMG_0657]
      prior_run_weeks: [4, 8]
      flag_weeks: [3, 5]
      flag_depth_pct: [10, 25]
    ascending_base:
      pullbacks: 3
      pullback_depth_pct: [10, 20]
      higher_lows: true
      duration_weeks: [9, 18]     # Beispiele 11–14 [S.138]
      buy: "first new high after 3rd pullback"
    base_on_base: "breakout fails to gain 20–30 % in bear leg; 2nd base right above 1st"  # [S.136]
    max_index_correction_multiple: 2.5     # tiefer = wide & loose [S.113]
    late_stage_failure_rate_4th: 0.8       # bis 80 % [S.268]

  entry:
    breakout_volume_min_pct_above_avg: 40  # 40–50 % [S.117; S.185]; Regel 11: 50 % [S.425]
    breakout_volume_rule_pct: 50
    avg_volume_lookback_days: 50           # IBD Volume % Change [S.349]; S.184 nennt 3 Monate
    max_chase_above_pivot_pct: 5           # kein Kauf/Pyramidisieren >5 % [S.258; S.261]
    absolute_max_above_pivot_pct: 10       # 5–10 % = zu spät [S.118; S.176]
    pyramid_first_add_trigger_pct: [2.0, 3.0]   # [S.257; S.259: 2–2,5; S.275: 2–3]
    pyramid_adds_count: [1, 2]
    pyramid_add_size: "each smaller than previous"
    breakout_pullback_to_pivot_frequency: [0.4, 0.6]  # normal [S.73; S.261]

  exit_loss:
    max_loss_pct: 8                        # 7–8 %, ohne Ausnahme [S.242; S.425 R12]
    max_loss_pct_low: 7
    target_avg_loss_pct: [5, 6]
    early_cut_when_bought_near_pivot_pct: [4, 5]   # [S.261]
    bear_market_max_loss_pct: 3            # [S.240; S.270]
    bearish_conditions_max_loss_pct: [3, 4] # [S.243]
    alt_split_stop: {half_at_pct: 5, rest_at_pct: 10}  # Astrop-Variante [S.242]
    options_max_loss_pct: [20, 25]         # [S.290]
    short_max_loss_pct: 8                  # [S.286]
    breakeven_rule_trigger_gain_pct: 15    # ab ~+15–20 % nie wieder in Verlust laufen lassen [S.271]

  exit_profit:
    standard_take_profit_pct: [20, 25]     # [S.240; S.258]
    take_profit_options_pct: [50, 75]      # [S.290]
    bear_market_take_profit_pct: [10, 15]  # [S.240; S.270]
    eight_week_rule:
      trigger_gain_pct: 20
      trigger_within_weeks: 3              # 1, 2 oder 3 Wochen ab Pivot
      hold_weeks_from_buy: 8
    climax_top: see SELL-01..SELL-09
    pe_expansion_sell_pct: 100             # KGV seit Base-Breakout +100 % [S.250]
    price_target_pe_multiplier: 2.0        # (1,3 bei Schwab-Bsp. 2,3) [S.167]

  exit_signals:                            # §7.3–7.5
    extended_min_weeks_early_stage: 18     # SELL-03: "extended" ab 18 Wochen aus 1st/2nd-stage-Base [S.263]
    extended_min_weeks_late_stage: 12      # bzw. 12 Wochen aus Late-stage-Base [S.263]
    climax_up_days: [[7, 8], [8, 10]]      # SELL-04: 7 von 8 bzw. 8 von 10 Tagen up [S.263]
    above_200d_ma_pct: [70, 100]           # SELL-10: Kurs 70–100 %+ über der 200-Tage-Linie [S.264]
    decline_from_peak_check_pct: 8         # WEAK-05: ab −8 % vom Peak prüfen [S.268–269]
    decline_from_peak_sell_pct: [12, 15]   # Verkauf erwägen > 12 bzw. 15 %
    dull_after_weeks: 13                   # PROFIT-09: nach 13 Wochen ohne Bewegung Verkauf erwägen [S.270]

  portfolio:
    max_positions_by_capital_usd:
      "<=3000": 2
      "5000-20000": 3
      "20000-200000": [4, 5]
      ">1000000": [6, 7]                   # max ~10 [S.275]
    cash_on_top_signal_min_pct: 25         # [S.208]
    options_max_portfolio_pct: [10, 15]    # [S.289]; Regel 17: 5–10 [S.425]
    short_max_portfolio_pct: [10, 15]      # [S.286]
    futures_max_risk_per_position_pct: 5   # [S.299]
    margin_only_in: "first 2 years of new bull market, after 1–2 yrs experience"
    review_frequency: "monthly or quarterly ranking by % change"   # [S.249]
```

---

## 2. Gesamtablauf (Pipeline-Skizze für das System)

```
1. MARKET_STATE   (§3, M)    → confirmed_uptrend | uptrend_under_pressure | correction
2. UNIVERSE       (§1 universe) → Preis-, Volumen-, Listing-Filter
3. FUNDAMENTALS   (§4: C, A, N, S, L, I) → Score/Pass
4. GROUP_RANK     (§8)       → Top-Gruppen / Sektoren mit neuen Hochs
5. BASE_DETECTION (§5)       → Mustertyp, Pivot, Validität, Stage
6. ENTRY_TRIGGER  (§6)       → Preis ≥ Pivot, ≤ Pivot+5 %, Volumen ≥ +40–50 %, M ≠ correction
7. POSITION_MGMT  (§7, §10)  → Sizing, Pyramiding, Stops
8. EXIT_ENGINE    (§7)       → Loss-Stop, 20–25 %-Ziel, 8-Wochen-Regel, Climax-/Breakdown-Signale
9. REVIEW         (§10)      → Rangfolge nach Performance; schwächste zuerst verkaufen
```

---

## 3. M – Marktrichtung (wichtigster Filter: 3 von 4 Aktien folgen dem Markt) [S.199, S.371]

### 3.1 Distribution Days und Markt-Top
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| M-01 | MUST | **Distribution Day:** Ein Hauptindex schließt im Minus, der Rückgang ist **> 0,2 %**, und das Volumen liegt **über dem Vortag**. | S.210 |
| M-02 | SHOULD | **Stall Day** (ebenfalls Distribution): höheres Volumen als am Vortag, aber Stagnation bzw. deutlich kleinerer Anstieg als am Vortag. „Heavy volume without further price progress up.“ | S.209, S.213 |
| M-03 | MUST | **5–6 Distribution Days in 4–5 Wochen** → verkaufen und Cash erhöhen. | S.202 |
| M-04 | SHOULD | 4 klar erkannte Distribution Days in 2–3 Wochen können schon reichen. Bei einem erneuten Anlauf auf neue Hochs kann sich die Distribution über bis zu 6 Wochen verteilen. | S.210 |
| M-05 | MUST | **Ein einziger Index reicht** als valides Signal (S&P 500, Nasdaq, Dow oder NYSE Composite). | S.210 |
| M-06 | MUST | Beim ersten klaren Topsignal **mindestens 25 % Cash**, Margin abbauen und keine Neukäufe von Breakouts. | S.208, S.271 |
| M-07 | HINT | Weitere Topsignale: Leader brechen aus 3rd/4th-stage-Bases aus; Low-priced-/Laggard-Aktien führen; eigene letzte 4–5 Käufe bringen keinen Gewinn; Leader zeigen Climax-Tops; Top-Reversal (neues Index-Hoch, Schluss am Tagestief), oft am 3.–9. Rally-Tag. | S.213, S.217–218 |
| M-08 | HINT | Markt-Tops kommen oft **5–7 Monate nach dem letzten großen Kaufpunkt** der Leader bzw. Indizes. | S.218 |
| M-09 | HINT | Nach 2+ Bull-Jahren: Kaufinteresse an defensiven Gruppen (Gold, Tabak, Food, Versorger) ist ein mögliches Top-Signal. Anhaltende Schwäche im Utility-Index deutet auf steigende Zinsen hin. | S.232, S.339 |
| M-10 | HINT | **Fed:** 3 aufeinanderfolgende signifikante Zinserhöhungen (Discount/Fed Funds) haben historisch oft Bärenmärkte eingeleitet. Das ist kein Primärindikator. | S.227–229 |
| M-11 | HINT | Nach 2+ Bull-Jahren und mehreren scharfen Korrekturen: Indizes mit hohem Volumen ohne Aufwärtsfortschritt = Frühwarnung für einen Bärenmarkt. | S.224 |

### 3.2 Boden, Rally-Versuch und Follow-Through Day (FTD)
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| M-20 | MUST | **Rally Day 1:** Der Index schließt höher nach einem Rückgang (früher am Tag oder am Vortag). Ausnahme: ein Down-Tag mit hohem Volumen, der in der oberen Hälfte der Tagesspanne schließt. | S.220 |
| M-21 | MUST | **FTD:** frühestens am **4. Rally-Tag**. Ein Hauptindex steigt **kräftig**, und das Volumen liegt **über dem Vortag** (meist auch über dem Durchschnitt). Die stärksten FTDs kommen an Tag 4–7. | S.220 |
| M-22 | ⚠ VAGE | FTD-Mindestanstieg: Früher galt 1 %, heute wurde er „signifikant angehoben“ (ohne Zahl). „Barely up 1½ %“ gilt als **zu wenig**; das Beispiel von 1998 hatte +2,1 %. | S.220 |
| M-23 | SHOULD | FTD an Tag 3 nur, wenn Tag 1, 2 und 3 jeweils ca. **+1,5 bis 2 % oder mehr** bei hohem Volumen bringen. | S.220 |
| M-24 | MUST | **Ohne FTD hat noch kein neuer Bullenmarkt begonnen.** Der FTD ist die Erlaubnis, schrittweise Qualitätsaktien aus soliden Bases zu kaufen. | S.221; IMG_0597 |
| M-25 | HINT | Ein FTD kann scheitern (Absturz auf hohem Volumen in den Tagen danach). Ein Pullback nach dem FTD macht ihn nicht ungültig, besonders wenn der Test über den jüngsten Intraday-Tiefs hält. | S.220 |
| M-26 | HINT | Rund 2 von 3 FTDs funktionieren. | IMG_0585 |
| M-27 | SHOULD | **Schwache Rally:** Am 3., 4. oder 5. Tag steigt der Index bei **geringerem Volumen als am Vortag**, mit kaum Fortschritt, oder er holt **weniger als 50 %** des Rückgangs vom Intraday-Hoch zurück → weiter verkaufen bzw. draußen bleiben. | S.210–211 |
| M-28 | HINT | Bärenmarkt: typischerweise 3 Abwärtsbeine (auch 4–5), unterbrochen von Scheinrallys. Er endet meist, während die Wirtschaft noch schwach ist und die News schlecht sind. | S.203, S.219, S.224 |
| M-29 | HINT | Neue Leader brechen in den **ersten 3–4 Wochen** nach der Marktwende aus. Breakouts kommen etwa 13 Wochen lang Woche für Woche. | S.190 |
| M-30 | HINT | Sekundärindikatoren: Put/Call-Ratio etwas über 1,0 fiel mit Böden zusammen; % bärischer Advisors (Kontraindikator); Short-Interest-Spitzen am Boden; A/D-Linie, die in einer Rally hinterherhinkt = fragil; Upside/Downside-Volume als 10-Wochen-Durchschnitt (Divergenzen). Alle sind **nachrangig** gegenüber Preis und Volumen der Indizes. | S.225–232 |
| M-31 | HINT | Verzerrungen um Optionsverfall und zum Jahreswechsel (Dezember bis Anfang Februar); der Januar-Effekt ist unzuverlässig. | S.384 |
| M-32 | HINT | Schlechte News und der Markt ignoriert sie = Stärke. Gute News und der Markt gibt nach = Schwäche. | S.384 |

### 3.3 Bärenmarkt-Modus
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| M-40 | MUST | **Im Bärenmarkt keine Breakouts kaufen** (die meisten scheitern). | S.151, S.271 |
| M-41 | SHOULD | Wer im Bärenmarkt dennoch kauft: Gewinne bei **+10–15 %** mitnehmen, Verluste bei **3 %** schneiden. | S.240, S.270 |
| M-42 | HINT | Muster im Bärenmarkt: zu tief, wide & loose, 3rd/4th stage, Handle in der unteren Hälfte, V-Form ohne Handle, fallende RS-Linie. | S.151 |

---

## 4. Fundamentale Auswahl: C · A · N · S · L · I

### 4.1 C – Current Quarterly EPS & Sales
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| C-01 | MUST | Quartals-EPS gegen das **gleiche Quartal des Vorjahres** vergleichen (nie gegen das Vorquartal). | S.155 |
| C-02 | MUST | Q-EPS-Wachstum **≥ 18–20 %** (absolutes Minimum). Bevorzugt ≥ 25–30 %, im Bullenmarkt 40–500 %. | S.156, S.424 R3 |
| C-03 | SHOULD | Die **letzten 2–3 Quartale** stark. Die besten Firmen liegen bei +100 bis +500 %. | S.160, S.424 |
| C-04 | MUST | **Einmalige/außerordentliche Gewinne** (z. B. Immobilienverkauf) herausrechnen. | S.156 |
| C-05 | AVOID | Flache oder fallende aktuelle Q-EPS; +5–10 % reichen nicht. | S.154 |
| C-06 | SHOULD | **EPS-Beschleunigung** irgendwann in den letzten ~10 Quartalen (z. B. von 15 % auf 40–50 %). | S.157–158 |
| C-07 | SHOULD | **Umsatz:** letztes Quartal ≥ +25 % ODER beschleunigtes Umsatzwachstum in den letzten 3 Quartalen. | S.158, S.424 R4 |
| C-08 | HINT | Beschleunigung von **Umsatz UND EPS** in den letzten 3 Quartalen ist besonders stark → nicht vorschnell verkaufen. | S.158 |
| C-09 | AVOID | EPS steigt deutlich bei kaum Umsatzwachstum (z. B. EPS +24/+75/+268 %, Umsatz +5 %) = Kostensenkung, nicht nachhaltig. | S.158 |
| C-10 | SHOULD | After-tax-Marge des letzten Quartals verbessert sich und liegt nahe ihrem Rekord. | S.158, S.424 R6 |
| C-11 | HINT | **Earnings Deceleration:** 2 Quartale in Folge mit einem Rückgang der Wachstumsrate um ca. **2/3** (z. B. 100 % → 30 %, 50 % → 15 %) = Warnsignal bzw. Verkaufsgrund. | S.159, S.270 |
| C-12 | HINT | Trailing-12-Monats-EPS sollte bei den besten Firmen jedes Quartal neue Hochs machen. | S.159 |
| C-13 | SHOULD | Mindestens eine weitere Aktie derselben Gruppe mit starken Earnings (Gruppenbestätigung). | S.159 |
| C-14 | HINT | Konsensschätzungen für die nächsten Quartale positiv; Upgrades und Earnings Surprises verfolgen. Für die Nachbar-Quartale prüfen, ob die Vorjahreswerte ungewöhnlich hoch oder niedrig waren (Basiseffekt). | S.157–158 |
| C-15 | HINT | Spät im Bullenmarkt können Leader toppen, **obwohl** die Q-EPS bei +100 % liegen. | S.157, S.218 |

### 4.2 A – Annual Earnings
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| A-01 | MUST | Jährliches EPS **in jedem der letzten 3 Jahre gestiegen**. | S.161 |
| A-02 | SHOULD | Jährliche EPS-Wachstumsrate **≥ 25 %** (25/50/100 %+). Median der Gewinner: 36 %. | S.161, S.424 R2 |
| A-03 | SHOULD | Konsens für das nächste Jahr ≥ +25 %. | S.424 R2 |
| A-04 | HINT | 1 Minusjahr in 5 ist akzeptabel, wenn das Folgejahr ein neues Rekord-EPS bringt. | S.162 |
| A-05 | MUST | **ROE ≥ 17 %**; Top-Firmen 25–50 %. Bei zu niedrigem ROE muss die Pretax-Marge stark sein. | S.162, S.233 |
| A-06 | HINT | Cash Flow je Aktie ≥ 20 % über EPS (viele Wachstumsaktien). | S.162 |
| A-07 | HINT | **Earnings Stability** (1–99, niedrig = stabil): Wachstumsaktien meist < 20–25; > 30 = zyklisch. | S.163 |
| A-08 | MUST | **A und C müssen beide erfüllt sein.** 3-Jahres-Wachstum 30 %, aber letzte Quartale nur 10–15 % = reife Aktie → meiden. | S.165 |
| A-09 | SHOULD | **Turnaround-Kriterien:** jährliches EPS-Wachstum ≥ 5–10 % UND 2 Quartale scharfe Erholung (1 Quartal, wenn sehr dramatisch), die die TTM-EPS auf bzw. nahe ein neues Hoch heben. | S.164 |
| A-10 | SHOULD | **IPO ohne 3-Jahres-Historie:** große EPS- und noch größere Umsatzanstiege über die letzten 5–6 Quartale; 1–2 Gewinnquartale reichen nicht. | S.166 |
| A-11 | HINT | 3 von 4 großen Gewinnern sind Growth-Aktien, 1 von 4 sind Zykliker bzw. Turnarounds. | S.164 |

### 4.3 KGV / Bewertung (kein Selektionskriterium)
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| PE-01 | AVOID | **Nicht wegen eines niedrigen KGV kaufen**, und im Bullenmarkt nicht wegen eines hohen KGV ausschließen. Das KGV ist eine Folge, keine Ursache. | S.166–168, S.425 R8 |
| PE-02 | HINT | Referenzwerte: Durchschnittliches KGV der Gewinner beim Breakout 1953–85 ca. 20 (Expansion um ca. 125 % auf ~45); 1990–95 ca. 36 (bis 80+). Typisch 25–50 beim Kauf, 60–115 am Top. | S.166 |
| PE-03 | SHOULD | **Kursziel (6–18 Monate)** = EPS-Schätzung in 2 Jahren × (KGV beim Base-Breakout × ~2,0). | S.167 |
| PE-04 | HINT | Growth-Aktie verkaufen, wenn das KGV seit dem Breakout aus der Initial-Base um ≥ 100 % gestiegen ist. | S.250 |
| PE-05 | AVOID | Nicht wegen eines hohen KGV shorten. | S.170, S.289 |

### 4.4 N – New
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| N-01 | SHOULD | Neues Produkt bzw. neue Dienstleistung, neues Management oder neue Branchenbedingungen (> 95 % der Gewinner). | S.171 |
| N-02 | MUST | Kaufen, wenn die Aktie aus einer **soliden Base** in ein **neues Hoch** (oder knapp davor) ausbricht, bei **steigendem Volumen**. | S.176, S.178 |
| N-03 | AVOID | Aktien auf der New-Low-Liste. Das „Great Paradox“: Was zu hoch aussieht, steigt meist weiter; was billig aussieht, fällt meist weiter. | S.174, S.176 |

### 4.5 S – Supply & Demand
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| S-01 | HINT | Bei sonst gleichen Faktoren performen Aktien mit weniger ausstehenden Aktien bzw. kleinerem Float besser. Jede Marktkapitalisierung ist zulässig. | S.180, S.233 |
| S-02 | SHOULD | Management-Besitz: ≥ 1–3 % bei großen Firmen, mehr bei kleinen. | S.181, S.425 R18 |
| S-03 | SHOULD | Konsequente Aktienrückkäufe (10 % = groß; angekündigte 5–10 % sind positiv). | S.183, S.426 R22 |
| S-04 | HINT | Niedrige oder fallende Debt/Equity; Wandelanleihen = Verwässerungsrisiko. | S.184 |
| S-05 | HINT | **Splits:** 2:1 oder 3:2 sind ok; 3:1 oder 5:1 sowie ein 2. Split innerhalb von 1–2 Jahren sind Top-Warnungen. Nur 18 % der Gewinner hatten im Jahr vor dem Lauf einen Split. | S.182–183 |
| S-06 | MUST | Volumen-Bewertung: Tagesvolumen in % des Durchschnitts. Im Pullback soll das Volumen austrocknen, in der Rally steigen. | S.184 |
| S-07 | SHOULD | Mittlere bis große Aktien: Ø 500.000 bis 5 Mio. Aktien pro Tag. Eigene Bestände: Ø Tagesvolumen „mehrere hunderttausend“ oder mehr. | S.412, S.425 R10 |

### 4.6 L – Leader or Laggard
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| L-01 | MUST | **RS Rating ≥ 80**, im Bullenmarkt ≥ 85. Gewinner hatten vor dem Lauf im Schnitt RS 87; meist ≥ 90 kurz vor dem Breakout aus der 1./2. Base. | S.189, S.344, S.425 R9 |
| L-02 | AVOID | RS < 70 (Laggard); keine Aktien mit RS in den 40ern bis 60ern. | S.189 |
| L-03 | SHOULD | Die beste der Top-2–3-Aktien einer starken Gruppe (höchstes EPS-/Umsatzwachstum, ROE, Margen, stärkste Kursaktion). | S.186–187 |
| L-04 | AVOID | Sympathy Plays (billigerer Nachzügler derselben Gruppe). | S.187 |
| L-05 | HINT | **RS-Linie:** fällt sie seit ≥ 7 Monaten oder ≥ 4 Monate lang scharf → verkaufen erwägen. Eine RS-Linie auf neuem Hoch beim Breakout ist typisch für Gewinner. | S.189; S.314–317 |
| L-06 | HINT | In Marktkorrekturen fallen Wachstumsaktien normal **1,5–2,5×** so stark wie der Index. Die besten fallen am wenigsten. Eine Aktie mit −35 bis −40 % bei einem Index von −10 % ist ein Warnsignal. | S.113, S.190 |
| L-07 | HINT | **Divergenz:** Der Index macht ein neues Tief, die Aktie hält über ihrem vorherigen Tief = Stärke (Leader-Kandidat). | IMG_0593, S.71, S.185, S.404 |
| L-08 | HINT | Abnormale Stärke an starken Markt-Down-Tagen = Hinweis auf einen Leader. | S.192 |
| L-09 | HINT | Composite Rating ≥ 80 als Startfilter, im Bullenmarkt ≥ 90. | S.233, S.348 |

### 4.7 I – Institutional Sponsorship
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| I-01 | SHOULD | Mindestens ~**20** institutionelle Eigner (bei kleinen oder neuen Firmen weniger). | S.193 |
| I-02 | MUST | **Steigende Anzahl** institutioneller Eigner in den letzten Quartalen. | S.194, S.198 |
| I-03 | SHOULD | Mindestens 1–2 überdurchschnittlich performende Fonds haben im letzten Berichtsquartal gekauft. | S.194, S.425 R14 |
| I-04 | HINT | **Overowned** (sehr viele Institutionen, z. B. > 1.000) = Abgaberisiko. | S.196 |
| I-05 | HINT | Ideensuche: Top-2–3-Neukäufe (in $) der besten ~10 Wachstumsfonds im letzten Quartal, danach CAN SLIM und Chart prüfen. Fondsberichte erscheinen ~6 Wochen nach Quartalsende. | S.195, S.198 |

---

## 5. Chartmuster (Bases) und Kaufpunkte

### 5.1 Allgemeine Base-Regeln
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| B-01 | MUST | Vor jeder Base ein klarer **Aufwärtstrend von ≥ 30 %**, mit steigender RS und zeitweise deutlich erhöhtem Volumen. | S.112; IMG_0595 |
| B-02 | MUST | Mindestdauer: ca. **7–8 Wochen** (Ausnahmen: Flat Base 5–6 Wochen, High Tight Flag). **1-, 2- und 3-Wochen-„Bases“ sind keine Bases.** | S.146, S.304; IMG_0640, IMG_0642 |
| B-03 | MUST | Base-Zählung beginnt mit der **ersten Woche, die tiefer schließt** (Punkt A). | IMG_0568 |
| B-04 | SHOULD | Bases bilden sich zu 80–90 % durch Korrekturen im Gesamtmarkt. | S.111 |
| B-05 | SHOULD | **Tightness:** mehrere Wochen mit kleiner Wochen-Range und Schlusskursen nahe der Vorwoche („3 weeks tight“, „4 weeks tight“). Weite Wochen-Ranges in jeder Woche = fehleranfällig (läuft 5–15 % hoch, dann bricht sie ein). | S.117, S.159 |
| B-06 | SHOULD | **Volume Dry-up:** 1–2 Wochen dramatisch niedriges Volumen am Base-Tief und in den letzten Handle-Wochen. | S.118; IMG_0594 |
| B-07 | SHOULD | Mehr Up-Wochen mit überdurchschnittlichem Volumen als Down-Wochen mit überdurchschnittlichem Volumen innerhalb der Base. | S.119 |
| B-08 | AVOID | Korrekturen > **2,5× des Index-Rückgangs** = wide & loose. Bullenmarkt-Korrekturen > 40–50 % = höhere Fehlerquote. Neue Hochs nach > 50 % Drawdown scheitern oft 5–15 % über dem Breakout. | S.113 |
| B-09 | AVOID | **V-Form** gerade vom Boden in neue Hochs ohne Pullback oder Handle; eine „straight up“-Bewegung ohne Base (z. B. +83 %). | S.113; IMG_0599 |
| B-10 | AVOID | Base, in der der Großteil der Preisarbeit in der **unteren Hälfte** oder **unter der 200-Tage-Linie** liegt. | IMG_0633; S.269 |
| B-11 | AVOID | Fallende RS-Linie während der Base; viel Volumen auf Down-Wochen. | S.140, S.151 |
| B-12 | HINT | **Stage-Zählung:** 1st- und 2nd-stage-Bases sind am besten. 3rd stage ist fraglich, 4th stage scheitert zu bis zu 80 %. Unterschreitet eine neue Base das Tief der vorherigen Base, beginnt die Zählung wieder bei 1. | S.268; IMG_0579 |
| B-13 | HINT | **Overhead Supply:** Viel Angebot in jüngster Zeit (frühere Hochs/Verlustzonen) → meiden. Supply, der älter als 2 Jahre ist, ist schwächer. Eine Aktie am Allzeithoch hat keinen Overhead Supply. | S.149–150 |
| B-14 | AVOID | Schabacker-Muster (Dreiecke, Coils, Pennants), Triple Bottoms und Head-and-Shoulders-Bottoms sind unzuverlässig bzw. schwach. | S.146, S.148 |

### 5.2 Cup with Handle (häufigstes Muster) [S.112–118]
- **Dauer:** 7–65 Wochen, meist 3–6 Monate.
- **Tiefe** (Cup-Hoch → Cup-Tief): ca. 12–15 % bis ~33 %. Nach schweren Bärenmärkten auch 40–50 %+ (2009 sogar 50–75 %).
- **Boden:** gerundetes „U“, kein „V“.
- **Handle:**
  - Dauer meist > 1–2 Wochen (1999 gab es bei volatilen Tech-Werten 1–2 Wochen).
  - **Drift nach unten** entlang der Tiefs, idealerweise mit Shakeout unter ein früheres Handle-Tief gegen Ende.
  - **Tiefe 8–12 %** vom Handle-Hoch (im Bullenmarkt); ~20 % = zu weit (Ausnahme: sehr große Cups nach einem Bärenmarkt).
  - Liegt in der **oberen Hälfte** der Gesamtbase und **über der 10-Wochen-Linie**.
  - Volumen trocknet im Handle aus und soll nicht steigen.
  - AVOID: Handle, der nach oben „wedged“ (steigende Tiefs) oder seitwärts ohne Shakeout läuft.
- **Cups ohne Handle:** etwas höhere Fehlerquote, aber möglich.
- **Pivot / Kaufpunkt:** das **Hoch des Handles**. Es liegt meist 5–10 % **unter** dem alten Base-Hoch; wer auf das alte Hoch wartet, kauft zu spät.
- **Frühe Variante:** Abwärtstrendlinie vom absoluten Peak über den Peak des Handle-Beginns ziehen; Kauf beim Bruch (nur für Erfahrene).

### 5.3 Double Bottom („W“) [S.123–124]
- Das 2. Tief **erreicht oder unterschreitet** das 1. Tief, fast immer um **1–2 Punkte** (Shakeout). **Kein Undercut = fehleranfällig.** [IMG_0655]
- Tiefe und Dauer ähnlich wie beim Cup.
- **Pivot = Hoch des Mittel-Peaks (C)** des W, etwas unter dem Base-Hoch. Mit Handle: **Pivot = Hoch des Handles (E)**.
- Punktnotation: A Base-Start, B Tief 1, C Mitte, D Tief 2, E Handle-Hoch, F Handle-Tief.

### 5.4 Flat Base [S.127]
- Meist eine **2nd-stage-Base** nach ≥ +20 % aus einem Cup, Saucer oder Double Bottom.
- Seitwärts in enger Spanne, **≥ 5–6 Wochen**, Korrektur **≤ 10–15 %**.
- Zweite Chance, wenn der erste Breakout verpasst wurde. [S.128]

### 5.5 Square Box [S.128]
- Nach einem Anstieg aus Cup oder Double Bottom; **4–7 Wochen**, Korrektur meist **10–15 %**, boxförmig. Pivot = Box-Hoch.

### 5.6 Saucer with Handle [S.122]
- Wie Cup with Handle, aber länger gestreckt und flacher.

### 5.7 High Tight Flag (stärkstes, seltenstes Muster) [S.131; IMG_0657]
- Selten (1–2× pro Bullenmarktjahr); oft eine wenig bekannte Firma mit neuem Produkt.
- Kurs **+100–120 %** (oder mehr) in nur **4–8 Wochen**.
- Danach **3–5 Wochen** seitwärts mit nur **10–25 %** Korrektur.
- Kaufpunkt: neues Hoch aus der Flag bei steigendem Volumen. Riskant und schwer zu interpretieren.

### 5.8 Ascending Base [S.138]
- Mitten im Lauf nach einem Breakout; **3 Pullbacks von je 10–20 %**, jedes Tief höher als das vorherige (Pullbacks durch Marktschwäche); ca. 9–18 Wochen.
- **Kaufpunkt:** das erste neue Hoch nach dem 3. Pullback.

### 5.9 Base on Base [S.136; IMG_0580]
- Breakout in einer späten Bärenphase; die Aktie kann nicht die normalen 20–30 % steigen, weil der Markt erneut fällt. Eine zweite Base bildet sich direkt über der ersten, während der Index neue Tiefs macht. Die Aktie ist dann oft einer der ersten neuen Leader.
- Die spätere Base sollte enger sein als die frühere.

### 5.10 Spezialregeln
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| B-20 | ⚠ VAGE | **Livermore-Retracement:** Die Aktie unterschreitet ein Tief bzw. eine runde Marke und erholt sich um die Hälfte der Undercut-Punkte über das erste Tief = neuer Kaufpunkt (Price Co.: Tief 14,50, Kaufpunkt 16). | S.65 (IMG_0624) |
| B-21 | ⚠ VAGE | **„Shakeout + 3 rule“** (Chart-Annotation Express Scripts): Nach einer Shakeout-Zone unter Tief 1 entsteht der Kaufpunkt, wenn die Aktie sich **5 Punkte** über das Tief bei Punkt 1 erholt. Der Name sagt „+3“, der Annotationstext „5 points“ → als Parameter offenlassen. | S.407 |
| B-22 | HINT | Nach einem Shakeout: Steigt die Aktie mit **noch höherem Volumen** zurück über die 10-Wochen-Linie → **zurückkaufen** (auch höher). | IMG_0577, IMG_0641; S.312 |
| B-23 | HINT | Shakeout-Woche, die in der oberen Hälfte der Wochenspanne bei hohem Volumen schließt = Support. Eine Down-Woche mit (über)durchschnittlichem Volumen, aber nur geringem Preisrückgang (z. B. −1,6 %) = Support. | IMG_0667; S.404 |

---

## 6. Kaufregeln (Entry)

| ID | Typ | Regel | Quelle |
|---|---|---|---|
| BUY-01 | MUST | Nur kaufen, wenn **M = bestätigter Aufwärtstrend** (nach FTD). | S.221, S.376 |
| BUY-02 | MUST | Kauf beim **Breakout über das Pivot** einer korrekten Base. | S.118, S.258 |
| BUY-03 | MUST | **Volumen am Breakout-Tag ≥ +40–50 % über dem Durchschnitt** (Regel 11: ≥ 50 %). Leader oft +200 % bis +1.000 % (MSFT +545 %). | S.117, S.185, S.425 |
| BUY-04 | MUST | **Nicht mehr als 5 % über dem Pivot** kaufen oder nachkaufen; 5–10 % darüber = zu spät (der 8-%-Stop greift dann schon bei einer normalen Korrektur). | S.118, S.258, S.261 |
| BUY-05 | AVOID | Vor dem Pivot kaufen (premature) oder auf dem Weg nach unten kaufen (bottom fishing). | S.118, S.303 |
| BUY-06 | MUST | **Kein Averaging Down.** | S.247, S.304, S.426 R23 |
| BUY-07 | MUST | **Pyramiding:** Erster Nachkauf, sobald die Erstposition **+2–3 %** über dem Kaufpreis liegt (S.259: 2–2,5 %). 1–2 Nachkäufe, **jeder kleiner als der vorige**; nie mehr Stück zu höheren Preisen als zuvor; Durchschnittskosten niedrig halten. | S.63 (IMG_0622), S.257, S.259, S.275 |
| BUY-08 | SHOULD | Weitere Nachkäufe nur bei signifikantem Gewinn und **neuem Kaufpunkt aus einer korrekten Base**. | S.275 |
| BUY-09 | HINT | **Follow-up-Kaufpunkte:** 1. bis 3. Pullback zur 10-Wochen-Linie; Rückkehr über die 10-Wochen-Linie mit Volumenanstieg; „3 weeks tight“ (auch extended). | IMG_0581, IMG_0590, IMG_0608, IMG_0647 |
| BUY-10 | HINT | Im Watchlist-Workflow für jede Aktie Pivot und Ø-Tagesvolumen notieren. Trigger: Preis am Pivot UND erwartetes Tagesvolumen ≥ +50 % UND Markt positiv. | S.383 |
| BUY-11 | HINT | **Trefferquote nach Einstiegsart:** Kauf aus einem Abwärtstrend unter der 10-Wochen-Linie → 3–4 von 10 richtig; Kauf beim Breakout aus einer soliden Base nahe einem neuen Hoch → 6–7 von 10 richtig. | IMG_0586 |
| BUY-12 | HINT | **Normaler Pullback:** 40–60 % der Gewinner fallen nach dem Breakout auf oder knapp unter das Pivot zurück, selten > 8 % darunter. | S.73, S.261, IMG_0574 |
| BUY-13 | AVOID | Neue Hochs bei **niedrigem Volumen**; Breakout-Woche mit weniger Volumen. | IMG_0655, IMG_0658 |
| BUY-14 | SHOULD | **IPO:** nicht am ersten Tag kaufen. Sicherster Kauf beim Breakout aus der ersten Base nach dem IPO (Google: 5. Woche). | S.293–294 |

---

## 7. Verkaufsregeln (Exit)

### 7.1 Defensiv – Verluste begrenzen
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| LOSS-01 | MUST | **Jeden Verlust bei spätestens 7–8 % unter dem KAUFPREIS schneiden, ohne Ausnahme** und sofort (nicht auf den Schlusskurs warten). | S.242, S.244, S.425 R12 |
| LOSS-02 | SHOULD | Ziel: Ø-Verlust **5–6 %**. Wer nahe am Pivot gekauft hat, kann schon bei −4 bis −5 % schneiden. | S.242, S.261 |
| LOSS-03 | SHOULD | Bei bärischen Bedingungen bzw. Distribution oder wenn die Aktie nicht richtig agiert: früher schneiden (Stop **3–4 %**). | S.243 |
| LOSS-04 | HINT | Alternative (Astrop): die Hälfte bei −5 % verkaufen, den Rest bei −10 %. | S.242 |
| LOSS-05 | MUST | Ist ein Verlust trotzdem > 10 % geworden: **sofort** verkaufen. | S.244 |
| LOSS-06 | HINT | Hochvolatile Aktien (Halbleiter, Tech, 2–3× volatiler): eher schneller schneiden. | S.245 |
| LOSS-07 | MUST | Den Verkaufspreis **vor dem Kauf** festlegen und notieren. | S.250 |
| LOSS-08 | HINT | Mentale Stops sind echten Stop-Orders vorzuziehen (Sichtbarkeit für Market Maker); wer nicht beobachten kann, nutzt echte Stops. | S.209 |
| LOSS-09 | MUST | **Kein Trailing Stop**, der nachgezogen wird (er löst nahe dem Tief einer natürlichen Korrektur aus). Die Sell-Linie darf angehoben werden, bleibt aber **unter dem Tief der ersten normalen Korrektur**. | S.271 |
| LOSS-10 | MUST | **Breakeven-Regel:** Eine Aktie, die fast **+20 %** (bzw. ab ~+15 %) im Plus war, nie in den Verlust laufen lassen (Kauf 50, Hoch 60 → spätestens bei 50–51 raus). | S.271 |
| LOSS-11 | HINT | Kein Verlust sollte ≥ 6 Monate gehalten werden. Test: „Würde ich die Aktie heute zu diesem Preis kaufen?“ Nein → verkaufen. | S.241, S.276 |

### 7.2 Offensiv – Gewinne mitnehmen
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| PROFIT-01 | SHOULD | **Standard:** Gewinne bei **+20–25 %** nehmen, solange die Aktie noch steigt („sell on the way up“). Verhältnis Gewinn zu Verlust ~3:1. | S.240, S.254, S.258 |
| PROFIT-02 | MUST | **8-Wochen-Regel:** Steigt die Aktie **≥ +20 % innerhalb von 1–3 Wochen** nach dem Breakout aus einer korrekten Base → **mindestens 8 Wochen ab Kaufdatum halten** (keine Gewinnmitnahme), dann neu bewerten. | S.71 (IMG_0630), S.258, S.269, S.271 |
| PROFIT-03 | SHOULD | Nach 8 Wochen mit großem Gewinn (z. B. +33 % oder +73 %): durch den 1./2. Pullback zur 10-Wochen-Linie bzw. die erste 10–20-%-Korrektur halten oder weitere 8 Wochen halten. Ziel ist eine Haltedauer von 6–12 Monaten (Steuerfrist). | IMG_0647, IMG_0651; S.272 |
| PROFIT-04 | HINT | Nach dem Breakout gibt es in ~80 % der Fälle einen Pullback **zwischen der 2. und 6. Woche**; die 8-Wochen-Regel trägt darüber hinweg. | S.272 |
| PROFIT-05 | SHOULD | Keine Gewinnmitnahme in den ersten 8 Wochen eines Laufs, außer bei ernstem Ärger oder einem 2–3-wöchigen Climax-Run-up auf einen Split in einer Late-Stage-Base. | S.271 |
| PROFIT-06 | HINT | Ab +15 % liegt der Fokus auf den Gewinnmitnahme-Regeln. Mit gutem Gewinn im Bullenmarkt eine normale Korrektur von 10–15 % aushalten. Nicht verkaufen, nur weil die Aktie 7–8 % unter dem **Peak** liegt. | S.244, S.271 |
| PROFIT-07 | HINT | Drei Gewinne von +20/25/30 % compounded ergeben ≥ +100 %. | S.269 |
| PROFIT-08 | SHOULD | **Kursziel/KGV:** verkaufen, wenn das KGV seit dem Breakout ≥ +100 % gestiegen ist. | S.250 |
| PROFIT-09 | HINT | Wenn 13 Wochen nach dem Kauf keine Bewegung kommt (und der Stop nicht erreicht ist) → „dull/faulty“, verkaufen erwägen. | S.270 |

### 7.3 Climax-Top-Signale (nach langem Lauf) [S.263–264]
| ID | Signal | Bedingung |
|---|---|---|
| SELL-01 | Largest daily price run-up | Die Aktie ist extended (viele Monate nach dem Kaufpunkt) und schließt mit dem **größten Tagesanstieg seit Beginn des Laufs**. |
| SELL-02 | Heaviest daily volume | Tag mit dem **höchsten Volumen seit Beginn des Laufs** (oft das Top). |
| SELL-03 | Exhaustion gap | Die Aktie ist stark extended (**≥ 18 Wochen** aus einer 1st/2nd-stage-Base oder **≥ 12 Wochen** aus einer Late-stage-Base) und eröffnet mit einer **Gap über dem Vortagesschluss**, die hält (Bsp.: Close 50 = Tageshoch, Open 52, hält über 52). |
| SELL-04 | Climax top activity | Schneller Anstieg über **2–3 Wochen** (Wochenchart) oder an **7 von 8** bzw. **8 von 10** Tagen up (Tageschart). Die Wochen-Range ist fast immer **größer als in jeder Vorwoche** seit Beginn des Laufs. |
| SELL-05 | Railroad tracks | Zwei Wochen mit ähnlich großer Range und sehr hohem Volumen; die 2. Woche retraced die erste und schließt nur leicht im Plus = Distribution ohne Fortschritt. [S.263; IMG_0667] |
| SELL-06 | Signs of distribution | Nach langem Lauf: hohes Tagesvolumen **ohne weiteren Preisfortschritt**. |
| SELL-07 | Stock split | Die Aktie steigt in 1–2 Wochen **+25–50 %** auf einen Split; ein extended Kurs plus Split-Ankündigung ist oft ein Verkaufsgrund. |
| SELL-08 | Consecutive down days | Das Verhältnis aufeinanderfolgender Down- zu Up-Tagen kippt (z. B. 4–5 Tage down, 2–3 Tage up). |
| SELL-09 | Upper channel line | Bruch **über** die obere Kanallinie. Kanal: Linie durch die Tiefs plus eine Parallele durch 3 Hochs der letzten 4–5 Monate. |
| SELL-10 | 200-day MA extension | Kurs **70–100 %+ über der 200-Tage-Linie** (vom Autor selten genutzt). |
| SELL-11 | Island top | Gap up, und die Aktie schließt in der Mitte der Spanne. [S.267] |
| SELL-12 | Selling on the way down | Wer nicht früh verkauft hat: Nach dem ersten Breakdown folgt oft ein Rebound, und das ist die Chance zum Verkauf. |

### 7.4 Schwache Aktion und Low Volume [S.268–269]
| ID | Signal | Bedingung |
|---|---|---|
| WEAK-01 | New highs on low volume | Steigender Preis bei fallendem Volumen. |
| WEAK-02 | Closing at/near day's low | Mehrere Tage Schluss am bzw. nahe dem Tagestief (der Tagesgewinn wird voll abgegeben). |
| WEAK-03 | 3rd/4th-stage base | Verkaufen bei einem neuen Hoch aus einer 3rd- oder 4th-stage-Base (bis zu 80 % der 4th-stage-Bases scheitern). |
| WEAK-04 | Poor rally | Nach dem ersten schweren Verkauf nahe dem Top: Erholung bei schwächerem Volumen bzw. mit wenig Preis-Erholung → am **2. oder 3. Tag** der Rally verkaufen. |
| WEAK-05 | Decline from peak | Ab ca. −8 % vom Peak prüfen, ob es eine normale Korrektur von 8–15 % ist. Verkauf erwägen bei > **12 % bzw. 15 %**. |
| WEAK-06 | Poor RS | RS Rating < **70**. |
| WEAK-07 | Lone Ranger | Keine bestätigende Stärke anderer wichtiger Mitglieder der Gruppe. |
| WEAK-08 | Earnings deceleration | 2 Quartale in Folge mit einer Verlangsamung um ca. 2/3 der vorherigen Rate (siehe C-11). [S.270] |
| WEAK-09 | Publicity | Verkaufen bei überschwänglicher Publicity bzw. Titelstory nach einem großen Lauf. [S.270] |

### 7.5 Support-Bruch (Wochenschluss unter etablierten Linien) [S.269]
| ID | Signal | Bedingung |
|---|---|---|
| BRK-01 | Long-term uptrend line | **Wochenschluss** unter der langfristigen Aufwärtstrendlinie oder Bruch einer Support-Zone bei überwältigendem Volumen. Die Trendlinie muss **≥ 3 Intraday-/Intraweek-Tiefs** über mehrere Monate verbinden. |
| BRK-02 | Greatest one-day drop | Größter Tagesrückgang seit Beginn des Laufs (nach extended Lauf), wenn er durch andere Signale bestätigt wird. |
| BRK-03 | Heavy weekly volume | Kursrückgang bei dem **größten Wochenvolumen seit mehreren Jahren**. |
| BRK-04 | 200-day MA turns down | Die 200-Tage-Linie dreht nach langem Anstieg nach unten. |
| BRK-05 | Living below 10-week MA | Nach langem Lauf ein Schluss unter der 10-Wochen-Linie, und **8–9 Wochen in Folge** kein Wochenschluss darüber. |
| BRK-06 | Close below 10-week MA on volume | Wochenschluss unter der 10-Wochen-Linie bei Volumenanstieg (nach großem Lauf). [IMG_0582; S.336] |

### 7.6 Ausnahme: Big-Leader-Schutz
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| HOLD-01 | MUST | Einen Marktführer mit institutioneller Unterstützung, der **+20 % in 1–3 Wochen** ab Pivot einer korrekten Base gelaufen ist, **nicht** bei +25/30 % verkaufen, sondern nach PROFIT-02/03 halten. | S.269 |
| HOLD-02 | SHOULD | Echte CAN-SLIM-Leader durch den 1.–2. Pullback zur oder knapp unter die 10-Wochen-Linie halten. | S.272 |
| HOLD-03 | HINT | Falsch ausgestoppt und die Aktie erholt sich über die 10-Wochen-Linie bei Volumen → **zurückkaufen**, auch höher. | IMG_0577, IMG_0641; S.312 |

---

## 8. Industriegruppen und Sektoren [S.323–339]

| ID | Typ | Regel | Quelle |
|---|---|---|---|
| G-01 | HINT | ~**37 %** der Kursbewegung einer Aktie stammen aus ihrer Industriegruppe, weitere **12 %** aus dem Sektor (≈ 50 % gesamt). | S.323 |
| G-02 | SHOULD | Bevorzugt Aktien aus den **Top-20-Gruppen** bzw. den **Top 10 %** der 197 Subgruppen (Ranking nach 6-Monats-Kursperformance). **Nie** etwas aus den **Bottom 20** besitzen. | S.324, S.361, S.424 R7 |
| G-03 | SHOULD | Oder aus den **Top-6+-Sektoren** der täglichen New-High-Liste (Sektoren mit den meisten neuen Hochs). | S.325, S.424 R7 |
| G-04 | HINT | **Industry Group RS Rating** A+ bis E; A+/A/A− = Top 24 %. | S.325 |
| G-05 | MUST | **Gruppenbestätigung:** Keine Aktie kaufen, deren Stärke nicht von **≥ 1** anderen wichtigen Aktie derselben Gruppe bestätigt wird (Ausnahme: wirklich einzigartige Firma). | S.336 |
| G-06 | HINT | Eine neue Leader-Gruppe zeigt sich an ungewöhnlicher Stärke in 1–2 Nasdaq-Aktien plus einer NYSE-Aktie derselben Gruppe. | S.331 |
| G-07 | SHOULD | **Wash-over:** Wenn 1–2 wichtige Aktien einer Gruppe nach einem großen Lauf ernsthaft brechen → auch die übrigen Gruppenmitglieder verkaufen. | S.334–336 |
| G-08 | HINT | Ca. 2 von 3 großen Gewinnern waren Teil einer Gruppenbewegung. Gruppen, die einen Zyklus geführt haben, führen im nächsten meist nicht. | S.329, S.339 |
| G-09 | HINT | Follow-on-Effekt (Branchenschub → Folgebranchen) und Cousin-Stock (Zulieferer einer boomenden Gruppe). | S.337 |
| G-10 | HINT | High-Tech ist ~2,5× so volatil wie Konsum → Konzentrationsrisiko. | S.339 |
| G-11 | HINT | Subindustrie mit nur 2 kleinen, dünn gehandelten Firmen = keine echte Gruppe. | S.324 |

---

## 9. Kennzahl-Definitionen (zum Nachbauen; IBD-proprietär, Formeln nur grob bekannt)

| Kennzahl | Definition laut Buch | Skala | Quelle |
|---|---|---|---|
| **EPS Rating** | Wachstum **und Stabilität** der EPS der letzten 3 Jahre, mit Zusatzgewicht auf die jüngsten Quartale (S.326: letzte 2 Quartale vs. Vorjahr + 3-Jahres-Rate). Vergleich mit allen Aktien. **Keine** Schätzungen. | Perzentil 1–99 | S.165, S.326, S.343 |
| **RS Rating** | Kursperformance der **letzten 12 Monate (52 Wochen)** vs. alle Aktien. | Perzentil 1–99 | S.189, S.344 |
| **RS-Linie** | Kurs der Aktie / Index (S&P 500 bzw. Dow); steigend = Outperformance. | relativ | IMG_0570 |
| **SMR Rating** | **S**ales growth + Profit **M**argins + **R**eturn on equity vs. alle Aktien. A = Top 20 %. | A–E | S.346 |
| **Acc/Dis Rating** | Preis-/Volumen-Formel über die **letzten 13 Wochen**. A = heavy accumulation, B = moderate accumulation, C = neutral, D = moderate distribution, E = heavy distribution. **E nicht kaufen**, D meiden, C ok. | A–E | S.326, S.347–348 |
| **Composite Rating** | EPS und RS **doppelt** gewichtet; Industry Group RS, SMR und Acc/Dis einfach; plus **% Abstand zum 52-Wochen-Hoch**; Ergebnis als Perzentil. | 1–99 | S.348 |
| **Volume % Change** | Tagesvolumen vs. **Ø Tagesvolumen der letzten 50 Handelstage** in % (S.184 nennt alternativ 3 Monate). | % | S.349 |
| **Industry Group RS** | Gruppen-Kursperformance (6 Monate) vs. alle 197 Gruppen. | A+–E / Rang 1–197 | S.325, S.327 |
| **Earnings Stability** | Abweichung der Quartals-EPS der letzten 3–5 Jahre von der Trendlinie. Niedriger = stabiler. | 1–99 | S.162–163 |
| **ROE** | Net Income / Shareholders' Equity | % | S.162 |
| **Cash Flow/Share** | EPS + Abschreibungen | $ | S.162 |
| **Distribution Day** | siehe M-01 | — | S.210 |
| **Follow-Through Day** | siehe M-21 | — | S.220 |

**Datenfelder einer „Stock Checklist“** (als Feature-Liste fürs Coding, S.375): Composite Rating; Market in confirmed uptrend; Industry Group Rank; EPS Due Date; EPS Rating; Last Quarter EPS % Change; Last 3 Qtrs Avg EPS Growth; # Qtrs of EPS Acceleration; Next Quarter EPS Estimate % Change; Estimate Revisions; Last Quarter % Earnings Surprise.

**Referenz: ROE vergangener Leader zu Beginn des Laufs** [S.347]: 18,8 % (Qlogic) bis 87,8 % (Google), meist 27–56 % (Home Depot 27,8; Price Co 55,4; MSFT 40,5; Cisco 36,3; AOL 36,3; Hansen 43,6).

---

## 10. Money Management und Portfolio

| ID | Typ | Regel | Quelle |
|---|---|---|---|
| PF-01 | SHOULD | **Konzentration:** $3.000 → 2 Aktien; $5.000–20.000 → max. 3; $20.000–200.000 → 4–5; > $1 Mio. → 6–7 (max. ~10). 30–40 Aktien = zu viel. | S.274–275 |
| PF-02 | MUST | Feste Obergrenze der Positionszahl. Kommt ein neuer Kandidat dazu: die **unattraktivste** Position verkaufen. | S.274–275 |
| PF-03 | SHOULD | **Performance-Review** am Ende jedes Monats bzw. Quartals: %-Veränderung jeder Position seit der letzten Bewertung, sortieren, die schwächsten zuerst verkaufen. Geld aus schwachen in starke Positionen umschichten. | S.188, S.243, S.249 |
| PF-04 | HINT | Haltedauer folgt den Regeln: Gewinner 3 Monate bis 3 Jahre, Verlierer wenige Wochen bis 3 Monate. | S.276 |
| PF-05 | HINT | Breite Diversifikation schützt nicht im Bärenmarkt; Dividende rechtfertigt keinen Verlust. | S.252 |
| PF-06 | HINT | Historische Statistik (O'Neil 1961–64): ~50 % Trefferquote, Ø-Gewinn ~20 %, Ø-Verlust ~7 %. Nur 1–2 von 10 Käufen werden Big Winner. | S.241, S.312 |
| PF-07 | HINT | Verlust-Mathematik: −20 % braucht +25 %, −25 % braucht +33 %, −33 % braucht +50 %, −50 % braucht +100 %. | S.207, S.246 |

### 10.1 Margin
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| MRG-01 | SHOULD | Erst nach 1–2 (bzw. 2–3) Jahren Erfahrung; nur in den **ersten 2 Jahren eines neuen Bullenmarkts**. | S.284 |
| MRG-02 | MUST | Bei erkanntem Bärenmarkt oder Markt-Top **sofort Margin abbauen**. Nie mit Margin durch einen Bärenmarkt gehen. | S.208, S.284 |
| MRG-03 | MUST | **Margin Calls nie mit frischem Geld bedienen**, sondern Aktien verkaufen. | S.246, S.285 |
| MRG-04 | HINT | Voll auf Margin: −20 % Aktie = −40 % Kapital; −50 % = Totalverlust. | S.208, S.285 |

### 10.2 Short Selling
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| SHORT-01 | MUST | Nur im **Bärenmarkt**, nie im Bullenmarkt. Max. **10–15 %** des verfügbaren Kapitals. | S.286 |
| SHORT-02 | MUST | Verluste bei **8 %** schneiden. | S.286 |
| SHORT-03 | AVOID | Aktien mit kleinem Float (Squeeze-Gefahr). Sicherer: Ø-Tagesvolumen **5–10 Mio.+** Aktien. Keine großen Dividendenzahler. Nicht nur wegen eines hohen KGV shorten. | S.286, S.289 |
| SHORT-04 | SHOULD | **Muster 1 – Head-and-Shoulders-Top:** Die rechte Schulter liegt etwas tiefer als die linke. Short nach dem 3./4. Pullback nach oben in der rechten Schulter, wenn das Volumen steigt und die Aktie unter die 10-Wochen-Linie bricht (noch vor neuen Tiefs). Meist EPS-Verlangsamung; RS-Linie im Abwärtstrend über **20–34 Wochen**. Beste Short-Zeitpunkte: **5–7 Monate** nach dem klaren Top eines Ex-Leaders. | S.287 |
| SHORT-05 | SHOULD | **Muster 2:** Ein 3rd/4th-stage-Breakout scheitert eindeutig; Bruch unter den Handle-Bereich bei steigendem Volumen. | S.287 |
| SHORT-06 | HINT | Order am Markt oder mit Limit ~$0,25 unter dem letzten Preis; Alternativen: Puts oder inverse bzw. Short-Index-ETFs. | S.288, S.402 |

### 10.3 Optionen und Futures
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| OPT-01 | MUST | Max. **10–15 %** des Portfolios in Optionen (Regel 17: 5–10 %). Erst nach nachgewiesenem Erfolg mit Aktien. | S.289, S.425 |
| OPT-02 | SHOULD | Verlustlimit **20–25 %**; Gewinne oft bei **+50–75 %** nehmen. | S.290 |
| OPT-03 | SHOULD | Nur Optionen auf die **besten CAN-SLIM-Aktien**; Laufzeiten ~6 Monate statt 30–90 Tage; Käufe und Verfallsdaten über Monate streuen; Orders am Markt. | S.290–291 |
| OPT-04 | AVOID | Komplexe Strategien (Strips, Straddles, **Spreads**), Covered Calls, Naked Calls; keine Puts im Bullenmarkt. | S.291–292 |
| FUT-01 | MUST | Futures erst nach 4–5 Jahren Erfolg mit Aktien; **nie > 5 % des Kapitals** in einer Futures-Position riskieren. | S.299 |

### 10.4 Sonstiges
| ID | Typ | Regel | Quelle |
|---|---|---|---|
| MISC-01 | HINT | **Bid/Ask-Spread:** Eine $5-Aktie mit 5,00/5,25 hat 5 % Spread, eine $50-Aktie mit 50,00/50,25 nur 0,5 % (Faktor 10). Billige Aktien müssen deutlich mehr steigen, um die Kosten zu decken; sie fallen auch 15–20 % schneller. | S.305 |
| MISC-02 | AVOID | Limit-Orders (Gefahr, Big Winner zu verpassen oder nicht herauszukommen). Orders „at the market“. | S.291, S.307 |
| MISC-03 | AVOID | Penny Stocks, Warrants, Merger-Spekulation, Gold/Edelmetalle, Wandelanleihen, Tipps und Gerüchte. | S.297–299, S.383 |
| MISC-04 | HINT | Mittagsflaute 12–13 Uhr ET; die letzte Handelsstunde zeigt das wahre Gesicht des Marktes. | S.383 |
| MISC-05 | HINT | Swing-Variante (nur für Erfahrene): Kauf exakt am Pivot, Verkauf ~5 Tage nach dem Breakout. Day Trading wird abgeraten. | S.284 |
| MISC-06 | HINT | Fonds (Nebenthema): Growth-Fonds im Top-Quartil der letzten 3–5 Jahre, 15+ Jahre halten; Einkommens-Entnahme 1,5 % pro Quartal (6 % p.a.); nur hier ist Nachkaufen bei ≥ 30 % unter Peak ok. Internationale Fonds max. 10–15 %. ETF-Kosten 0,10–0,95 % vs. Ø 1,02 % bei Fonds. | S.394–401 |

---

## 11. Konsolidierte Checkliste (O'Neils Schlusskapitel, S.424–426) – Kurzform

1. Nasdaq $15–300, NYSE $20–300; Breakouts meist ab $30; nichts unter $10.
2. Jährliches EPS in jedem der letzten 3 Jahre ≥ +25 %; Konsens nächstes Jahr ≥ +25 %; Cash Flow ≥ 20 % über EPS.
3. Letzte 2–3 Quartale EPS ≥ 25–30 %, im Bullenmarkt 40–500 %.
4. Umsatz in jedem der letzten 3 Quartale beschleunigend ODER letztes Quartal ≥ +25 %.
5. ROE ≥ 17 % (Top: 25–50 %).
6. After-tax-Margen verbessern sich und liegen nahe dem Peak.
7. Top-6+-Sektoren der New-High-Liste oder Top 10 % der 197 Subgruppen.
8. Nicht wegen Dividende oder KGV kaufen, sondern weil die Firma die #1 ihres Feldes ist.
9. Bullenmarkt: RS Rating ≥ 85.
10. Ø-Tagesvolumen: mehrere hunderttausend Aktien.
11. Kauf beim initialen Breakout aus einer soliden Base mit Tagesvolumen ≥ 50 % über normal.
12. Average up, nie down; jeden Verlust bei 7–8 % unter dem Kaufpreis schneiden.
13. Verkaufsregeln schriftlich festlegen.
14. 1–2 bessere Fonds haben zuletzt gekauft; die Sponsorship steigt.
15. Neues, überlegenes Produkt mit großem Markt.
16. Gesamtmarkt im Aufwärtstrend.
17. Optionen, Auslandsaktien, Bonds und Commodities meiden oder auf 5–10 % begrenzen.
18. Management besitzt Aktien.
19. „New America“: IPO in den letzten 8 (bis 15) Jahren.
20. Ego ausschalten.
22. Angekündigte Buybacks von 5–10 %+ und neues Management sind positiv.
23. Nicht am Boden oder im Fallen kaufen; kein Averaging Down.

---

## 12. Lücken, Mehrdeutigkeiten und Implementierungsentscheidungen

> Diese Punkte stehen **nicht** als fester Wert im Buch. Die Defaults hier sind **meine Vorschläge** für die erste Version des Systems und sollten per Backtest kalibriert werden.

| Thema | Buchstand | Vorschlag Default | Begründung |
|---|---|---|---|
| FTD-Mindestanstieg | „deutlich“, > ~1,5 %; Bsp. 2,1 % | `min_gain_pct = 1.7` (konfigurierbar 1.5–2.0) | Liegt zwischen den Buchaussagen. Hinweis: In anderen IBD-Quellen tauchte zeitweise 1,7 % auf; das ist **nicht** aus diesem Buch und sollte unabhängig geprüft werden. |
| Distribution-Fenster | 4–5 Wochen | Rolling Window von **25 Handelstagen** | 5 Wochen × 5 Tage |
| Verfall von Distribution Days | nicht erwähnt | Tage fallen nach 25 Handelstagen aus dem Zähler | Konsistent mit dem Fenster; **kein Buchinhalt** (manche Praktiker streichen sie zusätzlich nach +5 % Index-Anstieg) |
| Pivot-Puffer | „Hoch des Handles“ | Pivot = Handle-Hoch (ohne +$0,10) | Das Buch nennt keinen Puffer |
| „Tight“ (Wochen-Range) | qualitativ | Wochen-Schlusskurse innerhalb ±1–1,5 % über ≥ 3 Wochen | Muss kalibriert werden |
| Volume Dry-up | „dramatisch niedrig“ | Wochenvolumen < 50–60 % des 10- bzw. 50-Wochen-Durchschnitts | Muss kalibriert werden |
| Ø-Volumen-Basis | 50 Tage (S.349) vs. 3 Monate (S.184) | **50 Tage** | IBD-Definition |
| Stall Day | „kaum Fortschritt“ | Index-Veränderung zwischen −0,2 % und +0,2 % (o. ä.), Volumen > Vortag | Muss kalibriert werden |
| Base-Stage-Zählung | qualitativ | Stage +1 pro Base über der vorherigen; Reset, wenn das Base-Tief das vorherige Base-Tief unterschreitet | IMG_0579 |
| „Shakeout + 3 rule“ | Name „+3“, Text „5 points“ | Parameter `shakeout_recovery_points` offen lassen | Widerspruch in der Quelle |
| Min. Ø-Volumen | „mehrere hunderttausend“ | 300.000 Aktien/Tag | Konservativ |
| Base-Tiefen-Grenzen | 12–33 % normal, bis 50 % nach Bärenmärkten | Normal ≤ 35 %, nach Bärenmarkt-Flag ≤ 50 % | Regime-abhängig |
| Mindestpreis | US-spezifisch ($15/$20) | Für Nicht-US-Märkte in Relation zur Liquidität neu festlegen | Kontext 2009/USA |
| Climax „größte Wochen-Range“ | „seit Beginn des Laufs“ | Lauf-Beginn = Breakout-Datum der letzten 1st/2nd-stage-Base | Definitionsbedarf |

### 12.1 Entscheidungen bei der Umsetzung (Stand 10/2026)

| Thema | Buchstand | Umsetzung | Begründung |
|---|---|---|---|
| Mindestpreis | Nasdaq $15, NYSE $20, nie < $10 | **$15 für alle Börsen** (`implementation.universe.min_price_usd`, `null` = Buchwerte) | Die Börse sagt heute wenig über die Firma; Liquidität prüft das Dollarvolumen |
| Preis für Preis-/Stückzahlfilter | – | damals gehandelter Kurs (`close_raw`, `volume_raw`), Charts/RS auf bereinigten Kursen | Split-bereinigte Kurse sind vor späteren Splits künstlich niedrig (NVIDIA 2016 < $1) |
| Marktzustand zu Beginn | M-24: ohne FTD kein Bullenmarkt | Start in `correction`, Käufe erst nach FTD; Backtest warnt bei < 120 Tagen Vorlauf | konservativ, kein angenommener Aufwärtstrend |
| „Uptrend under pressure“ | M-04: 4 DD in 2–3 Wochen können reichen | 4 DD im 25-Tage-Fenster → `uptrend_under_pressure`, keine Neukäufe | IBD-Begriff, nicht im Buch |
| Stop bei bärischen Bedingungen | LOSS-03: 3–4 % | 4 % bei `uptrend_under_pressure`, 3 % bei `correction` (`implementation.exit`) | Buchspanne aufgeteilt |
| Fehlende Daten bei MUST-Regeln | – | höchstens Tier C (auch IPOs mit < 4 Geschäftsjahren) | nicht geprüft ≠ erfüllt; A-10 (IPO-Regel) noch nicht umgesetzt |
| Ungültiges Handle | §5.2: obere Hälfte, 8–12 %, ~20 % zu weit | Handle in der unteren Hälfte oder > 15 % tief → kein Handle, Pivot = Base-Hoch (`handle_invalid_depth_pct`); „über 10-Wochen-Linie“ bleibt SHOULD | nach steiler rechter Seite liegt die 10-Wochen-Linie oft genau am Handle-Tief |
| Breakout erkennen | BUY-02: Kauf beim Kreuzen des Pivots (intraday) | Schluss heute über Pivot, gestern ≤ Pivot, Volumen ≥ +40 %; Kauf zur nächsten Eröffnung als Limit-Order Pivot + 5 % | mit Tagesdaten nur der Schluss erkennbar; Limit sichert BUY-04 |
| Wochensignale (BRK-05/06) | „Wochenschluss“ | nur abgeschlossene Wochen | laufende Woche wäre ein Teil-Schluss mit Teil-Volumen |
| Positionsgröße (A1, A3) | PF-01: Anzahl Positionen, keine %-Größe; BUY-07 „jeder Nachkauf kleiner“ | Erstkauf **20 %** des Kapitals (am Limit bemessen), Nachkäufe +10 % und +5 %; unter 7 % freiem Geld kein Kauf | Vorgabe des Eigentümers: große Erstpositionen; Nachkäufe nur, wenn die Aktie sich bestätigt |
| Anzahl Positionen (A2) | 4–6 (≤ $20k: 3) | Buchtabelle, gedeckelt auf **5** | 5 × 20 % = voll investiert |
| Rangfolge (A4) | – | Tausch-Kauf (E1), Rückkauf (E2), dann Breakouts: Tier A vor B, höheres RS, bessere Gruppe, höheres Breakout-Volumen | mehr Breakouts als Plätze |
| Gruppengrenze (A6) | G-10: Konzentrationsrisiko | höchstens **2** Positionen je Industriegruppe | ein Sektoreinbruch trifft nicht alle Positionen |
| Große Gewinner (B1–B3) | Gewinner laufen lassen, Verlierer schneiden | bis **60 %** keine Eingriffe; darüber Teilverkauf auf **50 %** (Stop für den Rest neu); kein Nachkauf ab 30 % | Vorgabe des Eigentümers; die Verkaufsregeln schützen den Rest |
| Kill-Switch (C3) | – | Konto **−25 %** vom Höchststand: keine Käufe mehr, Verkaufsregeln laufen weiter; Freigabe nur mit `canslim resume` | Schutz eines unbeaufsichtigten Systems |
| Cash-Quote (D2) | ≥ 25 % Cash bei Top-Signalen (S.208) | im Zustand `correction` täglich auf ≥ 25 % Cash verkaufen: Verlierer zuerst, Positionen mit Breakeven-Stop bleiben | Buchwert; „Top-Signal“ = Marktzustand Korrektur |
| Tausch (E1) | PROFIT-09: 13 Wochen ohne Bewegung → Verkauf erwägen | nur wenn ein Tier-A-Breakout keinen Platz bzw. kein Geld hat: schwächste Position mit ≥ 13 Wochen und −3 … +5 % verkaufen, Kandidat am Folgetag kaufen, wenn noch in der Kaufzone | Geld aus dem Verkauf ist erst am Folgetag da |
| Rückkauf (E2) | HOLD-03: nach falschem Ausstoppen über der 10-Wochen-Linie mit Volumen zurückkaufen | binnen 4 Wochen nach einem Stop: Schluss kreuzt die 50-Tage-Linie (≈ 10 Wochen) bei Volumen über Ø, Limit +3 %, 20 % | Tagesdaten: 50-Tage- statt 10-Wochen-Linie |
| Tagesablauf (F1) | – | Abgleich → Kill-Switch → Verkaufsregeln/Trimmen/Stops → Cash-Quote → Nachkäufe → Käufe; Käufe nur aus vorhandenem Cash (Erlöse erst am Folgetag) | kein Kredit, keine Doppelorders; Backtest nutzt dieselbe Routine (SimBroker) |
| Alpaca-Tageskerze | Regeln beziehen sich auf die reguläre Sitzung | geprüft mit `canslim check-bars`: **Preise = reguläre Sitzung, Volumen = ganzer Tag inkl. Vor-/Nachbörse** (Nachbörse bis 20:00 New York) | Läufe deshalb nach 20:00 New York, damit der Tag vollständig und mit der Historie vergleichbar ist; Nachbörsenvolumen nach Quartalszahlen fällt auf den Tag der Veröffentlichung |
| Industriegruppen (G-02, §9) | 197 IBD-Gruppen, Rang nach 6-Monats-Kursperformance | **SIC-Code** der Firma (SEC-Stammdaten); Gruppen mit < 3 Mitgliedern im Universum werden auf 3 bzw. 2 Stellen zusammengefasst; Gruppenrang = Median der 6-Monats-Performance der Mitglieder (`implementation.groups`); „Top 20“ / „Bottom 20“ von 197 anteilig auf die eigene Gruppenzahl übertragen | IBD-Gruppen sind proprietär, SIC ist frei verfügbar; nur liquide Aktien zählen als Mitglieder (G-11). Der SIC-Code ist der **heutige** Stand, nicht point-in-time (kleiner Lookahead im Backtest) |
| Gruppenbestätigung (G-05) | ≥ 1 andere „wichtige“ Aktie der Gruppe | anderes Gruppenmitglied mit **RS ≥ 80** (`confirm_min_rs`); MUST – ohne Gruppe (kein SIC-Code) höchstens Tier C | „wichtig“ ist im Buch nicht definiert; RS ≥ 80 = Leader-Schwelle L-01 |
| Bottom-Gruppen (G-02) | „nie etwas aus den Bottom 20 besitzen“ | AVOID-Regel `G-02_bottom`: höchstens Tier C (kein Kauf), erscheint unter Warnungen | „nie“ ist härter als SHOULD; Top-Gruppe bleibt SHOULD |
| „Nach langem Lauf“ (SELL-03/04/05) | 18 Wochen aus 1st/2nd-stage-, 12 aus Late-stage-Base | **18 Wochen** seit Kauf (`implementation.exit.extended_min_weeks`) | Stage-Zählung fehlt noch; der höhere Wert verkauft nicht zu früh |
| Climax-Run (SELL-04) | 7 von 8 / 8 von 10 Tagen up; Wochen-Range größer als jede seit Laufbeginn | beide Bedingungen zusammen; Laufbeginn = Kaufdatum; laufende Woche zählt mit | Range-Rekord und Up-Tage zusammen vermeiden Fehlsignale in normalen Anstiegen |
| Railroad Tracks (SELL-05) | zwei Wochen, ähnlich große Range, sehr hohes Volumen, 2. Woche kaum höher | Ranges ≥ 1,5× Median der 10 Wochen davor und ≥ 75 % voneinander; Volumen ≥ 1,5× Ø; 2. Woche ≤ +1 %; 1. Woche ein Anstieg; nur abgeschlossene Wochen | Buch nennt keine Zahlen; muss kalibriert werden |
| 200-Tage-Linie dreht (BRK-04) | „dreht nach langem Anstieg nach unten“ | Linie heute unter dem Wert vor 20 Tagen, der über dem Wert 6 Monate davor lag; nur nach langem Lauf (≥ 18 Wochen seit Kauf) | in einer langen, tiefen Base dreht die Linie oft schon vor dem Breakout |
| RS < 70 (WEAK-06) | Verkaufssignal | Verkauf, außer während der 8-Wochen-Regel; im täglichen Check das RS des letzten Screens (≤ 7 Tage alt, `data/runs/rs_*.parquet`) | RS braucht alle Aktien; der tägliche Check lädt nur gehaltene Titel |
| Warnungen statt Verkauf | SELL-10 „selten genutzt“, WEAK-05 „Verkauf erwägen“ | SELL-10 (≥ 70 % über der 200-Tage-Linie) und WEAK-05 (≥ 12 % unter dem Hoch seit Kauf) erscheinen nur als Warnung im Journal | Buch formuliert sie als Abwägung, nicht als feste Regel |
| Claude-Review (N-01, C-04) | qualitative Prüfung (neues Produkt, Einmaleffekte) | nur Watchlist (Tier A/B, Near Pivot/Building), Dokument = letztes 10-Q/10-K mit Einreichung ≤ Stichtag (Finanzteil + MD&A); Ergebnis ist ein **Hinweis** und ändert weder Tier noch Kaufsignal; nie im Backtest | Modellurteile sind nicht reproduzierbar und im Backtest nicht point-in-time prüfbar |
| Index-Volumen (M-01, M-21) | Volumen der Börse (NYSE bzw. Nasdaq gesamt) | **Summe der gehandelten Stück aller Aktien der Kursablage je Börse**: S&P 500 (SPY-Kurs) mit NYSE-Volumen, Nasdaq (QQQ-Kurs) mit Nasdaq-Volumen (`implementation.market.volume_source`); der tägliche Screen speichert die Reihen (`data/market_indexes.parquet`) | Backtest v1: mit ETF-Volumen 69 % der Tage „Korrektur“, obwohl SPY dort +9 % p. a. stieg; ETF-Volumen steigt an Abwärtstagen strukturell (Absicherungen) |
| Indizes der Marktrichtung (M-05) | „ein Index genügt“; Buch nennt S&P 500, Nasdaq, Dow, NYSE | **S&P 500 und Nasdaq** (`direction_indexes`); Dow nur Anzeige | 30 Werte, verrauscht; jeder weitere Index erhöht die Zahl falscher Korrektur-Signale |
| FTD-Mindestanstieg (M-21) | „deutlich“, Beispiel 2,1 % | weiter 1,7 %; Vergleichslauf mit 1,25 % (`canslim backtest --set …`) | 2017/2018 ohne FTD in ruhigen Märkten; Entscheidung nach Backtest |
| A-01 mit Ausnahmen (A-04, A-09, A-10) | A-01 MUST; Ausnahmen im Buch | A-01 erfüllt, wenn EPS 3 Jahre gestiegen ODER 1 Minusjahr in 5 mit anschließendem Rekord (A-04) ODER Turnaround: Jahres-EPS ≥ +10 %, letzte 2 Quartale je ≥ +25 % ggü. Vorjahr (bzw. Verlust → Gewinn), TTM-EPS höchstens 5 % unter dem Rekord (A-09) ODER < 4 Geschäftsjahre: letzte 4 Quartale mit Gewinn, EPS und Umsatz je ≥ +25 % (A-10) | Backtest v1: A-01 schloss 65 % der Aktien mit RS ≥ 80 aus; „5–10 %“ und „scharf“ sind im Buch nicht beziffert |
| A-05 ROE | ROE ≥ 17 %; „bei zu niedrigem ROE muss die Pretax-Marge stark sein“ | negatives Eigenkapital bei Gewinn = erfüllt (ROE nicht aussagekräftig, meist Aktienrückkäufe); sonst Vorsteuermarge (TTM) ≥ 20 % als Ersatz | Wert „stark“ nicht im Buch – Startwert, kalibrieren |
| C-02 bei Vorjahresverlust | Wachstum nicht definiert | Verlust → Gewinn = erfüllt (Turnaround), Verlust im letzten Quartal = verfehlt; nur ohne Vorjahresquartal „fehlt“. Gewertet wird immer das **letzte** Quartal | Backtest v1: bei 46 % „Daten fehlen“ |
| Kaufzone (E1, BUY-04) | Kauf beim Breakout, bis 5 % über Pivot | Breakout (Schluss kreuzt Pivot, Volumen ≥ +40 %) höchstens **5 Handelstage** her, seitdem kein Schluss unter dem Pivot, Kurs ≤ Pivot + 5 % (`implementation.entry.buy_zone_days`) | Backtest v1: 50 von 61 großen Gewinnern ohne Signal am Breakout-Tag |
| Screen-Rhythmus (E2) | – | jeder Handelstag 20:10 New York, täglicher Check 21:30 | frische Pivots; Börsenvolumen für die Marktrichtung des Tages |
| **V1** Einstieg Watchlist (Schalter) | BUY-02/04: Kauf beim Pivot-Ausbruch mit Volumen | `implementation.entry.mode`: `breakout` (Buch, Standard) oder `watchlist`: Kauf am Tag nach dem Screen, solange die Aktie auf der Watchlist steht (Tier A/B, nahe Pivot/Basis im Aufbau), Limit Schluss + 3 %; nach Ausstieg Sperrfrist `reentry_weeks` + 1 Woche | Diagnose v2c_alles (C): sofort kaufen +7,7 % in 6 M bei 100 % Auslösung, Buchregel +5,4 % bei 34 %; nur 62 von 151 großen Gewinnern hatten am Pivot-Tag das Buch-Volumen |
| **V2** Marktzustände für Käufe (Schalter) | BUY-01: nur im bestätigten Aufwärtstrend | `implementation.entry.market_states`, Standard `[confirmed_uptrend]` | Diagnose (A): Watchlist-Aufnahmen in der Korrektur +6,3 % in 6 M (bestätigt +8,4 %); 67 % der Tage galten als Korrektur |
| **V3** Stop bei schwachem Markt (Schalter) | LOSS-03: 3–4 % | `implementation.exit.tighten_stops_in_weak_market` (Standard `true`); `false` = immer 8 % (LOSS-01) | v2c: viele Verluste bei genau −3 bis −4 % durch das Nachziehen in der Korrektur; nach Stops stiegen die Aktien im Schnitt um +4,7 % in 6 M |
| **V4** Gewinnziel +20 % (Schalter) | PROFIT-01 | `implementation.exit.profit_target` (Standard `true`); `false` = Gewinner laufen bis Breakeven-Stop, 10-Wochen-Linie oder Climax | Gegenprobe: in v2c nur 7 Fälle, danach fiel die Aktie im Schnitt (−7,8 % in 6 M) – Ergebnis offen |
| **V5** Cash-Quote Korrektur (Schalter) | – (eigene Regel D2) | `implementation.portfolio.correction_cash_quota` (Standard `true`) | Diagnose (B): nach D2-Verkäufen +11,1 % in 6 M, 60 % stiegen danach ≥ +20 % (n = 5) |
| **V6** Kill-Switch hebt sich auf (Schalter) | – (eigene Regel C3) | `implementation.portfolio.kill_switch_auto_resume` (Standard `false`): Käufe wieder frei, sobald der Markt nach einer Schwächephase wieder bestätigt ist | Backtest v2c: nach dem Auslösen 2026 kein Kauf mehr, weil es im Backtest kein `canslim resume` gibt |
| **V7** Stop-Abstand (Schalter) | LOSS-01: 7–8 %, ohne Ausnahme | `implementation.exit.stop_loss_pct` (Standard `null` = Buch); Varianten v4: 20 % | Watchlist-Käufe liegen **in** der Basis statt am Ausbruch; v3b: 212 von 442 Trades am 8-%-Stop, 6 Monate später im Schnitt +11,6 %. Bewusst mehr Risiko (Vorgabe Fondsziel: 5 volle Positionen, fast immer investiert) |
| **V8** Zeit-Ausstieg (Schalter) | – (PROFIT-09: nach ~13 Wochen ohne Bewegung erwägen) | `implementation.exit.max_hold_weeks` (Standard `null`): nach N Wochen verkaufen (TIME-01) | Strategie K (kurz/mittelfristig): Kapital nach 6 bzw. 12 Monaten frei für neue Kandidaten |
| **V9** 30-Wochen-Linie für große Gewinner (Schalter) | BRK-06/BRK-05 auf der 10-Wochen-Linie; „große Gewinner nicht zu früh verkaufen“ | `implementation.exit.long_trail_after_gain_pct` (Standard `null`): ab diesem Höchstgewinn (v4: +50 %) gelten statt der 10-Wochen-Regeln nur noch ein Wochenschluss unter der 30-Wochen-Linie (`long_trail_weeks`) und die Climax-Signale | Strategie L: v3c verkaufte DOCN, VRT, HIMS über die 10-Wochen-Linie, danach +100 % und mehr |
| **V10** Vergleich „nur halten“ (Schalter) | – | `implementation.exit.exit_mode: time_only`: nur Stop und Zeit-Ausstieg | Messlatte: Watchlist kaufen und 6/12 Monate stur halten; jede Strategie muss sie schlagen |
| **V11** Verlierer gegen neue Watchlist-Aktie tauschen (Schalter) | – (E1/PROFIT-09 tauscht nur „ohne Bewegung“ nach 13 Wochen) | `implementation.portfolio.swap_losers` (Standard `false`): Portfolio voll und eine Aktie ist **neu** auf der Watchlist (erster Tag oder > 30 Tage nicht darauf) → die Position mit dem größten Verlust seit Kauf (Ergebnis < `swap_loser_below_pct`, Standard 0 %) komplett verkaufen (SWAP-01), der Neue wird am Folgetag zum Schluss + 3 % gekauft; höchstens 1 Tausch je Tag | v4: gute Kandidaten fanden keinen Platz (5 Positionen fast immer voll), während Verlustpositionen weiterliefen |
| **V12** Notbremse im Bärenmarkt (Schalter) | – (Buch: M-Regeln über Distributionstage/FTD) | `implementation.entry.index_brake` (Standard `false`): keine Käufe und Nachkäufe, solange SPY unter seiner 200-Tage-Linie schließt **und** diese tiefer liegt als vor 20 Handelstagen (`index_brake_sma_days`, `index_brake_slope_days`); bestehende Positionen bleiben | v3–v5: mit Käufen in allen Marktzuständen (V2) fiel 2022 −37 bis −44 %; eine grobe, bekannte Regel statt feiner Marktfilter (Fahrplan Schritt 2) |
| **V13** Rangfolge der Käufe über einen Punktwert (Schalter, C5) | A4/Buch: keine Rangfolge unter mehreren Kandidaten (bisher eigene Annahme: Tier A vor B, RS absteigend, Gruppenrang) | `implementation.ranking.order` (Standard `default` = bisheriger Schlüssel): `winner_v1` sortiert die Watchlist-Käufe (V1) und Breakouts (A1) nach einem Punktwert, höchster zuerst; Punktwert = Mittel der Perzentil-Ränge (0–1, (Rang−1)/(n−1), Gleichstand = mittlerer Rang) über die an diesem Tag kaufbaren Watchlist-Zeilen (Tier A/B, near_pivot/building) aus 5 Merkmalen, gleich gewichtet, ohne Optimierung: RS-Rating hoch, Base-Tiefe hoch, Abstand zum Pivot niedrig (weiter darunter), Base-Typ Cup mit/ohne Henkel = 1 vor Flat Base und anderen = 0, Timing building = 1 vor near_pivot = 0; fehlender Wert (oder weniger als 2 Werte) → 0,5 für das Merkmal; Gleichstand → bisheriger Schlüssel. Welche Aktien auf die Watchlist kommen, ändert sich nicht | Fahrplan Schritt 4/5, Analyse A2 vom 12.11.2026: diese 5 Merkmale erhöhen in beiden Zeiträumen die Chance auf ≥ +50 % in 6 Monaten |
| **C6** Bärenmarkt-Stop für gehaltene Positionen (Schalter) | – (Buch: LOSS-03 enge Stops über die Marktrichtung M) | `implementation.exit.bear_stop_pct` (Standard `null` = aus): an jedem Tag mit Bärenmarkt-Signal wird der Stop jeder gehaltenen Position nach Schluss auf max(bisheriger Stop, Schluss × (1 − x %)) angehoben, nie gesenkt; gilt ab dem nächsten Tag intraday wie LOSS-01 (Stop-Order beim Broker), Ausstieg mit Grund `LOSS-BEAR_stop`, solange keine andere Regel den Stop höher gesetzt hat. Signal: SPY schließt unter seiner n-Tage-Linie **und** diese liegt tiefer als vor k Handelstagen (`bear_signal_sma_days` 200, `bear_signal_slope_days` 20; gleiche Logik wie V12, nur Kurse bis heute). Nur Strategie Buch (§12.1), nicht Mini-ETF | B1 (12.11.2026): die Marktrichtung M hat keinen Bezug zu objektiven Bärenmarkt-Phasen; B2 (13.11.2026): eine Kaufsperre unter fallender 200/100/50-Tage-Linie brachte nichts (−1,1 bis −3,7 Punkte p. a.) – der Schaden kommt von Positionen, die beim Kippen schon gehalten werden |
| Slippage im Backtest | – (Buch nennt kein Slippage-Modell) | `implementation.portfolio.slippage_bps` (Standard **10** Basispunkte = 0,1 % je Ausführung, bisheriger fester Wert); der SimBroker rechnet Käufe teurer und Verkäufe/Stops billiger; per `canslim backtest --set implementation.portfolio.slippage_bps=20` änderbar | eigene Annahme; Vorbereitung Fahrplan 15b (Kosten-Empfindlichkeit) |
| Analyse-Dateien zu `canslim report` (C4) | – (reine Auswertung, keine Regel) | `<name>.forward.analysis.parquet`: Rendite 21/63/126 Handelstage ab dem **Schluss am Screen-Tag** (nicht Eröffnung des Folgetags wie Diagnose A), Handelstage im SPY-Kalender, fehlender Kurs am Screen- oder Zieltag → NaN. `<name>.market.analysis.parquet`: SMA 200 Tage, Steigung = Änderung der SMA über 20 Handelstage in %, 52-Wochen-Hoch = höchster Schluss der letzten 252 Tage (NaN bei kürzerer Historie), Marktzustand aus `<name>.curves.parquet` (Zustand im Lauf), sonst neu berechnet aus `market_indexes.parquet` bzw. SPY/QQQ. Konstanten in `backtest/forward.py`, nicht in `params.yaml`, weil sie keine Handelsregel steuern | Grundlage für A2 (Gewinner-Analyse) und B1 (Bärenmarkt-Phasen) |
| Sortino und Calmar in der Messlatte (C8) | – (reine Auswertung, keine Handelsregel) | Sortino (ohne Zins) = Mittel der Tagesrenditen / Wurzel aus dem Mittel von min(r, 0)² über **alle** Tage × √252 (keine Verlusttage → nicht berechenbar); Calmar = CAGR / \|Max. Drawdown\| über denselben Zeitraum, je für Strategie und SPY. `passed` der Messlatte verlangt Sharpe **oder** Sortino ≥ SPY; Calmar nur als Licht (grün ≥ SPY, gelb ≥ SPY − 0,1). Ampel in `canslim compare` am Ende um Sortino · Calmar verlängert, neue Spalten ganz hinten. Kein Schalter in `params.yaml`, weil keine Handelsregel betroffen ist | Nutzer-Entscheidung 16.11.2026: wenige große Gewinner erhöhen die Schwankung nach oben, die Sharpe benachteiligt die Strategie gegenüber dem SPY |
| Lizenzschutz Sharadar im Push-Skript (C11) | – (keine Handelsregel) | `deploy/publish_results.sh`: Läufe, deren Name mit `sh_`, `sh<Ziffer>` oder `sharadar_` beginnt, werden nur als `.report.md`, `.stats.json`, `.summary.json`, `_vergleich.md` nach slimshady-results kopiert (keine `.trades.parquet`, `.screens.parquet`, `*.analysis.parquet`, `.diagnose.html`); liegen solche Dateien schon in `runs/` des Ziels, Abbruch mit Exit 1 ohne Commit; `data/sharadar/` wird nie kopiert. Namenskonvention ist eine eigene Annahme; kein Schalter in `params.yaml`, weil Deployment und keine Handelsregel | Nasdaq-Data-Link-Lizenz (Personal Use): keine Weitergabe/Anzeige der Daten an Dritte, auch keine Kopie in Cloud-Dienste |
| Datenquelle Sharadar (C12a) | – (keine Regel) | `canslim sharadar sync` lädt TICKERS/SEP/SF1/ACTIONS (seit C12b auch SFP) (Nasdaq Data Link, Bulk-Export) nach `data/sharadar/`, `canslim sharadar check` prüft eine Stichprobe (Prüffälle LEH, BSC, WM, CC, SIVB, FRC, ENE, WCOM; SF1 `datekey` als Einreichungsdatum). Screening nutzt weiter Alpaca/EDGAR; Backtest siehe C12b. Kein Schalter in `params.yaml`, weil keine Regel betroffen ist | Survivorship Bias (Fahrplan Schritt 8): Alpaca liefert nur aktive Symbole |
| Datenquelle Sharadar im Backtest (C12b, Schalter) | – (keine Regel; Strategie unverändert) | `implementation.data.source` (Standard `alpaca` = `data/bars` + SEC EDGAR, bitgenau wie bisher; `sharadar` = `data/sharadar_cache/`). `canslim sharadar build-cache` übersetzt einmalig: **Kurse** aus SEP (Index-ETFs SPY/QQQ/DIA aus SFP, ohne SFP Abbruch mit Befehl) im Format von `data/bars`; **Adjustierung wie Alpaca** (`Adjustment.ALL`, `data/prices.py`): open/high/low/close split- und dividendenbereinigt = SEP-Preis × `closeadj`/`close`, Volumen splitbereinigt (SEP `volume`), `close_raw` = `closeunadj`, `volume_raw` = `volume` / (`closeunadj`/`close`); **Universum** aus TICKERS (Tabelle SEP): Kategorien `sharadar_categories` (Domestic Common Stock inkl. Primary/Secondary Class; keine ETFs, ADRs, Vorzugsaktien, Warrants) an `sharadar_exchanges` (NYSE, NASDAQ, NYSEMKT → `AMEX`) **inklusive delisteter**; delistete Firmen, deren letzte Börse `OTC` ist (`sharadar_delisted_exchanges`, z. B. nach Insolvenz), bleiben drin, aktive OTC-Titel nicht; Ticker wie in Sharadar (wiederverwendete mit Ziffer), `permaticker` in `tickers.parquet`; **Börsen/SIC** aus TICKERS (`siccode`, `sicindustry`; heutiger Stand wie bei EDGAR); **Fundamentaldaten** aus SF1 `ARQ` (Quartale) und `ARY` (Jahre), as reported, Felder `epsdil`, `revenue`, `netinc`, `ebt`, `equity` → dieselbe Auswertung wie EDGAR (`SharadarFundamentals`), Periodenende = `reportperiod`, bekannt ab `datekey` (≙ EDGAR `filed`), nur `datekey <= Stichtag`. Bei spätem Start lädt der Backtest Kurse erst ab Start − 900 Kalendertage. **Delisting:** nur mit `sharadar` wird eine gehaltene Position am ersten Handelstag ohne Kurs, nach dem keine Kurse mehr folgen, zum letzten Schlusskurs ohne Slippage geschlossen (`DELIST`) – nur wenn die Aktie laut TICKERS delistet ist (`isdelisted == "Y"`), damit ein um einen Tag verschiedener Datenstand von SEP und SFP keine aktiven Positionen schließt; mit Alpaca bleibt sie wie bisher eingefroren. **Auswertung:** `canslim report` (Diagnose, Analyse-Dateien) und `canslim compare` lesen Kurse bzw. SPY aus der Ablage des Laufs (`meta.data_source` in `summary.json`), je Lauf – gemischte Vergleiche alter Alpaca- und neuer Sharadar-Läufe sind möglich | Survivorship Bias (Fahrplan Schritt 8): Alpaca kennt nur heute aktive Aktien, Backtest erst ab 2016. Alpaca-Bereinigung übernommen, damit Kurse, RS und Basen in beiden Quellen gleich gerechnet werden; Preisfilter auf damals gehandelten Kursen wie bisher. Letzter Schlusskurs bei Delisting ist eine Näherung (Übernahmen zahlen meist ungefähr diesen Kurs, Insolvenzen fallen danach oft weiter – eher zu günstig) |
| Diagnose-Schalter für Sharadar-Läufe (C14) | – (keine Regel; Strategie unverändert) | Nur mit `implementation.data.source: sharadar` wirksam, Standard = bisheriges Verhalten (alte Läufe bitgenau): `sharadar_universe` (Standard `all` = ganzer Cache inkl. delisteter; `survivors` = nur Aktien, die laut `tickers.parquet` heute noch gelistet sind, `isdelisted != "Y"`; `alpaca` = nur Cache-Symbole, die auch als Datei in `data/bars` liegen – Schnittmenge über Dateinamen, Schreibweise vereinheitlicht (`BRK.B` = `BRK-B` = `BRK/B`), ohne Alpaca-Kurse zu laden – und Kurse erst ab dem ersten SPY-Tag von `data/bars` (wie die Alpaca-Historie ab 2016, damit lange Basen am Anfang gleich behandelt werden), weil RS-Perzentile und Gruppen-Rangliste am ganzen Universum hängen; Symbole aus `data/bars` ohne Gegenstück im Cache werden gezählt, geloggt und als `meta.data_diag.alpaca_missing_in_cache` (Anzahl + bis 20 Beispiele) gespeichert, nicht nachgeladen. Jede Wahl gilt für Kurse, Börsen, SIC und Delisting-Liste, Index-ETFs bleiben. **Restunterschiede zu `alpaca`:** maßgeblich ist der **heutige** Bestand von `data/bars`; ADRs und ausländische Aktien fehlen im Cache (build-cache nimmt nur Domestic Common Stock); Kurse, Adjustierung und Börsenzuordnung kommen weiter aus Sharadar); `sharadar_fundamentals` (Standard `sf1`; `edgar` = Fundamentaldaten aus SEC EDGAR point-in-time über `make_fundamentals(frozen=True)` und SIC-Codes aus `data/sic.json`, fehlende von der SEC geholt und in das gemeinsame `data/sic.json` geschrieben, wie ein Alpaca-Lauf; ohne `SEC_USER_AGENT` Abbruch. EDGAR ordnet Ticker → CIK über die **heutige** SEC-Liste zu: delistete und umbenannte Ticker bekommen meist keine Fundamentaldaten und keinen SIC-Code); `market_source` (Standard `universe` = Marktrichtung aus den Kursen des Laufs; `alpaca` = SPY/QQQ und Börsenvolumen aus der Alpaca-Ablage `data/bars` mit `exchanges.json` wie im Alpaca-Lauf; die Aktien werden einzeln und nur mit der Volumenspalte gelesen, gleiches Ergebnis wie `exchange_volume`; vor dem ersten Alpaca-Kurs (2016) gilt dann „correction“, also keine Käufe – Läufe damit erst ab 2017 sinnvoll; endet `data/bars` vor dem Lauf-Ende, gilt danach der letzte Zustand weiter, mit Warnung im Log und in `meta.data_diag.warnings`). Benchmark/Bericht nehmen SPY weiter aus dem Sharadar-Cache. Die Schalter stehen in `meta.data_diag` des Laufs | Leiter SHD: den Abstand Alpaca → Sharadar (v19b_di_do_b_winbear12: 19,2 % → 8,2 % p. a.) in Kursquelle, Universum (Survivorship), Fundamentaldaten und Marktrichtung zerlegen |
| Abgleich Fundamentaldaten EDGAR vs. SF1 (C15) | – (keine Regel; Diagnose) | `canslim sharadar compare-fundamentals` (`pipeline/fundcheck.py`): EDGAR wie im Backtest (`make_fundamentals(frozen=True)`), SF1 aus `data/sharadar_cache/fundamentals.parquet` (`SharadarFundamentals`); Universum = Cache-Ticker mit SF1-Zeilen ∩ EDGAR `has_symbol` ∩ Kurse im Cache, ohne Index-ETFs, Screen-Tage nur, wenn die Aktie an dem Tag den Universumsfilter erfüllt (`universe_mask`, abschaltbar); `--max-symbols` = gleichmäßige Stichprobe der sortierten Liste. **Eigene Annahmen:** übereinstimmend = |Δ| ≤ 1 % relativ oder bei EPS ≤ 0,01 $; Quartalsenden bis ±10 Tage = dasselbe Quartal, 11–46 Tage = „Periodenende verschoben“; Quartalsvergleich **Erstmeldung gegen Erstmeldung** (SF1-Wert beim ersten `datekey` aus `sf1_to_frame`, EDGAR-Wert beim ersten Einreichungsdatum), getrennt gezählt, wo EDGAR (Vergleichszahlen späterer Berichte) bzw. SF1 (weitere ARQ-Zeile) den Wert später ändert; Ursachen: Vorzeichen, Faktor 1000/1e6, Q4 = Jahreswert, Split-Faktor (EPS-Verhältnis 1,5/2/3/4/5/6/8/10/20 ± 2 %), SF1 = späterer EDGAR-Wert, Finanzwerte-Umsatz (SIC 6000–6799), Q4-Ableitung, sonstige; C = C-02, A = A-01 und A-05, C/A = alle drei erfüllt; Folge-Renditen 20/60/120 Handelstage ab Schlusskurs des Screen-Tags (Sharadar-Kurse), delistete Aktien (TICKERS `isdelisted`) über ihr Kursende hinaus mit dem letzten Kurs bewertet, sonst Fenster über das Datenende weggelassen (beides gezählt); im Bericht gezählt: Aktien mit Fehler, ohne EDGAR-Daten und neu von der SEC geladen (weder `facts_<cik>.json.gz` noch `.none` im Cache); Gewinner-Probe = 30 Trades mit dem größten Gewinn ((Ausstieg − Ø Einstieg) × Stück), Kaufdatum und 5 Handelstage (SPY-Kalender) davor. Aktie für Aktie, Zwischenspeicher beider Quellen werden je Aktie freigegeben. Ausgabe nur Zusammenfassungen nach `data/runs/sharadar_fundcheck.report.md`/`.summary.json` (SF1 in der Gewinner-Probe nur als „gleich / fehlt / abweichend (höher|niedriger, Klasse < 5 % / 5–25 % / 25–100 % / > 100 % oder Ursache „Split-Faktor“, „Vorzeichen“, „Einheitenfaktor“ ohne Zahl)“ und „datekey gleich / +1–5 / +6–30 / > +30 Tage / früher“ – keine genauen Prozente, Faktoren oder Tage, damit sich SF1-Werte nicht aus den EDGAR-Werten zurückrechnen lassen). Kein Schalter in `params.yaml`, weil keine Handelsregel | Diagnose 24.11.: v19b_di_do_b_winbear12 mit EDGAR 18,0 % p. a., mit SF1 6,9 % – klären, welche Quelle wo abweicht |
| Split-Bereinigung der SF1-EPS (C16) | C-02, A-01 (EPS-Vergleiche über einen Split hinweg) | Schalter `implementation.data.sharadar_split_adjust` (Standard **true**, weil Datenfehler; `false` = bisheriges Verhalten, alte `sh_*`-Läufe bis `sh_k` bitgenau). Nur `SharadarFundamentals` (Sharadar-Pfad); EDGAR/Alpaca unverändert. `build-cache` schreibt `data/sharadar_cache/splits.parquet` aus ACTIONS (`action == "split"`, nur Universums-Ticker, Verhältnis > 0 und ≠ 1); fehlt die Datei bei Schalter true → Abbruch mit Hinweis auf `canslim sharadar build-cache`; ACTIONS ist für build-cache jetzt Pflicht. **Eigene Annahmen:** `ACTIONS.value` = neue Aktien je alte Aktie (3:1-Split = 3,0; 1:10-Reverse-Split = 0,1; AAPL 31.08.2020 = 4,0); build-cache prüft das an den Kursen (`close_raw/close` am Handelstag vor dem Split ÷ am Split-Tag ≈ value ± 5 %) und zählt passend/umgekehrt/anders in `build_info.json` (`splits_check`), Warnung, wenn „umgekehrt“ überwiegt. Zum Stichtag `as_of` wird jeder EPS-Wert (ARQ und ARY, nur `epsdil`; Umsatz, Gewinn, Vorsteuergewinn, Eigenkapital nicht) mit `datekey` < Split-Tag ≤ `as_of` durch das Produkt der Verhältnisse dieser Splits geteilt; Splits nach `as_of` nie (kein Lookahead); Werte mit `datekey` ≥ Split-Tag gelten als schon bereinigt (auch nachgereichte ARQ-Zeilen alter Quartale – nie doppelt geteilt). Der Ergebnis-Cache je Aktie zählt bekannte Splits wie Einreichungen als Ereignis. Der Abgleich (`compare-fundamentals`) nutzt die bereinigte Fassung (`SharadarFundamentals.frame_at(symbol, Stichtag)`) für die Screen-Ergebnisse, die Ursachen-Erklärungen abweichender Screen-Ergebnisse (bereinigt zum Screen-Tag) und die Gewinner-Probe (SF1 EPS / EPS Vorjahr bereinigt zum Kaufdatum bzw. Vortag); ein reiner Split-Fall zeigt dort „gleich“, eine verbleibende Abweichung wird nicht mehr als „Split-Faktor“ erklärt. Nur der Quartalsvergleich „Erstmeldung gegen Erstmeldung“ (Abschnitt 1) bleibt bei den Rohwerten (as reported) | Abgleich 26.11.: SF1 ARQ/ARY nicht split-bereinigt → A-01 7.777 und C-02 ~930 abweichende Screen-Ergebnisse „Split-Faktor“ (z. B. PANW, 3:1 2022) |
| Stop nach Nachkauf | LOSS-01: 7–8 % unter dem Kaufpreis | Nach einem Nachkauf gilt der Stop-Abstand ab dem **neuen Durchschnittspreis** (Stop wird nur angehoben, nie gesenkt) | sonst lag der Stop nach Nachkäufen mehr als 8 % bzw. 20 % unter dem Einstand |

**Was das Buch NICHT liefert:** exakte Formeln für EPS-, RS-, Composite-, SMR- und Acc/Dis-Rating (proprietär); konkrete Positionsgrößen in % des Kapitals (nur Anzahl Positionen und Pyramiding-Logik); Slippage- und Kommissionsmodelle; Regeln für Nicht-US-Märkte.

---

### 12.2 Strategie „Mini-ETF“ (Schalter `implementation.strategy: etf`, Stand 10/2026)

Eigene Strategie, **nicht aus dem Buch**: Die CAN-SLIM-Auswahl (Screen, Watchlist, Rangfolge) bleibt, die
Fondsregeln aus §12.1 (5 × 20 %, Pivot-Kauf, Verkaufsregeln §7) werden ersetzt. Anlass: Fahrplan v2–v6 – die
Auswahl ist besser als die übrigen RS-≥-80-Aktien, die Kauf-/Verkaufsregeln mit 5 Positionen verlieren den Vorsprung
(Information Ratio 0,02, ab 2022 weit hinter dem SPY). Code: `src/canslim/trading/etf.py`.

| ID | Regel | Parameter (`implementation.etf`) | Begründung |
|---|---|---|---|
| ETF-K | Wöchentlich (Montag) freie Plätze mit den obersten Watchlist-Aktien füllen: Tier A vor B, dann RS, dann Gruppenrang; höchstens 3 Käufe je Woche, nur aus den Top 10; Größe = Konto / Plätze; Limit Schluss + 3 % | `positions` 15, `max_new_per_week` 3, `top_n` 10, `rebalance_weekday` 0 | breiter als 5 Positionen: weniger Zufall durch einzelne Aktien; Kauf direkt (Diagnose Teil C: sofort kaufen am besten) |
| ETF-01 | Täglich: Schluss > 30 % unter dem höchsten Schluss seit Kauf → Verkauf zur nächsten Eröffnung (gilt ab Kauf, also auch als Verlustgrenze) | `trailing_stop_pct` 30 | Vorgabe Nutzer; weit genug, dass große Gewinner laufen (Buch §7.6 Big-Leader-Schutz), und Schlusskurs statt intraday (v6: Stops wurden in Schwankungen ausgelöst, danach +14 % in 60 T) |
| ETF-02 | Wöchentlich: nach 13 Wochen mehr als 15 Punkte hinter dem SPY seit Kauf → Verkauf | `probation_weeks` 13, `laggard_vs_spy_pct` 15 (`null` = aus) | schwache Positionen ersetzen, aber nicht in den ersten Wochen (v5: frühe Verlierer zu tauschen kostete in beiden Zeiträumen) |
| ETF-X | Schalter: auch Tier-A/B-Aktien, die die Kaufzone übersprungen haben (> 5 % über dem Pivot), bleiben kaufbar; Market-Order statt Limit, damit der Kauf nach einer Kurslücke nicht verfällt | `include_extended` (Standard `false`), `limit_above_close_pct` 3 (`null` = Market) | Wunsch Nutzer; Diagnose: bei 32 von 153 großen Gewinnern lag schon der erste Schluss über dem Pivot mehr als 5 % darüber; Buch BUY-04 (≤ 5 %) gilt im Mini-ETF bewusst nicht |
| ETF-G | Je Industriegruppe höchstens 3 Plätze | `max_per_group` 3 | Klumpenrisiko (wie A6) |
| ETF-S | Nach einem Verkauf 4 Wochen Sperre für dieselbe Aktie | `reentry_cooldown_weeks` 4 | kein sofortiges Zurückkaufen nach ETF-01/02 |
| – | Keine Nachkäufe, kein Trimmen von Gewinnern, kein Kill-Switch, Marktzustand egal; Notbremse V12 optional | `implementation.entry.index_brake` | Gewinner laufen lassen; v6: ohne Nachkäufe besser |

## 13. Quellenzuordnung Fotos → Kapitel

| Fotos | Inhalt |
|---|---|
| IMG_0560–0567 | Einleitung, CAN-SLIM-Überblick (S.3–8) |
| IMG_0568–0668 | Kap. 1: 100 annotierte Gewinner-Charts 1880–2008 (S.10–110) |
| IMG_0669–0710 | Kap. 2: Chartlesen, Bases (S.111–151) |
| IMG_0711–0719 | Kap. 3: C (S.152–160) |
| IMG_0720–0729 | Kap. 4: A, KGV (S.161–170) |
| IMG_0730–0738 | Kap. 5: N (S.171–179) |
| IMG_0739–0744 | Kap. 6: S (S.180–185) |
| IMG_0745–0751 | Kap. 7: L (S.186–192) |
| IMG_0752–0757 | Kap. 8: I (S.193–198) |
| IMG_0758–0795 | Kap. 9: M (S.199–236) |
| IMG_0797–0810 | Kap. 10: Verluste schneiden (S.239–252) |
| IMG_0811–0830 | Kap. 11: Verkaufen und Gewinne (S.253–272) |
| IMG_0831–0859 | Kap. 12: Money Management, Margin, Short, Optionen (S.273–301) |
| IMG_0860–0865 | Kap. 13: 21 Fehler (S.302–307) |
| IMG_0866–0878 | Kap. 14: Modell-Charts (S.311–322) |
| IMG_0879–0895 | Kap. 15: Gruppen und Sektoren (S.323–339) |
| IMG_0896–0937 | Kap. 16: IBD-Nutzung (nur Kennzahl-Definitionen übernommen) (S.340–381) |
| IMG_0938–0948 | Kap. 17: Markt beobachten, News (S.382–392) |
| IMG_0949–0958 | Kap. 18: Fonds/ETFs (S.393–402) |
| IMG_0959–0979 | Kap. 19: Institutionelle Ideen, Fallstudien (S.403–423) |
| IMG_0980–0983 | Kap. 20: Schluss-Checkliste (S.424–427) |

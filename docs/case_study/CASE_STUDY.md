# Case study: building and testing a rule-based CAN SLIM strategy

This document follows the project in the order it happened: a promising result on free data, the doubts about
that data, the re-test on a survivorship-free dataset and the evaluation over a full market cycle with three bear
markets. Every number says which data it comes from.

Figures and numbers are produced by [`tools/case_study.py`](../../tools/case_study.py) from the run results; all
values behind the figures are in [`figures/numbers.json`](figures/numbers.json).

## Summary

| Annual return (CAGR) | Data | Period | Rule variants | Book rules | S&P 500 |
|---|---|---|---|---|---|
| Phase 1: research | Alpaca prices + SEC EDGAR | 2017–2025 | **17.5 %** (10 best) | 1.4 % | 14.9 % |
| Phase 2: re-test, same period | Sharadar, survivorship-free | 2017–2025 | 8.2 % (same 10) | 0.9 % | 14.9 % |
| Phase 3: full market cycle | Sharadar, survivorship-free | 1999–2026 | 1.5 % (9 of the 10) | −0.8 % | 8.1 % |

The research phase produced rule variants that beat the S&P 500 by 2 to 4 points a year. On complete,
survivorship-free data the same variants lost more than half of their return, and over 27 years with three bear
markets none of them beat the index. The book's original rules limited losses in crashes but earned almost nothing.
The edge of the research phase was created by gaps in the free fundamental data and by rules tuned to a single
bull market.

Sharadar results (phases 2 and 3): Data: Sharadar via Nasdaq Data Link. Only aggregated results of my own analysis
are shown; no raw data, prices, fundamentals or stock selections from Sharadar.

## 1. Question and setup

Can William O'Neil's CAN SLIM method be implemented without discretion, and does it beat simply holding the
S&P 500?

- **Universe:** US common stocks on NYSE and Nasdaq with a price of at least USD 15–20 and sufficient liquidity.
- **Funnel:** market direction (M) → earnings tests (C, A) → relative strength ≥ 80 (L) → industry group → base
  detection with pivot (N, S) → ranking into tiers A/B/C and timing (near pivot, building, extended, …).
- **Trading:** buy on a breakout or from the watchlist in the buy zone (pivot to +5 %), at most 5 positions,
  sell rules from the book (stop loss, profit target, weakness signals) plus portfolio rules.
- **Backtest:** daily simulation, screens on two weekdays a week, orders at the next open with 10 bp slippage,
  starting capital USD 100,000, benchmark SPY.
- **Target, fixed in advance:** at least +2 points a year above SPY, a Sharpe or Sortino ratio at least as high as
  SPY's, a maximum drawdown of at most 1.2 × SPY's, and SPY beaten in both halves of the test period.

Rule details and thresholds: [README](../../README.md#what-is-implemented) and
[`config/params.yaml`](../../config/params.yaml), with the page number of the book for every value.

## 2. Phase 1: research on free data

### Why I started with Alpaca and SEC EDGAR

Both sources are free. Alpaca is also the broker for paper trading, so the backtest and the live system used the
same prices. SEC EDGAR provides the company filings with their filing date, which makes point-in-time fundamentals
possible: a quarter only becomes visible on the day it was filed.

Three limits were known from the start: Alpaca's daily prices begin in 2016; they cover only stocks that are still
listed today (survivorship bias); and 14–17 % of the stocks with RS ≥ 80 had no complete EDGAR data for the earnings
tests.

### The book rules first: almost always in cash

The first backtest used every book rule as written. It returned **1.4 % a year** against 14.9 % for SPY. The
reason was not bad stock picking: the system was invested only **6.6 % of the time** and made 26 trades in nine
years. The book's protections (buy only in a confirmed uptrend, tighter stops and a cash quota in weak markets,
stop the buying after a series of losses) kept it out of the market almost entirely.

### The research path: one change at a time

![Research path](figures/research_path.png)

| Step | Change | CAGR | Max. drawdown | Invested |
|---|---|---|---|---|
| Book rules | all defaults | 1.4 % | −15.5 % | 7 % |
| Watchlist | buy from the watchlist in the buy zone; book protections off | 1.9 % | −28.5 % | 48 % |
| All markets | buy in every market state | 7.1 % | −44.7 % | 89 % |
| Ride winners | 20 % stop, no +20 % profit target, sell big winners only below the 30-week line | 13.2 % | −52.6 % | 94 % |
| No pyramiding | no add-on purchases (new baseline) | 13.5 % | −37.0 % | 91 % |
| Best run | ranking of candidates by a score plus a stop in bear markets | **19.2 %** | −39.6 % | 87 % |

S&P 500 over the same period: 14.6–14.9 % a year (the end date moved with the data).

### Learning to measure noise

The same baseline rules, run on four different pairs of screening weekdays, returned between **8.7 % and 15.0 %**
a year. The weekday alone moved the result by more than most rule changes. From then on every variant was run on
all four weekday pairs and compared pairwise with the baseline of the same round. A variant was only adopted if it
won on average and in at least 3 of 4 pairs, before 2022 and after, if neighbouring parameter values were also good
(a plateau, not a spike), and if it did not lose in an untouched hold-out period (November 2025 – November 2026).

The best variants passed these tests. The adopted rule set returned 19.7 % a year in the untouched hold-out period
against 11.8 % for SPY (mean of the four weekday pairs) and survived three times the trading costs. With a Sharpe
ratio of 0.71–0.84 against 0.84 for SPY it was still slightly short of the target, but close.

### What the screening actually selects

The backtest stores every screen. For the best variant that is about 300,000 stock-days (≈ 340 stocks with RS ≥ 80
per screen, 886 screens), each with its return over the following 21, 63 and 126 trading days. This answers a
question the equity curve hides: is the funnel picking better stocks, or does the profit come from somewhere else?

![Watchlist funnel](figures/watchlist_funnel.png)

| Funnel stage (Alpaca data, 2017–2025) | stock-days | excess return vs SPY after 63 days (mean / median) | beat SPY | +50 % within 6 months |
|---|---|---|---|---|
| RS rating ≥ 80 | 291,355 | −0.1 / −1.9 pts | 45.5 % | 8.7 % |
| + earnings tests C and A passed | 69,194 | −0.2 / −1.3 pts | 46.9 % | 7.6 % |
| Tier A/B (all must-rules + base) | 10,159 | +0.6 / −1.1 pts | 47.1 % | 6.7 % |
| Watchlist (A/B, near pivot or building) | 7,031 | +0.1 / −1.3 pts | 46.6 % | 5.2 % |
| Buy candidate (market confirmed) | 461 | −0.6 / −1.9 pts | 45.6 % | 2.2 % |
| Breakout day | 83 | −0.9 / −2.3 pts | 43.4 % | 3.6 % |

No stage of the funnel selected stocks that beat the index on average, and fewer than half of the selected stocks
beat SPY at every stage, even on survivor-only data, which flatters the numbers. The earnings tests did not help,
and the exact buy point was not an edge either.

The profit came from very few trades:

![Profit concentration](figures/profit_concentration.png)

The best variant made 256 trades with a median return of +0.3 %. **The 10 best trades produced 99 % of the total
profit** (HOOD, STRL, SOFI, FIX in 2025, SEDG 2020, CUBI 2021, …). With at most five positions, whether those few
winners happen to get a free slot decides the result, which is why the screening weekday moved returns by several
points. Stop losses (−181k $) and exits on weak relative strength (−107k $) were paid for by a handful of
"exhaustion gap" sales after long runs (+397k $).

### Why I moved to a second data source

At this point the result looked good, but four things made me distrust it:

1. **Survivorship bias.** Alpaca only knows stocks that still exist. A momentum strategy that buys strong stocks
   might have picked many that later collapsed and disappeared from the data.
2. **One market regime.** 2016–2025 contains only the short bear markets of 2020 and 2022. The rules that helped
   most had removed exactly the book's bear-market protections.
3. **Data gaps.** EDGAR had no usable earnings history for a sixth of the candidates.
4. **Fragility.** A result that rests on ten trades can disappear with small changes in the data.

So I bought a personal licence for Sharadar Core US Equities (via Nasdaq Data Link): daily prices from 1998,
delisted companies and point-in-time fundamentals. The plan was to re-run the ten best variants unchanged, first on
the same period, then over the full history.

## 3. Phase 2: the same rules on survivorship-free data

**The ten best variants fell from 17.5 % to 8.2 % a year** on the same period (2017–2025). Not one met the target
or beat SPY. Drawdowns got deeper (mean −45 % instead of −38 %), and the Sharpe ratios fell from 0.71–0.84 to
0.30–0.74 (SPY 0.84).

![Overfitting comparison](figures/overfitting.png)

The best research variant shows how the gap built up year by year:

![Same rules, two data sources](figures/years_alpaca_vs_sharadar.png)

| Year | Alpaca + EDGAR | Sharadar | S&P 500 |
|---|---|---|---|
| 2017 (from March) | +13.8 % | +37.2 % | +14.9 % |
| 2018 | −6.8 % | −13.8 % | −5.0 % |
| 2019 | +25.9 % | +11.2 % | +31.1 % |
| 2020 | +55.0 % | +17.0 % | +18.5 % |
| 2021 | +33.3 % | +6.7 % | +28.6 % |
| 2022 | −32.3 % | −38.3 % | −18.2 % |
| 2023 | +38.5 % | +24.4 % | +26.2 % |
| 2024 | +20.9 % | +9.5 % | +24.9 % |
| 2025 (to October) | +45.3 % | +23.0 % | +17.4 % |
| **CAGR** | **19.2 %** | **6.3 %** | **14.8 %** |

### Diagnosis: which part of the data made the difference?

The obvious suspect was survivorship bias. To check it, I changed one data component at a time, starting from the
Alpaca result of the best variant:

![Diagnosis ladder](figures/diagnosis_ladder.png)

Sharadar prices, the market-timing data, the full listed universe and even the delisted companies changed the
result by less than one point each. **The fundamental data alone cost 11 points.** Survivorship bias was not the
problem.

A reconciliation of both fundamental sources over 4,528 stocks (2015–2025) explained why:

- Filing dates agree (96 % on the same day) and reported values mostly agree, so neither source contains
  look-ahead.
- SEC EDGAR has **gaps**: missing quarters or years for many companies. Where data is missing, the earnings tests
  fail. With complete data about 2.7 times as many additional stock-days pass the tests, and these extra candidates
  did worse afterwards (+2.5 % vs +3.0 % over 60 days).
- With only five slots, the additional, weaker candidates displaced the few big winners.
- One real bug was found and fixed along the way: per-share figures were compared across stock splits without
  adjustment. Fixing it point-in-time changed the average result by only 0.1 points.

**The research-phase edge was an accident of missing data.** The gaps had worked as an unintended quality filter.

## 4. Phase 3: a full market cycle, 1999–2026

The next question was whether the rules work at all over a long period. I ran the ten best variants unchanged
(nine runs finished) and the book rules with all defaults (on all four weekday pairs) over 27 years with three bear
markets: the dot-com bust 2000–02, the financial crisis 2008 and 2022.

| Run (Sharadar, 1999–2026) | CAGR | Max. drawdown | Sharpe | Invested | CAGR until 2021 | CAGR from 2022 |
|---|---|---|---|---|---|---|
| Best variant (v17_di_do_bear8) | 7.3 % | −74 % | 0.40 | 86 % | 5.7 % | 15.0 % |
| Other 8 variants | −4.6 … 3.6 % | −83 … −96 % | −0.05 … 0.27 | 74–88 % | −4.1 … 3.7 % | −6.6 … 3.6 % |
| 9 variants, mean | 1.5 % | | | | | |
| Book rules (4 weekday pairs) | −2.0 … 0.3 % | −44 … −54 % | −0.20 … 0.08 | 18–20 % | −1.9 … 0.4 % | −1.9 … 2.1 % |
| S&P 500 | 8.1 % | −55 % | 0.50 | 100 % | 7.8 % | 9.2 % |

![Portfolio value 1999-2026](figures/portfolio_value_1999_2026.png)

Starting with USD 100,000 in March 1999, the S&P 500 grew to about USD 860,000 by November 2026, the best variant to
about USD 700,000, the average of the nine variants to about USD 200,000, and the book rules ended at about
USD 83,000, below the starting capital.

### Results by market phase

![Market phases](figures/market_phases.png)

| Phase | Market | 9 variants: mean (range) | variants beating SPY | Book rules | S&P 500 |
|---|---|---|---|---|---|
| 1999 (from March) | dot-com boom | +131 % (+98 … +163 %) | 9 of 9 | +8 % | +15 % |
| 2000–02 | dot-com bust | −69 % (−80 … −55 %) | 0 of 9 | −36 % | −38 % |
| 2003–07 | bull market | +19 % (−21 … +77 %) | 0 of 9 | +44 % | +81 % |
| 2008 | financial crisis | −46 % (−61 … −33 %) | 1 of 9 | −8 % | −37 % |
| 2009–19 | long bull market | +175 % (+54 … +329 %) | 0 of 9 | −8 % | +346 % |
| 2020–21 | COVID crash and rebound | +33 % (+13 … +60 %) | 1 of 9 | −1 % | +52 % |
| 2022 | bear market | −32 % (−41 … −20 %) | 0 of 9 | −16 % | −18 % |
| 2023–26 | bull market (to November) | +55 % (+5 … +193 %) | 1 of 9 | +18 % | +89 % |

What the phases show:

- **Bubbles help, crashes destroy.** The variants more than doubled in the 1999 bubble and lost more than two thirds
  in 2000–02. Without the bear-market protections, a strategy that buys the strongest stocks is fully invested when
  momentum turns.
- **Bear markets:** the variants lost more than the index in every bear market (2000–02, 2008, 2022). The rules that
  had been switched off during the research phase were exactly the ones that matter here.
- **Bull markets:** the variants also trailed the index in every long bull market (2003–07, 2009–19, 2023–26) except
  for single variants. A concentrated portfolio of five momentum stocks with stops is often stopped out and misses
  long, broad rallies.
- **The book rules protect, but do not earn:** −8 % in 2008 against −37 % for SPY, and −16 % in 2022 against −18 %,
  but also −8 % over the entire bull market 2009–19 against +346 %. Invested only about 20 % of the time, with about
  one winning trade in four, and a 7–8 % stop combined with a +20 % profit target that cuts winners short.

### The market-direction signal

The market-direction signal (M) looked like a strong timing tool in 2017–2025: the S&P 500 rose 45 % a year on
"confirmed uptrend" days. Over 27 years the same signal carries no information; the index rose more in the other
states.

![Market signal](figures/market_signal.png)

## 5. Lessons

1. **Data quality is a hidden parameter.** Gaps in free fundamental data acted as an unintended quality filter and
   created the entire edge. Testing on a second, independent source is not optional.
2. **One market regime is not a test.** Rules optimised on 2017–2025 removed exactly the protections that matter in
   bear markets. A strategy has to be judged across several cycles, phase by phase.
3. **Count your experiments.** About 180 logged variants on nine years of data, with results dominated by ten
   trades, make it likely that the best variants look good by chance. Noise analysis and the hold-out period caught
   part of this, but not the data problem.
4. **Decompose before you conclude.** The obvious explanation (survivorship bias) was wrong; the diagnosis ladder
   found the real one in four runs.
5. **Measure the selection, not only the portfolio.** The forward returns of all screened stocks show directly that
   the funnel adds no edge, something the equity curve could not show.

## 6. What I would do differently

Start with survivorship-free data and the longest available history; write hypotheses down before testing; split
the data into a development period (for example until 2010) and a test period that is used once; adjust performance
statistics for the number of trials (for example with the deflated Sharpe ratio); and always compare against simple
alternatives such as SPY, a momentum ETF or SPY with a 200-day trend filter.

---

*Data: Sharadar via Nasdaq Data Link for all survivorship-free results (phases 2 and 3). Sharadar data is used under
a personal licence; only aggregated results of my own analysis are shown, no raw data. Results of phase 1 use Alpaca
prices and SEC EDGAR filings and are also shown at stock level.*

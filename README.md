# CAN SLIM backtest: a rule-based implementation and why it does not beat the market

[![tests](https://github.com/PurpleRhine/canslim-backtest/actions/workflows/tests.yml/badge.svg)](https://github.com/PurpleRhine/canslim-backtest/actions/workflows/tests.yml)

A complete, tested implementation of William O'Neil's CAN SLIM method (*How to Make Money in Stocks*, 4th ed.) for
US stocks: screening, market timing, buy and sell rules, portfolio management, a point-in-time backtester, paper
trading via Alpaca and a read-only monitoring dashboard.

This README tells the project in the order it happened. I started on free data and found rule variants that beat the
S&P 500. I then distrusted that result, bought a survivorship-free dataset and re-ran the same rules. The edge
disappeared, and over a full market cycle with three bear markets none of the variants beat the index. The negative
result, and how I found out where the positive one came from, is the main outcome of the project.

| Annual return (CAGR) | Data | Period | 10 best rule variants | Book rules | S&P 500 |
|---|---|---|---|---|---|
| 1. Research | Alpaca prices + SEC EDGAR | 2017–2025 | 17.5 % | 1.4 % | 14.9 % |
| 2. Re-test, same period | Sharadar, survivorship-free | 2017–2025 | 8.2 % | 0.9 % | 14.9 % |
| 3. Full market cycle | Sharadar, survivorship-free | 1999–2026 | 1.5 % (9 runs) | −0.8 % | 8.1 % |

Results on Sharadar data (rows 2 and 3): Data: Sharadar via Nasdaq Data Link. Only aggregated results of my own
analysis are shown.

The full evaluation with all tables and figures is in [docs/case_study/CASE_STUDY.md](docs/case_study/CASE_STUDY.md).

## 1. Where I started: Alpaca and SEC EDGAR

I began with free data. Alpaca was already the broker for paper trading, so the backtest used the same daily prices
as the live system. SEC EDGAR supplies company filings with their filing date, which lets the backtest see a quarter
only from the day it was filed.

The first backtest followed the book exactly and returned 1.4 % a year against 14.9 % for the S&P 500. The rules
were not picking bad stocks. The book's protections (buy only in a confirmed uptrend, cash in weak markets, stop
buying after a series of losses) kept the system in cash 93 % of the time.

From there I changed one rule at a time. Buying from the watchlist, buying in every market state, a wider stop
without a fixed profit target and a ranking of candidates raised the return step by step, up to 19.2 % a year for
the best variant.

![Research path on Alpaca data](docs/case_study/figures/research_path.png)

Along the way I learned how noisy these numbers are. The same rules, screened on four different pairs of weekdays,
returned anything from 8.7 % to 15.0 % a year. From then on every variant ran on all four weekday pairs, was compared
pairwise with the baseline, had to work before and after 2022 and had to hold up in an untouched hold-out period.
About 180 variants were run in total. The ten best returned 17.5 % a year on average against 14.9 % for the
index, with similar risk-adjusted returns (Sharpe ratio 0.71 to 0.84 against 0.84).

## 2. Why I moved to Sharadar

The result looked good, but I did not trust it, for four reasons. Alpaca only has stocks that still trade today, so
a momentum strategy is never shown the strong stocks that later collapsed. Its daily prices start in 2016, which
covers one long bull market with two short corrections. About a sixth of the candidates had incomplete earnings data
in EDGAR. And the best variant made 99 % of its profit with ten trades, so small changes in the data could move the
whole result.

I therefore bought a personal licence for Sharadar Core US Equities via Nasdaq Data Link: daily prices from 1998,
delisted companies and point-in-time fundamentals. The plan was to run the ten best variants unchanged, first on
the same period and then on the full history.

## 3. The same rules on survivorship-free data

On the same period the ten variants fell from 17.5 % to 8.2 % a year. None of them beat the index, drawdowns got
deeper and the Sharpe ratios dropped to 0.30 to 0.74.

![Same variants on both data sources](docs/case_study/figures/overfitting.png)

I expected survivorship bias to be the cause and tested it by swapping one data component at a time. Prices,
market data, the full universe and the delisted stocks each changed the result by less than one point. The
fundamental data alone cost 11 points. A reconciliation of both sources over 4,528 stocks showed why: filing dates
and values agree, but EDGAR has gaps, and where data was missing the earnings tests failed. The gaps had worked as an
accidental quality filter that kept weaker candidates out of the five portfolio slots.

![Diagnosis ladder](docs/case_study/figures/diagnosis_ladder.png)

## 4. A full market cycle, 1999–2026

The last question was whether the rules work over a long period at all. Over 27 years with three bear markets, the
best variant returned 7.3 % a year against 8.1 % for the S&P 500, with a drawdown of 74 % against 55 %. The average
of the nine variants was 1.5 % a year. The book rules ended below their starting capital.

![Portfolio value 1999-2026](docs/case_study/figures/portfolio_value_1999_2026.png)

Split by market phase, the pattern is clear. The variants more than doubled in the 1999 bubble and lost more than
two thirds in 2000–02. They lost more than the index in every bear market and trailed it in every long bull market.
The book rules did protect capital in crashes (−8 % in 2008 against −37 % for the index) but missed the bull markets
almost completely, because they were invested only about a fifth of the time.

![Results by market phase](docs/case_study/figures/market_phases.png)

## What I learned

1. Data quality is a hidden parameter. Gaps in free fundamental data created the entire research edge, and only a
   second, independent source revealed it.
2. One market regime is not a test. The changes that helped most in 2017–2025 removed exactly the protections that
   matter in bear markets.
3. The number of experiments matters. With about 180 variants on nine years of data and results driven by ten
   trades, the best variants are likely to look good by chance.
4. It pays to decompose a result before explaining it. The obvious explanation, survivorship bias, was wrong.
5. Measuring the whole selection shows more than the equity curve. The stocks the screen picked did not beat the
   index on average at any stage of the funnel.

With hindsight I would start with survivorship-free data and the longest history available, fix a test period that
is used only once, and correct the performance statistics for the number of variants tried.

## What is implemented

Every threshold lives in [`config/params.yaml`](config/params.yaml) with the page number from the book; the full rule
book with derivations is [`docs/CANSLIM_Regelwerk.md`](docs/CANSLIM_Regelwerk.md) (German). My own assumptions are kept
separately under `implementation:` so that book values and design decisions never mix.

| Letter | Rule (book default) | Module |
|---|---|---|
| **C** – current earnings | quarterly EPS ≥ +25 % year over year (minimum 18–20 %), sales ≥ +25 % or accelerating for 3 quarters | `screen/fundamentals.py` |
| **A** – annual earnings | EPS growth ≥ 25 % in each of the last 3 years, ROE ≥ 17 % | `screen/fundamentals.py` |
| **N** – new highs / bases | cup with handle (7–65 weeks, 12–33 % deep, handle ≤ 12 %), flat base (≥ 5 weeks, ≤ 15 %), pivot point, buy zone pivot … +5 % | `screen/bases.py` |
| **S** – supply and demand | breakout volume ≥ +40 % above the 50-day average, price ≥ $15/$20 | `screen/universe.py`, `screen/bases.py` |
| **L** – leader | relative-strength rating ≥ 80 (percentile vs all stocks), RS line, industry group rank | `screen/technicals.py`, `screen/groups.py` |
| **I** – institutional sponsorship | *not automated* (no point-in-time 13F data in the backtest) | – |
| **M** – market direction | distribution days (≥ 0.2 % down on higher volume, 5–6 in 4–5 weeks), follow-through day → confirmed uptrend / under pressure / correction | `market/direction.py` |
| Sell rules | stop loss 7–8 %, +20–25 % profit target, tighter stops and ≥ 25 % cash in weak markets, climax/exhaustion signs, break below the 10-week line on volume | `trading/risk.py`, `trading/manager.py` |

The qualitative part of **N** (new products, new management) and **I** cannot be checked mechanically. The live system
lets an LLM review the final candidates for these; the backtest never does (that would leak future knowledge).

## Engineering

- **Point-in-time fundamentals:** a value is only visible from its SEC filing date (`filed <= as_of`); fiscal Q4 is
  derived from the 10-K; split-adjustment of per-share data uses only splits known at the time.
- **Survivorship-free universe:** a second data source (Sharadar via Nasdaq Data Link) with delisted stocks, positions
  closed at the last price when a stock delists. Raw data stays on the server; only aggregated results are published.
- **Realistic execution:** orders at the next open with slippage, limit orders in the buy zone, no partial fills.
- **Research hygiene:** every variant is logged, results are compared across four screening weekdays (noise level
  ±2.7 points a year), an untouched hold-out period, a diagnosis ladder to attribute differences to individual data
  components, and a full data reconciliation between both fundamental sources.
- **Operations:** backtests ran on a small Linux server through a job queue that only accepts whitelisted commands;
  a read-only dashboard (`terminal/`) and paper trading via Alpaca. The deployment scripts are not part of this
  repository.
- **More than 300 unit tests** (`pytest`), all offline with synthetic data.

```
src/canslim/
  market/      market direction (M)
  screen/      universe → fundamentals (C, A) → technicals (L) → groups → bases (N, S) → ranking
  trading/     risk and sell rules, portfolio manager, broker (Alpaca)
  backtest/    engine, simulated broker, report, diagnosis
  data/        prices (Alpaca), SEC EDGAR, Sharadar import, local store
  pipeline/    screen, daily check, backtest runs, data reconciliation
terminal/      read-only dashboard (Streamlit)
tools/         helper scripts, case-study figures
```

A guided walk through the code, in the order I would explain it: [docs/CODE_TOUR.md](docs/CODE_TOUR.md).

## Quick start (no API keys, synthetic data)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
pytest
canslim screen --demo
canslim backtest --demo
```

Running against real data needs Alpaca (paper) keys and a SEC user agent in `.env` (see
[`.env.example`](.env.example)); the survivorship-free runs additionally need a Sharadar subscription.

## How this project was built

Built with AI coding assistance (Claude Code). The research questions, the design decisions and the interpretation of the results are my own. I have reviewed all of the code and the results, and I can explain every part of them.

## Disclaimer

Research project, not investment advice. Backtests are simulations; the results above show how easily they mislead.

## License

Code under the MIT licence ([LICENSE](LICENSE)). Market data belong to their providers and are not part of this
repository.

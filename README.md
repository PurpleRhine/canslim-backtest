# CAN SLIM backtest: a rule-based implementation and why it does not beat the market

[![tests](https://github.com/PurpleRhine/canslim-backtest/actions/workflows/tests.yml/badge.svg)](https://github.com/PurpleRhine/canslim-backtest/actions/workflows/tests.yml)

A complete, tested implementation of William O'Neil's **CAN SLIM** method (*How to Make Money in Stocks*, 4th ed.)
for US stocks: screening, market timing, buy/sell rules, portfolio management, a point-in-time backtester,
paper trading via Alpaca and a read-only monitoring dashboard.

**The main result is negative, and documented:** strategy variants that beat the S&P 500 by 2–4 points a year in my
research (2017–2025) turned out to be the product of incomplete fundamental data and rules tuned to a single bull
market. On survivorship-free data and a full market cycle (1999–2026), neither the optimised variants nor the
original book rules beat the index.

![Overfitting comparison](docs/case_study/figures/overfitting.png)

| Annual return (CAGR) | 2017–2025 | 1999–2026 |
|---|---|---|
| 10 best variants, research data (Alpaca prices + SEC EDGAR) | **17.5 %** | – |
| same 10 variants, survivorship-free data | 8.2 % | 1.5 % |
| original book rules, survivorship-free data | 0.9 % | −0.8 % |
| S&P 500 (SPY) | 14.9 % | 8.1 % |

Survivorship-free results: Data: Sharadar via Nasdaq Data Link. Only aggregated results of my own analysis are shown.

The full write-up with all figures is in **[docs/case_study/CASE_STUDY.md](docs/case_study/CASE_STUDY.md)**.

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

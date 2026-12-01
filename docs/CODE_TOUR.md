# Code tour

A guided path through the code in the order I would explain it, for example when sharing my screen. Each stop
names the file and the function to open. Identifiers are in English; most comments and docstrings are in German.

## 1. Entry point and configuration

- [`src/canslim/cli.py`](../src/canslim/cli.py), `main()`: the commands `canslim screen`, `daily`, `market`,
  `backtest`, `report` and `compare`. `canslim screen --demo` and `canslim backtest --demo` run on synthetic data
  without any API keys.
- [`config/params.yaml`](../config/params.yaml): every threshold from the book, with the page number as a comment
  (for example `rs_rating_min: 80  # [S.189]`). My own design decisions are kept separately under
  `implementation:`, so book values and assumptions never mix.
- [`src/canslim/config.py`](../src/canslim/config.py), `load_params()`: loads this file once; the rest of the code
  reads values from it and contains no hard-coded thresholds.

## 2. Market direction (M)

[`src/canslim/market/direction.py`](../src/canslim/market/direction.py), `compute_market_timeline()`: counts
distribution days and detects follow-through days on index ETFs, and returns one of three states for every day:
confirmed uptrend, uptrend under pressure, correction. The screen and the sell rules both read this state.

## 3. The screening funnel

[`src/canslim/screen/screener.py`](../src/canslim/screen/screener.py), `screen_universe()`: runs the funnel for one
date. The live pipeline and the backtest call the same function, so there is only one implementation of the rules.

| Stage | File, function | Rules |
|---|---|---|
| 1. Universe | `screen/universe.py`, `universe_filter()` | price, liquidity, exchange |
| 2. Earnings (C, A) | `screen/fundamentals.py`, `evaluate_fundamentals()` | quarterly and annual EPS growth, sales, ROE |
| 3. Relative strength (L) | `screen/technicals.py`, `rs_ratings()` | RS rating as a percentile against all stocks |
| 4. Industry group | `screen/groups.py`, `group_table()` | group rank from SIC codes |
| 5. Bases (N, S) | `screen/bases.py`, `detect_base()`, `timing_state()` | cup with handle, flat base, pivot, buy zone |
| 6. Ranking | `screen/ranking.py`, `rank()`, `is_buy_candidate()` | tiers A/B/C, must and should rules |

A good function to show in detail is `yoy_growth()` in `screen/fundamentals.py`: it finds the same quarter of the
previous year with a binary search and returns NaN when the previous value is not positive, because growth is not
defined then.

## 4. Trading rules

- [`src/canslim/trading/risk.py`](../src/canslim/trading/risk.py): pure functions without a broker, for example
  `initial_stop()`, `max_positions()`, `tight_stop_pct()` and `climax_run()` (the book's sell signals).
- [`src/canslim/trading/manager.py`](../src/canslim/trading/manager.py), `manage_day()`: the daily portfolio
  routine after the close. It applies the sell rules, the cash quota in weak markets and the buy decisions, and it
  is used unchanged by the backtest and by paper trading.

## 5. Backtest without look-ahead

[`src/canslim/backtest/engine.py`](../src/canslim/backtest/engine.py), `run_backtest()`: the main loop runs day by
day.

1. `sim.open_day()` fills the orders placed on the previous evening at today's open, with slippage
   ([`backtest/simbroker.py`](../src/canslim/backtest/simbroker.py)).
2. On screening weekdays, `screen_universe()` runs with data up to that day only.
3. `manage_day()` receives price history cut at today (`ind[s].loc[:d]`) and places tomorrow's orders.
4. Delisted stocks are closed at their last price (survivorship-free runs).

Fundamentals are point-in-time: in [`src/canslim/data/edgar.py`](../src/canslim/data/edgar.py), `_known_as_of()`
keeps only values with `filed <= as_of`, so a quarter only becomes visible on the day it was filed with the SEC.

## 6. Results and diagnosis

- [`src/canslim/backtest/report.py`](../src/canslim/backtest/report.py), `perf()`, `benchmark()` and
  `build_report()`: CAGR, drawdown, Sharpe, comparison with SPY and the attribution of results to individual rules.
- [`tools/case_study.py`](../tools/case_study.py): builds the figures of the
  [case study](case_study/CASE_STUDY.md) from aggregated run results.

## 7. Tests worth showing

All tests run offline on synthetic data (`pytest`).

- `tests/test_fundamentals.py::test_point_in_time_hides_unfiled_quarter_and_derives_q4`: a quarter that has not
  been filed yet is invisible, and Q4 is derived from the annual report.
- `tests/test_bear_stop.py::test_bear_signal_has_no_lookahead`: the bear-market signal does not change when future
  prices change.
- `tests/test_terminal_readonly.py`: the dashboard cannot place orders or write outside its cache.
- `tests/test_bases.py`, `tests/test_market_direction.py`, `tests/test_sell_rules.py`: the book's patterns and rules
  on small, hand-made price series.

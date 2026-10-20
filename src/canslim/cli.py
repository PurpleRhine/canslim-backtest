"""Kommandozeile:

    canslim screen   [--demo] [--date YYYY-MM-DD] [--symbols AAPL,MSFT]
    canslim daily    [--demo]
    canslim market   [--demo]
    canslim backtest [--demo] --start 2020-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date

import pandas as pd


def _date(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="canslim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("screen", "daily", "market", "backtest"):
        p = sub.add_parser(name)
        p.add_argument("--demo", action="store_true", help="synthetische Daten, keine Keys nötig")
        p.add_argument("--date", default=None)
        if name == "screen":
            p.add_argument("--symbols", default=None)
        if name == "backtest":
            p.add_argument("--start", default=None)
            p.add_argument("--end", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "screen":
        from canslim.pipeline.runs import full_screen

        syms = args.symbols.split(",") if args.symbols else None
        res = full_screen(_date(args.date), demo=args.demo, symbols=syms)
        cols = ["symbol", "tier", "timing", "buy_candidate", "rs_rating", "close", "pivot", "pct_from_pivot",
                "base_type", "base_weeks", "base_depth_pct", "must_failed"]
        print(res[cols].head(30).to_string() if not res.empty else "keine Treffer")

    elif args.cmd == "daily":
        from canslim.pipeline.runs import daily_check

        print(json.dumps(daily_check(_date(args.date), demo=args.demo), indent=2, default=str))

    elif args.cmd == "market":
        from canslim.market.direction import compute_market_timeline
        from canslim.pipeline.runs import make_price_provider

        prov = make_price_provider(args.demo)
        end = _date(args.date) or date.today()
        bars = prov.get_bars(["SPY", "QQQ", "DIA"], end - pd.Timedelta(days=400), end)
        tl = compute_market_timeline({k: v for k, v in bars.items() if k in ("SPY", "QQQ", "DIA")})
        print(json.dumps(tl.summary(), indent=2, default=str))

    elif args.cmd == "backtest":
        from canslim.backtest.engine import BacktestConfig, run_backtest
        from canslim.data import store
        from canslim.data.prices import SyntheticPriceProvider

        if args.demo:
            bars = SyntheticPriceProvider(n_symbols=60, days=900).get_bars()
        else:
            bars = store.load_all_bars()
            if not bars:
                raise SystemExit("Keine lokalen Kursdaten. Erst 'canslim screen' laufen lassen oder Daten laden.")
        any_idx = next(iter(bars.values())).index
        start = pd.Timestamp(args.start) if args.start else any_idx[300]
        end = pd.Timestamp(args.end) if args.end else any_idx[-1]
        fund = None
        if not args.demo:
            from canslim.pipeline.runs import make_fundamentals

            fund = make_fundamentals()
        cfg = BacktestConfig(start=start, end=end, allow_missing_must=args.demo)
        res = run_backtest(bars, cfg, fund, exchanges=None if args.demo else store.load_exchanges())
        out = store.runs_dir() / f"backtest_{start.date()}_{end.date()}"
        res.equity.to_frame().to_parquet(out.with_suffix(".equity.parquet"))
        res.trades.to_parquet(out.with_suffix(".trades.parquet"))
        out.with_suffix(".stats.json").write_text(json.dumps(res.stats(), indent=2))
        print(json.dumps(res.stats(), indent=2))


if __name__ == "__main__":
    main()

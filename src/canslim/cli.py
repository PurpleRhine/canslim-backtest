"""Kommandozeile:

    canslim screen   [--demo] [--date YYYY-MM-DD] [--symbols AAPL,MSFT]
    canslim daily    [--demo]
    canslim market   [--demo]
    canslim backtest [--demo] --start 2020-01-01 --end 2024-12-31
    canslim check-bars [--symbols SPY,QQQ,AAPL] [--days 5]   (Alpaca-Tageskerzen vs. Minutenbalken)
    canslim resume                                           (Kill-Switch C3 aufheben, Höchststand neu ab heute)
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date

import pandas as pd

from canslim.config import market_today


def _date(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="canslim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cb = sub.add_parser("check-bars")
    cb.add_argument("--symbols", default="SPY,QQQ,DIA,AAPL,NVDA")
    cb.add_argument("--days", type=int, default=5)
    sub.add_parser("resume", help="Kill-Switch (C3) aufheben; der Höchststand wird beim nächsten Lauf neu gesetzt")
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
        end = _date(args.date) or market_today()
        bars = prov.get_bars(["SPY", "QQQ", "DIA"], end - pd.Timedelta(days=400), end)
        tl = compute_market_timeline({k: v for k, v in bars.items() if k in ("SPY", "QQQ", "DIA")})
        print(json.dumps(tl.summary(), indent=2, default=str))

    elif args.cmd == "resume":
        from canslim.data import store

        pf = store.load_portfolio()
        print(f"Kill-Switch war {'AKTIV' if pf.halted else 'nicht aktiv'} (Höchststand {pf.equity_peak}).")
        pf.halted, pf.equity_peak = False, None
        store.save_portfolio(pf)
        print("Aufgehoben: Käufe wieder erlaubt; der Höchststand startet beim nächsten täglichen Check neu.")

    elif args.cmd == "check-bars":
        from canslim.config import load_secrets
        from canslim.data.verify import check_bars

        sec = load_secrets()
        if not sec.has_alpaca:
            raise SystemExit("Keine Alpaca-Keys in .env")
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        for sym, df in check_bars(sec.alpaca_key, sec.alpaca_secret, args.symbols.split(","), args.days).items():
            print(f"\n=== {sym}")
            print(df.to_string(index=False) if not df.empty else "keine Daten")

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
        if args.demo:
            from canslim.pipeline.runs import demo_sic_map

            sic_map = demo_sic_map(list(bars))
        else:
            from canslim.pipeline.runs import load_sic_map

            # alle Symbole der Kursablage: auch Aktien, die nur früher im Universum waren, brauchen ihre Gruppe
            sic_map = load_sic_map(sorted(bars), fund)
            if not sic_map:
                logging.warning("Keine SIC-Codes (data/sic.json) – erst 'canslim screen' laufen lassen. "
                                "Ohne Gruppen fehlt G-05 (MUST): höchstens Tier C, also keine Käufe.")
        res = run_backtest(bars, cfg, fund, exchanges=None if args.demo else store.load_exchanges(),
                           sic_map=sic_map)
        out = store.runs_dir() / f"backtest_{start.date()}_{end.date()}"
        res.equity.to_frame().to_parquet(out.with_suffix(".equity.parquet"))
        res.trades.to_parquet(out.with_suffix(".trades.parquet"))
        out.with_suffix(".stats.json").write_text(json.dumps(res.stats(), indent=2))
        print(json.dumps(res.stats(), indent=2))


if __name__ == "__main__":
    main()

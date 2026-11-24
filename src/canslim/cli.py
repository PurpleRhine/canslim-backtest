"""Kommandozeile:

    canslim screen   [--demo] [--date YYYY-MM-DD] [--symbols AAPL,MSFT]
    canslim daily    [--demo]
    canslim market   [--demo]
    canslim backtest [--demo] --start 2020-01-01 --end 2024-12-31
    canslim check-bars [--symbols SPY,QQQ,AAPL] [--days 5]   (Alpaca-Tageskerzen vs. Minutenbalken)
    canslim resume                                           (Kill-Switch C3 aufheben, Höchststand neu ab heute)
    canslim history --start 2016-01-01                       (Kurshistorie für den Backtest laden)
    canslim report v2c_alles                                 (Diagnose eines gespeicherten Backtests)
    canslim compare 'v6_*' v4L_lang                          (Läufe gegen die Messlatte, eine Zeile je Lauf)
    canslim sharadar sync [--tables TICKERS SEP] [--with-sf3] (Sharadar nach data/sharadar/ laden, C12a)
    canslim sharadar check                                    (Stichprobe -> data/runs/sharadar_check.report.md)
    canslim sharadar build-cache                              (data/sharadar -> data/sharadar_cache für source: sharadar, C12b)
    canslim sharadar compare-fundamentals [--start --end --screen-days --symbols --max-symbols --trades]
                                                              (EDGAR vs. SF1 -> data/runs/sharadar_fundcheck.report.md, C15)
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
    hi = sub.add_parser("history", help="Kurshistorie für den Backtest laden (Alpaca, ab --start)")
    hi.add_argument("--start", default="2016-01-01")
    rp = sub.add_parser("report", help="Diagnose eines gespeicherten Backtests (data/runs/<name>.*), ohne neuen Lauf")
    rp.add_argument("name")
    cp = sub.add_parser("compare", help="Gespeicherte Backtests gegen die Messlatte vergleichen, z. B. compare 'v6_*' v4L_lang")
    cp.add_argument("names", nargs="+")
    sh = sub.add_parser("sharadar", help="Sharadar-Daten (Nasdaq Data Link) laden bzw. prüfen – nur data/sharadar/")
    sh_sub = sh.add_subparsers(dest="sharadar_cmd", required=True)
    sh_sync = sh_sub.add_parser("sync", help="Tabellen per Bulk-Export laden (Schlüssel NASDAQ_DATA_LINK_API_KEY)")
    sh_sync.add_argument("--tables", nargs="+", default=None,
                         help="Standard: TICKERS SEP SF1 ACTIONS SFP (SF2 nur hier angeben, sehr groß)")
    sh_sync.add_argument("--with-sf3", action="store_true", help="zusätzlich SF3 (Institutionen, sehr groß)")
    sh_sub.add_parser("check", help="zusammengefasster Bericht nach data/runs/sharadar_check.report.md")
    sh_sub.add_parser("build-cache", help="data/sharadar/ in Backtest-Formate nach data/sharadar_cache/ "
                                          "übersetzen (für implementation.data.source: sharadar)")
    sh_cf = sh_sub.add_parser("compare-fundamentals",
                              help="Fundamentaldaten EDGAR vs. SF1 abgleichen (nur Zusammenfassung) -> "
                                   "data/runs/sharadar_fundcheck.report.md / .summary.json (C15)")
    sh_cf.add_argument("--start", default="2017-03-14")
    sh_cf.add_argument("--end", default="2025-10-31")
    sh_cf.add_argument("--screen-days", default="tue,thu")
    sh_cf.add_argument("--symbols", default=None, help="nur diese Aktien, z. B. AAPL,NVDA")
    sh_cf.add_argument("--max-symbols", type=int, default=None, help="gleichmäßige Stichprobe (Standard: alle)")
    sh_cf.add_argument("--trades", default=None, help="trades.parquet eines Laufs für die Gewinner-Probe")
    sh_cf.add_argument("--no-universe-filter", action="store_true",
                       help="alle Screen-Tage zählen, nicht nur Tage im Universum (Mindestpreis, Volumen)")
    for name in ("screen", "daily", "market", "backtest"):
        p = sub.add_parser(name)
        p.add_argument("--demo", action="store_true", help="synthetische Daten, keine Keys nötig")
        p.add_argument("--date", default=None)
        if name == "screen":
            p.add_argument("--symbols", default=None)
        if name == "backtest":
            p.add_argument("--start", default=None, help="Standard: erster Tag mit 300 Handelstagen Vorlauf")
            p.add_argument("--end", default=None)
            p.add_argument("--screen-days", default=None,
                           help="Wochentage der Screens, z. B. mon,thu (Standard: schedule.full_screen_days)")
            p.add_argument("--name", default=None, help="Dateiname unter data/runs/ (Standard backtest_<start>_<ende>)")
            p.add_argument("--set", action="append", default=[], metavar="PFAD=WERT",
                           help="Parameter nur für diesen Lauf, z. B. implementation.market.ftd_min_gain_pct=1.25")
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

        from canslim.data import store
        from canslim.market.direction import direction_indexes

        saved = {} if args.demo else store.load_market_indexes()   # Börsenvolumen aus dem letzten Screen (M1)
        if saved:
            tl = compute_market_timeline(saved)
        else:
            prov = make_price_provider(args.demo)
            end = _date(args.date) or market_today()
            tl = compute_market_timeline(direction_indexes(
                prov.get_bars(["SPY", "QQQ", "DIA"], end - pd.Timedelta(days=400), end)))
        print(json.dumps(tl.summary(), indent=2, default=str))

    elif args.cmd == "history":
        from canslim.pipeline.runs import load_history

        print(json.dumps(load_history(date.fromisoformat(args.start)), indent=2))

    elif args.cmd == "report":
        from canslim.backtest.diagnose import save_diagnosis

        print(f"Diagnose: {save_diagnosis(args.name)}")

    elif args.cmd == "compare":
        from canslim.backtest.report import compare_runs

        print(compare_runs(args.names))

    elif args.cmd == "sharadar":
        from canslim.data import sharadar

        try:
            if args.sharadar_cmd == "sync":
                for table, info in sharadar.sync(args.tables or sharadar.DEFAULT_TABLES,
                                                 with_sf3=args.with_sf3).items():
                    print(f"{table}: {info['rows']:,} Zeilen (Datenstand {info['snapshot'] or '?'}, "
                          f"{info['seconds']:.0f} s)")
            elif args.sharadar_cmd == "build-cache":
                from canslim.data.sharadar_cache import build_cache

                print(json.dumps(build_cache(), indent=2))
            elif args.sharadar_cmd == "compare-fundamentals":
                from canslim.pipeline import fundcheck

                out = fundcheck.compare_fundamentals(
                    start=args.start, end=args.end, screen_days=args.screen_days,
                    symbols=args.symbols.split(",") if args.symbols else None, max_symbols=args.max_symbols,
                    trades_path=args.trades, universe_filter=not args.no_universe_filter)
                print(f"Bericht: {out}")
            else:
                sharadar.check()
                print("Bericht: data/runs/sharadar_check.report.md")
        except sharadar.SharadarError as e:
            raise SystemExit(f"Sharadar: {e}") from None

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
        from canslim.pipeline.runs import run_backtest_with_report

        out = run_backtest_with_report(args.start, args.end, demo=args.demo, screen_days=args.screen_days,
                                       name=args.name, overrides=args.set)
        print(json.dumps(out["stats"], indent=2, default=float))
        print(f"\nBericht: {out['report']}")
        for f in out["flags"]:
            print(" -", f)

if __name__ == "__main__":
    main()

"""Live-Läufe.

full_screen()  – 2x pro Woche: Kurse holen, Marktzustand, Screening, optional Claude, Ergebnis speichern.
daily_check()  – täglich nach Börsenschluss, ohne Claude: Marktzustand, Breakouts der Watchlist, Exits.
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta

import pandas as pd

from canslim.config import P, data_dir, load_secrets, market_today
from canslim.data import store
from canslim.data.prices import AlpacaPriceProvider, PriceProvider, SyntheticPriceProvider
from canslim.data.sync import sync_bars
from canslim.market.direction import compute_market_timeline, direction_indexes
from canslim.screen.groups import group_table
from canslim.screen.screener import screen_universe
from canslim.screen.technicals import add_indicators, rs_line, rs_ratings
from canslim.screen.universe import universe_filter

log = logging.getLogger(__name__)

BAR_COLUMNS = ["open", "high", "low", "close", "volume", "close_raw", "volume_raw"]   # Backtest: Rest wird nicht geladen
LOOKBACK_DAYS = 600  # genug für 52W-Hoch, 200-Tage-Linie, 65-Wochen-Base


def make_price_provider(demo: bool = False) -> PriceProvider:
    s = load_secrets()
    if demo:
        return SyntheticPriceProvider()
    if not s.has_alpaca:
        # Nie still auf Zufallsdaten ausweichen: sie würden unter echten Symbolen in data/bars landen.
        raise SystemExit("Keine Alpaca-Keys in .env (ALPACA_API_KEY/ALPACA_SECRET_KEY). "
                         "Für Testdaten --demo verwenden.")
    return AlpacaPriceProvider(s.alpaca_key, s.alpaca_secret, paper=s.alpaca_paper)


def make_fundamentals(frozen: bool = False):
    """frozen=True (Backtest): gespeicherte SEC-Dateien gelten unabhängig vom Alter – der Backtest filtert ohnehin
    point-in-time (filed <= Stichtag); nur fehlende Firmen werden geladen. Live: Dateien höchstens 24 h alt."""
    s = load_secrets()
    if not s.sec_user_agent:
        log.warning("Kein SEC_USER_AGENT -> Fundamentaldaten werden übersprungen (C/A = None)")
        return None
    from canslim.data.edgar import EdgarClient
    from canslim.pipeline.fundamentals_source import EdgarFundamentals

    return EdgarFundamentals(EdgarClient(s.sec_user_agent, frozen=frozen))


DEMO_SIC = [("3674", "Semiconductors & Related Devices"), ("7372", "Services-Prepackaged Software"),
            ("2834", "Pharmaceutical Preparations"), ("6022", "State Commercial Banks"),
            ("5961", "Retail-Catalog & Mail-Order Houses")]


def demo_sic_map(symbols: list[str]) -> dict[str, dict]:
    """Feste Branchen für synthetische Symbole, damit Demo-Läufe die Gruppenlogik durchlaufen."""
    return {s: {"sic": DEMO_SIC[i % len(DEMO_SIC)][0], "name": DEMO_SIC[i % len(DEMO_SIC)][1]}
            for i, s in enumerate(sorted(symbols))}


def load_sic_map(symbols: list[str], fundamentals=None, refresh: bool = True) -> dict[str, dict]:
    """SIC-Codes für die Industriegruppen: aus data/sic.json, fehlende bzw. alte Einträge von der SEC
    (eine Anfrage je Firma, ~8/s). Ohne SEC-Zugang nur der gespeicherte Stand.
    refresh=False (Backtest): nur fehlende Firmen laden, gespeicherte Codes nicht erneuern."""
    cached = store.load_sic_map()
    if fundamentals is not None:
        max_age = pd.Timedelta(days=P("implementation", "groups", "sic_refresh_days", default=90))
        today = pd.Timestamp(market_today())
        todo = [s for s in symbols if s not in cached
                or (refresh and today - pd.Timestamp(cached[s].get("fetched", "1970-01-01")) > max_age)]
        if todo:
            log.info("SIC-Codes: %d Firmen von der SEC laden (~%d s)", len(todo), len(todo) * 0.13)
        for i, sym in enumerate(todo, 1):
            cik = fundamentals.cik(sym)
            if cik is None:
                continue
            try:
                sic, name = fundamentals.client.sic(cik)
            except Exception as e:  # noqa: BLE001 – eine Firma darf fehlen, die Gruppe bleibt dann offen
                log.warning("SIC %s: %s", sym, e)
                continue
            cached[sym] = {"sic": sic, "name": name, "fetched": today.date().isoformat()}
            if i % 500 == 0:
                store.save_sic_map(cached)
                log.info("SIC-Codes: %d/%d", i, len(todo))
        if todo:
            store.save_sic_map(cached)
    return {s: cached[s] for s in symbols if s in cached and cached[s].get("sic")}


def _load_prices(provider: PriceProvider, as_of: date, symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    idx = P("implementation", "market", "index_symbols", default=["SPY", "QQQ", "DIA"])
    syms = symbols or provider.list_symbols()
    start = as_of - timedelta(days=LOOKBACK_DAYS * 1.5)
    if isinstance(provider, SyntheticPriceProvider):  # Zufallsdaten nie als echte Kurse ablegen
        return provider.get_bars(sorted(set(syms) | set(idx)), start, as_of)
    return sync_bars(provider, sorted(set(syms) | set(idx)), start, as_of)


def load_history(start: date, end: date | None = None, batch: int = 300) -> dict:
    """Kurshistorie für den Backtest in die lokale Ablage laden (Alpaca, ab `start`; Basic-Plan ab 2016).
    Universum wie beim Screen: aktive US-Aktien mit SEC-Berichten plus die Index-ETFs. Läuft in Paketen,
    damit nie alle Kurse gleichzeitig im Speicher liegen; ein Abbruch kann einfach neu gestartet werden
    (bereits geladene Aktien werden dann nur noch ergänzt)."""
    end = end or market_today()
    provider = make_price_provider(False)
    fundamentals = make_fundamentals()
    syms = provider.list_symbols()
    store.save_exchanges(provider.exchanges())
    if fundamentals is not None:
        syms = [s for s in syms if fundamentals.has_symbol(s)]
    idx = P("implementation", "market", "index_symbols", default=["SPY", "QQQ", "DIA"])
    todo = sorted(set(idx)) + [s for s in syms if s not in idx]
    log.info("Historie ab %s für %d Symbole laden (Pakete à %d)", start, len(todo), batch)
    first: dict[str, str] = {}
    for i in range(0, len(todo), batch):
        part = sync_bars(provider, todo[i:i + batch], start, end)
        first.update({s: b.index[0].date().isoformat() for s, b in part.items() if len(b)})
        log.info("Historie: %d/%d Symbole", min(i + batch, len(todo)), len(todo))
    years = pd.Series([int(v[:4]) for v in first.values()]).value_counts().sort_index()
    return {"symbols": len(first), "first_year_counts": {int(k): int(v) for k, v in years.items()}}


DATA_SOURCES = ("alpaca", "sharadar")


def data_source() -> str:
    """Backtest-Datenquelle (implementation.data.source, C12b): alpaca = data/bars + SEC EDGAR (bisher),
    sharadar = data/sharadar_cache (survivorship-frei, aus `canslim sharadar build-cache`)."""
    src = str(P("implementation", "data", "source", default="alpaca") or "alpaca").lower()
    if src not in DATA_SOURCES:
        raise SystemExit(f"Unbekannte implementation.data.source: {src} (erlaubt: {', '.join(DATA_SOURCES)})")
    return src


DATA_DIAG_DEFAULTS = {"sharadar_universe": "all", "sharadar_fundamentals": "sf1", "market_source": "universe"}
DATA_DIAG_CHOICES = {"sharadar_universe": ("all", "survivors", "alpaca"), "sharadar_fundamentals": ("sf1", "edgar"),
                     "market_source": ("universe", "alpaca")}


def data_diag() -> dict:
    """Diagnose-Schalter für Sharadar-Läufe (C14, implementation.data; nur mit source: sharadar wirksam):
    sharadar_universe     – all (ganzer Cache inkl. delisteter) | survivors (nur heute gelistete, TICKERS
                            isdelisted != "Y") | alpaca (nur Symbole, die auch in data/bars liegen, Kurse ab dem
                            ersten Alpaca-SPY-Tag – Universum wie im Alpaca-Lauf);
    sharadar_fundamentals – sf1 (Cache) | edgar (SEC EDGAR point-in-time + SEC-SIC aus data/sic.json, wie Alpaca;
                            EDGAR ordnet Ticker -> CIK über die heutige SEC-Liste zu: delistete Ticker bleiben
                            meist ohne Fundamentaldaten und ohne SIC);
    market_source         – universe (Kurse des Laufs) | alpaca (Marktrichtung aus der Alpaca-Ablage data/bars)."""
    out = {}
    for k, default in DATA_DIAG_DEFAULTS.items():
        v = str(P("implementation", "data", k, default=default) or default).lower()
        if v not in DATA_DIAG_CHOICES[k]:
            raise SystemExit(f"Unbekannte implementation.data.{k}: {v} (erlaubt: {', '.join(DATA_DIAG_CHOICES[k])})")
        out[k] = v
    return out


def same_symbol_key(sym: str) -> str:
    """Vergleichsschlüssel für Ticker aus verschiedenen Quellen (BRK.B / BRK-B / BRK/B)."""
    return str(sym).upper().replace("-", ".").replace("/", ".")


def match_store_symbols(cache_syms, store_syms, index_symbols=()) -> tuple[set[str], list[str]]:
    """Schnittmenge Cache ∩ Alpaca-Ablage über Dateinamen (C14 sharadar_universe: alpaca).
    Gibt (Cache-Symbole, die geladen werden – inkl. Index-ETFs –, Alpaca-Symbole ohne Gegenstück im Cache)."""
    idx = set(index_symbols)
    by_key = {same_symbol_key(s): s for s in cache_syms}
    keep = {s for s in cache_syms if s in idx}
    missing = []
    for s in sorted(store_syms):
        if s in idx:
            continue
        hit = by_key.get(same_symbol_key(s))
        if hit is None:
            missing.append(s)
        else:
            keep.add(hit)
    return keep, missing


def alpaca_spy_range() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Erster und letzter SPY-Tag der Alpaca-Ablage data/bars (nur eine Spalte gelesen)."""
    f = data_dir() / "bars" / "SPY.parquet"
    if not f.exists():
        raise SystemExit("Diagnose-Schalter mit alpaca brauchen die Alpaca-Ablage data/bars mit SPY "
                         "('canslim history --start 2016-01-01').")
    idx = pd.read_parquet(f, columns=["close"]).index
    return pd.Timestamp(idx[0]), pd.Timestamp(idx[-1])


def alpaca_direction_bars() -> dict[str, pd.DataFrame]:
    """Marktindizes wie in einem Alpaca-Lauf (direction_indexes über data/bars mit store.load_exchanges()), aber
    ohne alle Alpaca-Kurse gleichzeitig zu laden: Index-ETFs ganz, von den Aktien nur das Volumen, einzeln (C14)."""
    from canslim.market.direction import exchange_volume_from_store

    mk = P("implementation", "market", default={}) or {}
    idx_syms = sorted(set(mk.get("index_symbols", [])) | set(mk.get("direction_indexes", ["SPY", "QQQ"])))
    idx = store.load_all_bars(symbols=idx_syms, columns=BAR_COLUMNS, dtype="float32")
    if "SPY" not in idx:
        raise SystemExit("market_source: alpaca braucht die Alpaca-Ablage data/bars mit SPY "
                         "('canslim history --start 2016-01-01').")
    exchanges = store.load_exchanges()
    vols = None
    if exchanges and mk.get("volume_source", "exchange") == "exchange":
        exclude = set(mk.get("index_symbols", [])) | {s for s in mk.get("direction_indexes", ["SPY", "QQQ"]) if s in idx}
        vols = exchange_volume_from_store(exchanges, exclude=exclude)
    return direction_indexes(idx, exchanges, volumes=vols)


def run_backtest_with_report(start: str | None = None, end: str | None = None, demo: bool = False,
                             screen_days: str | None = None, name: str | None = None,
                             overrides: list[str] | None = None) -> dict:
    """Backtest über die lokale Kursablage (für lange Zeiträume vorher `canslim history`), danach Diagnose-Bericht.
    Ohne Claude (Lookahead-Bias), Fundamentaldaten point-in-time aus EDGAR. Start ohne Angabe: der erste Tag mit
    300 Handelstagen Vorlauf (RS über 12 Monate, 200-Tage-Linie, Bases)."""
    import time

    from canslim.backtest.engine import BacktestConfig, run_backtest
    from canslim.backtest.report import build_report, save_backtest

    from canslim.config import set_override

    t0 = time.time()
    for o in overrides or []:                     # Varianten ohne params.yaml zu ändern (z. B. FTD-Schwelle)
        log.info("Parameter für diesen Lauf: %s", o)
        set_override(o)
    screen_days = screen_days or ",".join(P("implementation", "schedule", "full_screen_days", default=["MON", "THU"]))
    days = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4}
    weekdays = tuple(days[d.strip().lower()[:3]] for d in screen_days.split(","))
    source = "demo" if demo else data_source()
    diag = data_diag() if source == "sharadar" else None
    keep: set[str] | None = None                   # C14 sharadar_universe: nur diese Cache-Symbole (None = alle)
    if demo:
        bars = SyntheticPriceProvider(n_symbols=60, days=900).get_bars()
    elif source == "sharadar":
        from canslim.data import sharadar_cache

        # survivorship-frei aus data/sharadar_cache (C12b), ohne SEC-/Alpaca-Zugriff; bei spätem Start nur die
        # Kurse ab Start − Vorlauf laden (wie der Live-Screen: LOOKBACK_DAYS × 1,5 Kalendertage)
        since = pd.Timestamp(start) - pd.Timedelta(days=LOOKBACK_DAYS * 1.5) if start else None
        if diag["sharadar_universe"] == "survivors":
            dead = sharadar_cache.load_delisted()
            keep = {s for s in sharadar_cache.cache_symbols() if s not in dead}
        elif diag["sharadar_universe"] == "alpaca":
            # Universum wie im Alpaca-Lauf: Schnittmenge über Dateinamen (Alpaca-Kurse werden nicht geladen),
            # Kurse erst ab dem ersten Alpaca-SPY-Tag (wie die Alpaca-Historie ab 2016)
            idx_syms = P("implementation", "market", "index_symbols", default=["SPY", "QQQ", "DIA"]) or []
            keep, missing = match_store_symbols(sharadar_cache.cache_symbols(),
                                                [f.stem for f in (data_dir() / "bars").glob("*.parquet")],
                                                index_symbols=idx_syms)
            diag["alpaca_missing_in_cache"] = {"count": len(missing), "examples": missing[:20]}
            if missing:
                log.warning("sharadar_universe alpaca: %d Symbole aus data/bars fehlen im Sharadar-Cache "
                            "(z. B. %s) – nicht nachgeladen", len(missing), ", ".join(missing[:20]))
            first, _ = alpaca_spy_range()
            since = max(since, first) if since is not None else first
        bars = sharadar_cache.load_cache_bars(since=since, columns=BAR_COLUMNS, dtype="float32", symbols=keep)
    else:
        # float32: halber Speicher bei ~10 Jahren × einigen tausend Aktien (Kurse brauchen keine 15 Stellen);
        # nur die Spalten, die Indikatoren, Screen und Bericht brauchen (ohne trade_count, vwap)
        bars = store.load_all_bars(columns=BAR_COLUMNS, dtype="float32")
        if not bars or "SPY" not in bars:
            raise SystemExit("Keine lokalen Kursdaten (mit SPY). Erst 'canslim history --start 2016-01-01' laufen lassen.")
    spy = bars["SPY"].index
    start_ts = pd.Timestamp(start) if start else spy[min(300, len(spy) - 1)]
    end_ts = pd.Timestamp(end) if end else spy[-1]
    exchanges = None
    if source == "sharadar":
        from canslim.data import sharadar_cache
        from canslim.pipeline.fundamentals_source import SharadarFundamentals

        if diag["sharadar_fundamentals"] == "edgar":
            # C14: wie ein Alpaca-Lauf (SEC EDGAR point-in-time, SIC aus data/sic.json, fehlende von der SEC)
            fund = make_fundamentals(frozen=True)
            if fund is None:
                raise SystemExit("sharadar_fundamentals: edgar braucht SEC_USER_AGENT in .env "
                                 "(sonst liefen alle C/A-Prüfungen ohne Daten).")
            sic_map = load_sic_map(sorted(bars), fund, refresh=False)
        else:
            fpath = sharadar_cache.fundamentals_path()
            if not fpath.exists():
                raise SystemExit(sharadar_cache.missing_cache_message())
            fund = SharadarFundamentals(fpath)
            cached = sharadar_cache.load_sic_map()
            sic_map = {s: cached[s] for s in sorted(bars) if s in cached and cached[s].get("sic")}
        exchanges = sharadar_cache.load_exchanges()
        if keep is not None:
            exchanges = {s: e for s, e in exchanges.items() if s in keep}
    else:
        fund = None if demo else make_fundamentals(frozen=True)   # SEC-Stand einfrieren: kein Neuladen je Lauf
    if demo:
        sic_map = demo_sic_map(list(bars))
    elif source == "sharadar":
        if not sic_map:
            log.warning("Keine SIC-Codes – ohne Gruppen fehlt G-05 (MUST): höchstens Tier C, also keine Käufe.")
    else:
        # alle Symbole der Kursablage: auch Aktien, die nur früher im Universum waren, brauchen ihre Gruppe
        sic_map = load_sic_map(sorted(bars), fund, refresh=False)
        if not sic_map:
            log.warning("Keine SIC-Codes – ohne Gruppen fehlt G-05 (MUST): höchstens Tier C, also keine Käufe.")
    if source == "sharadar":
        delisted = sharadar_cache.load_delisted()
        if keep is not None:                       # C14: Delisting-Liste auf das gewählte Universum beschränken
            delisted &= keep
    cfg = BacktestConfig(start=start_ts, end=end_ts, allow_missing_must=demo, screen_weekdays=weekdays,
                         close_delisted=source == "sharadar",
                         delisted_symbols=frozenset(delisted) if source == "sharadar" else None)
    if source == "alpaca":
        exchanges = store.load_exchanges()
    kw = {}
    if source == "sharadar" and diag["market_source"] == "alpaca":
        kw["direction_bars"] = alpaca_direction_bars()          # C14: Marktrichtung wie im Alpaca-Lauf
        _, last = alpaca_spy_range()
        if last < end_ts:
            msg = (f"market_source alpaca: data/bars endet am {last.date()}, vor dem Ende {end_ts.date()} – "
                   "danach gilt der letzte Marktzustand weiter")
            log.warning(msg)
            diag.setdefault("warnings", []).append(msg)
    res = run_backtest(bars, cfg, fund, exchanges=exchanges, sic_map=sic_map, **kw)
    meta = {"runtime_min": round((time.time() - t0) / 60, 1), "demo": demo, "overrides": overrides or [],
            "screen_days": screen_days,
            "fundamentals": "SEC EDGAR (point-in-time)" if fund is not None else "keine (Demo bzw. SEC_USER_AGENT fehlt)",
            "groups": f"SIC-Codes für {len(sic_map)} Aktien" if sic_map else "keine",
            "first_bar": str(spy[0].date()), "start": str(start_ts.date()), "end": str(end_ts.date())}
    if source == "sharadar":                     # Alpaca-Läufe: Metadaten unverändert
        meta["fundamentals"] = ("SEC EDGAR (point-in-time; delistete Ticker meist ohne Daten)"
                                if diag["sharadar_fundamentals"] == "edgar"
                                else "Sharadar SF1 ARQ/ARY (point-in-time, datekey)")
        meta["data_source"] = "sharadar"
        meta["data_diag"] = diag                 # C14: Diagnose-Schalter dieses Laufs
    md, summary = build_report(res, bars, cfg, meta)
    stem = store.runs_dir() / (name or f"backtest_{start_ts.date()}_{end_ts.date()}")
    save_backtest(stem, res, md, summary, meta)
    log.info("Bericht: %s.report.md", stem)
    return {"stats": res.stats(), "report": f"{stem}.report.md", "flags": summary.get("flags", [])}


def full_screen(as_of: date | None = None, demo: bool = False, symbols: list[str] | None = None) -> pd.DataFrame:
    as_of = as_of or market_today()
    provider = make_price_provider(demo)
    fundamentals = None if demo else make_fundamentals()
    if symbols is None and fundamentals is not None:
        # Universum = Aktien mit SEC-Berichten: filtert übrig gebliebene ETFs/Fonds heraus
        all_syms = provider.list_symbols()
        symbols = [s for s in all_syms if fundamentals.has_symbol(s)]
        log.info("Universum: %d Symbole, davon %d mit SEC-Berichten", len(all_syms), len(symbols))
    bars = _load_prices(provider, as_of, symbols)
    idx_syms = [s for s in P("implementation", "market", "index_symbols", default=["SPY"]) if s in bars]
    exchanges = provider.exchanges() if hasattr(provider, "exchanges") else {}
    store.save_exchanges(exchanges)
    # M1/M2: S&P 500 und Nasdaq mit dem Gesamtvolumen von NYSE bzw. Nasdaq (aus allen geladenen Aktien)
    dir_idx = direction_indexes(bars, exchanges or (None if demo else store.load_exchanges()))
    market = compute_market_timeline(dir_idx)
    if not demo:
        store.save_market_indexes(dir_idx)
    stocks = {s: b for s, b in bars.items() if s not in idx_syms}
    ind = {s: add_indicators(b) for s, b in stocks.items()}
    rs = rs_ratings(pd.DataFrame({s: b["close"] for s, b in stocks.items()}))
    rsl = {s: rs_line(b["close"], bars[idx_syms[0]]["close"]) for s, b in stocks.items()}
    last_day = max(b.index[-1] for b in bars.values())
    state = market.state_on(last_day).value

    exchanges = exchanges or store.load_exchanges()
    # Industriegruppen: SIC-Codes nur für Aktien, die den Universumsfilter bestehen (nur sie zählen als Mitglieder)
    in_universe = [s for s, i in ind.items() if len(i) and universe_filter(i, exchanges.get(s))["pass"]]
    sic_map = demo_sic_map(list(ind)) if demo else load_sic_map(in_universe, fundamentals)
    groups = group_table(last_day, ind, sic_map, exchanges)
    log.info("Industriegruppen: %d Gruppen, %d Aktien zugeordnet", len(groups.table), len(groups.members))
    # Demo: keine Fundamentaldaten -> fehlende C/A-Werte dürfen das Tier nicht deckeln
    res = screen_universe(last_day, ind, rs, state, fundamentals, rsl,
                          exchanges, allow_missing_must=True if demo else None, groups=groups)

    store.save_run(last_day.date(), res, market.summary(last_day), groups.table, groups.members)
    if not rs.loc[:last_day].empty:
        store.save_rs(last_day.date(), rs.loc[:last_day].iloc[-1])

    # Stufe 6 – Claude nur für Endkandidaten (optional). Der Lauf ist schon gespeichert: ein Batch kann
    # dauern, der tägliche Check soll nicht darauf warten.
    if not demo and P("implementation", "llm", "enabled", default=False) and not res.empty:
        reviews = review_final_candidates(res, fundamentals, last_day.date())
        if reviews:
            res["llm_review"] = res["symbol"].map(lambda s: reviews.get(s, {}))
            store.save_run(last_day.date(), res, market.summary(last_day), groups.table)
    return res


def review_final_candidates(res: pd.DataFrame, fundamentals, as_of: date) -> dict[str, dict]:
    """Claude-Review (N-Faktor, Einmaleffekte, Wettbewerber) für die Watchlist: Tier A/B, Near Pivot/Building.
    Dokumente = Auszüge aus dem letzten 10-Q/10-K (filingDate <= as_of). Tokens/Kosten -> data/llm_usage.jsonl."""
    from canslim.llm.claude_review import Candidate, review_candidates
    from canslim.llm.documents import report_excerpt

    if fundamentals is None:
        log.warning("Claude-Review übersprungen: ohne SEC_USER_AGENT keine Dokumente")
        return {}
    cfg = P("implementation", "llm", default={})
    final = res[res["tier"].isin(["A", "B"]) & res["timing"].isin(["near_pivot", "building"])]
    final = final.head(cfg.get("max_candidates_per_run", 25))
    cands, meta = [], {}
    for row in final.itertuples():
        cik = fundamentals.cik(row.symbol)
        try:
            ex = None if cik is None else report_excerpt(fundamentals.client, cik, as_of.isoformat(),
                                                         cfg.get("max_document_chars", 60_000))
        except Exception as e:  # noqa: BLE001 – ein fehlendes Dokument darf den Lauf nicht stoppen
            log.warning("Claude-Review %s: Dokument nicht geladen (%s)", row.symbol, e)
            ex = None
        if ex is None:
            continue
        text, rep = ex
        meta[row.symbol] = {"report": f"{rep['form']} {rep.get('period') or ''}".strip(), "filed": rep["filed"],
                            "url": rep["url"]}
        metrics = {**(row.fund_metrics or {}), "tier": row.tier, "rs_rating": row.rs_rating,
                   "group": getattr(row, "group_name", None), "report": meta[row.symbol]["report"]}
        cands.append(Candidate(row.symbol, rep.get("company") or row.symbol, text, metrics))
    if not cands:
        return {}
    log.info("Claude-Review: %d Kandidaten", len(cands))
    results, usage = review_candidates(cands)
    if usage.get("requests"):
        store.append_llm_usage(as_of, usage)
        log.info("Claude-Review: %d Anfragen, %s Input-/%s Output-Tokens, ~$%s", usage["requests"],
                 usage["input_tokens"], usage["output_tokens"], usage["cost_usd"])
    return {s: {**r, **meta.get(s, {})} for s, r in results.items()}


def make_broker():
    """Broker nach implementation.trading.mode; prüft, dass Modus und ALPACA_PAPER zusammenpassen."""
    from canslim.trading.broker import AlpacaBroker, SignalsOnlyBroker

    s = load_secrets()  # lädt auch .env
    # .env (CANSLIM_TRADING_MODE) vor params.yaml: so bleibt die Server-Einstellung bei git pull erhalten
    mode = os.getenv("CANSLIM_TRADING_MODE") or P("implementation", "trading", "mode", default="signals_only")
    if mode == "signals_only":
        return SignalsOnlyBroker(), mode
    if not s.has_alpaca:
        raise SystemExit(f"trading.mode={mode}, aber keine Alpaca-Keys in .env")
    if mode == "paper" and not s.alpaca_paper:
        raise SystemExit("trading.mode=paper, aber ALPACA_PAPER=false – Abbruch, um kein echtes Geld zu bewegen")
    if mode == "live" and s.alpaca_paper:
        raise SystemExit("trading.mode=live verlangt ALPACA_PAPER=false")
    if mode not in ("paper", "live"):
        raise SystemExit(f"Unbekannter trading.mode: {mode}")
    return AlpacaBroker(s.alpaca_key, s.alpaca_secret, paper=s.alpaca_paper), mode


def daily_check(as_of: date | None = None, demo: bool = False) -> dict:
    """Täglich nach Börsenschluss, ohne Claude: Marktzustand, Positionen verwalten (Exits, Stops,
    Nachkäufe) und Breakouts der Watchlist kaufen (trading.manager.manage_day)."""
    from canslim.trading.broker import SignalsOnlyBroker
    from canslim.trading.manager import Portfolio, bear_signal_on, index_brake_on, manage_day
    from canslim.trading.etf import etf_cfg, is_etf, manage_day_etf, watch_timings

    as_of = as_of or market_today()
    latest = store.latest_run()
    watch = None if latest is None else latest[0]
    pf = Portfolio() if demo else store.load_portfolio()
    broker, mode = (SignalsOnlyBroker(), "demo") if demo else make_broker()
    provider = make_price_provider(demo)

    held = broker.positions()
    # auch ausgestiegene Aktien (Rückkauf E2) und vorgemerkte Tausch-Käufe (E1) brauchen Kurse
    syms = set(pf.positions) | set(held) | set(pf.pending_buys) | set(pf.exits) | set(pf.swap_buys)
    if watch is not None and not watch.empty:
        syms |= set(watch[watch["tier"].isin(["A", "B"]) & watch["timing"].isin(watch_timings())]["symbol"])
    bars = _load_prices(provider, as_of, sorted(syms) or ["SPY"])
    idx_syms = [s for s in P("implementation", "market", "index_symbols", default=["SPY"]) if s in bars]
    last_day = bars[idx_syms[0]].index[-1]
    # Marktrichtung mit Börsenvolumen (M1): vom heutigen Screen gespeichert; fehlt der heutige Tag (Screen
    # ausgefallen), mit ETF-Volumen rechnen und das im Journal vermerken.
    saved = {} if demo else store.load_market_indexes()
    fallback = not saved or any(df.index[-1] < last_day for df in saved.values())
    market = compute_market_timeline(direction_indexes(bars) if fallback else saved)
    summary = market.summary(last_day)
    out = {"market": summary, "mode": mode, "events": []}
    if fallback and not demo:
        out["events"].append({"type": "market_volume_fallback", "symbol": "-",
                              "note": "kein Screen von heute: Marktrichtung mit ETF-Volumen statt Börsenvolumen"})
    if last_day.date() != as_of:
        # Feiertag/Wochenende: keine Orders, sonst würden Aktionen vom letzten Handelstag wiederholt
        out["note"] = f"kein Handelstag (letzte Kurse vom {last_day.date()})"
        return out

    ind = {s: add_indicators(b) for s, b in bars.items() if s not in idx_syms}
    # RS braucht den Querschnitt aller Aktien -> Wert aus dem letzten Screen (Mo/Do), höchstens eine Woche alt
    rs_last = None if demo else store.load_latest_rs(as_of)
    rs_today = rs_last[1] if rs_last and (as_of - rs_last[0]).days <= 7 else None
    groups = {} if demo else store.load_latest_group_members(as_of)
    brake = bool(index_brake_on(bars[idx_syms[0]]["close"].astype("float64")).iloc[-1])   # V12
    bear = bool(bear_signal_on(bars[idx_syms[0]]["close"].astype("float64")).iloc[-1])    # C6
    if is_etf():                                  # Strategie Mini-ETF (§12.2): Rebalancing am festen Wochentag
        rebalance = last_day.weekday() == int(etf_cfg().get("rebalance_weekday", 0))
        out["events"] += manage_day_etf(pf, broker, ind, watch, last_day, bars[idx_syms[0]]["close"], groups,
                                        rebalance=rebalance, index_brake=brake)
    else:
        out["events"] += manage_day(pf, broker, summary["state"], ind, watch, last_day, rs_today, groups,
                                    index_brake=brake, bear_signal=bear)
    out["positions"] = {s: {"shares": p.shares, "entry": round(p.entry_price, 2), "stop": round(p.stop or 0, 2),
                            "since": p.entry_date.date().isoformat()} for s, p in pf.positions.items()}
    out["pending_buys"] = pf.pending_buys
    out["pending_sells"] = pf.pending_sells
    out["halted"] = pf.halted
    if not demo:
        store.save_portfolio(pf)
        store.append_journal(last_day.date(), summary, out["events"])
    return out

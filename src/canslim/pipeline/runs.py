"""Live-Läufe.

full_screen()  – 2x pro Woche: Kurse holen, Marktzustand, Screening, optional Claude, Ergebnis speichern.
daily_check()  – täglich nach Börsenschluss, ohne Claude: Marktzustand, Breakouts der Watchlist, Exits.
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta

import pandas as pd

from canslim.config import P, load_secrets, market_today
from canslim.data import store
from canslim.data.prices import AlpacaPriceProvider, PriceProvider, SyntheticPriceProvider
from canslim.data.sync import sync_bars
from canslim.market.direction import compute_market_timeline
from canslim.screen.screener import screen_universe
from canslim.screen.technicals import add_indicators, rs_line, rs_ratings

log = logging.getLogger(__name__)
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


def make_fundamentals():
    s = load_secrets()
    if not s.sec_user_agent:
        log.warning("Kein SEC_USER_AGENT -> Fundamentaldaten werden übersprungen (C/A = None)")
        return None
    from canslim.data.edgar import EdgarClient
    from canslim.pipeline.fundamentals_source import EdgarFundamentals

    return EdgarFundamentals(EdgarClient(s.sec_user_agent))


def _load_prices(provider: PriceProvider, as_of: date, symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    idx = P("implementation", "market", "index_symbols", default=["SPY", "QQQ", "DIA"])
    syms = symbols or provider.list_symbols()
    start = as_of - timedelta(days=LOOKBACK_DAYS * 1.5)
    if isinstance(provider, SyntheticPriceProvider):  # Zufallsdaten nie als echte Kurse ablegen
        return provider.get_bars(sorted(set(syms) | set(idx)), start, as_of)
    return sync_bars(provider, sorted(set(syms) | set(idx)), start, as_of)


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
    market = compute_market_timeline({s: bars[s] for s in idx_syms})
    stocks = {s: b for s, b in bars.items() if s not in idx_syms}
    exchanges = provider.exchanges() if hasattr(provider, "exchanges") else {}
    store.save_exchanges(exchanges)
    ind = {s: add_indicators(b) for s, b in stocks.items()}
    rs = rs_ratings(pd.DataFrame({s: b["close"] for s, b in stocks.items()}))
    rsl = {s: rs_line(b["close"], bars[idx_syms[0]]["close"]) for s, b in stocks.items()}
    last_day = max(b.index[-1] for b in bars.values())
    state = market.state_on(last_day).value

    exchanges = exchanges or store.load_exchanges()
    # Demo: keine Fundamentaldaten -> fehlende C/A-Werte dürfen das Tier nicht deckeln
    res = screen_universe(last_day, ind, rs, state, fundamentals, rsl,
                          exchanges, allow_missing_must=True if demo else None)

    # Stufe 6 – Claude nur für Endkandidaten (optional)
    if P("implementation", "llm", "enabled", default=False) and not res.empty:
        log.info("Claude-Review: TODO – Dokumente (10-Q-Auszüge) für Top-Kandidaten laden und review_candidates() aufrufen")

    store.save_run(last_day.date(), res, market.summary(last_day))
    return res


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
    from canslim.trading.manager import Portfolio, manage_day

    as_of = as_of or market_today()
    latest = store.latest_run()
    watch = None if latest is None else latest[0]
    pf = Portfolio() if demo else store.load_portfolio()
    broker, mode = (SignalsOnlyBroker(), "demo") if demo else make_broker()
    provider = make_price_provider(demo)

    held = broker.positions()
    syms = set(pf.positions) | set(held) | set(pf.pending_buys)
    if watch is not None and not watch.empty:
        syms |= set(watch.query("tier in ['A','B'] and timing in ['near_pivot','building']")["symbol"])
    bars = _load_prices(provider, as_of, sorted(syms) or ["SPY"])
    idx_syms = [s for s in P("implementation", "market", "index_symbols", default=["SPY"]) if s in bars]
    market = compute_market_timeline({s: bars[s] for s in idx_syms})
    last_day = bars[idx_syms[0]].index[-1]
    summary = market.summary(last_day)
    out = {"market": summary, "mode": mode, "events": []}
    if last_day.date() != as_of:
        # Feiertag/Wochenende: keine Orders, sonst würden Aktionen vom letzten Handelstag wiederholt
        out["note"] = f"kein Handelstag (letzte Kurse vom {last_day.date()})"
        return out

    ind = {s: add_indicators(b) for s, b in bars.items() if s not in idx_syms}
    out["events"] = manage_day(pf, broker, summary["state"], ind, watch, last_day)
    out["positions"] = {s: {"shares": p.shares, "entry": round(p.entry_price, 2), "stop": round(p.stop or 0, 2),
                            "since": p.entry_date.date().isoformat()} for s, p in pf.positions.items()}
    out["pending_buys"] = pf.pending_buys
    if not demo:
        store.save_portfolio(pf)
        store.append_journal(last_day.date(), summary, out["events"])
    return out

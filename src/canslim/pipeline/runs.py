"""Live-Läufe.

full_screen()  – 2x pro Woche: Kurse holen, Marktzustand, Screening, optional Claude, Ergebnis speichern.
daily_check()  – täglich nach Börsenschluss, ohne Claude: Marktzustand, Breakouts der Watchlist, Exits.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

from canslim.config import P, load_secrets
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
    as_of = as_of or date.today()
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


def daily_check(as_of: date | None = None, demo: bool = False) -> dict:
    """Leichter Lauf: Marktzustand + Breakouts auf der letzten Watchlist. Kein Claude."""
    as_of = as_of or date.today()
    latest = store.latest_run()
    provider = make_price_provider(demo)
    watch = [] if latest is None else latest[0].query("tier in ['A','B'] and timing in ['near_pivot','building']")["symbol"].tolist()
    bars = _load_prices(provider, as_of, watch or ["SPY"])
    idx_syms = [s for s in P("implementation", "market", "index_symbols", default=["SPY"]) if s in bars]
    market = compute_market_timeline({s: bars[s] for s in idx_syms})
    last_day = max(b.index[-1] for b in bars.values())
    out = {"market": market.summary(last_day), "breakouts": []}
    if latest is not None and market.state_on(last_day).value == "confirmed_uptrend":  # BUY-01
        from canslim.screen.bases import breakout_today

        piv = latest[0].set_index("symbol")["pivot"].to_dict()
        for s in watch:
            if s in bars:
                ind = add_indicators(bars[s])
                if breakout_today(ind.iloc[-1], piv.get(s)):
                    out["breakouts"].append({"symbol": s, "pivot": piv.get(s), "close": float(ind["close"].iloc[-1])})
    # TODO: offene Positionen vom Broker holen und evaluate_exit() anwenden, Stops nachziehen
    return out

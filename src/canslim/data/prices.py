"""Kursdaten-Provider.

- AlpacaPriceProvider: echte Daten (braucht ALPACA_API_KEY/SECRET, Paket `alpaca-py`).
- LocalPriceProvider: liest die lokal gespeicherten Parquet-Dateien.
- SyntheticPriceProvider: Zufallsdaten für Tests und die Demo (keine Keys nötig).

Hinweis Alpaca Basic-Plan (Stand 10/2026): historische Daten ab 2016, die letzten 15 Minuten
sind gesperrt. Für Läufe nach Börsenschluss irrelevant. Ob die Tagesbalken konsolidiertes
Volumen (SIP) liefern, beim ersten echten Lauf prüfen (feed="sip").
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Protocol

import numpy as np
import pandas as pd

from canslim.data import BAR_COLUMNS, RAW_COLUMNS


# Namensmuster von ETFs, ETNs, gehebelten Produkten und Fonds. Sie würden das RS-Ranking verzerren
# (RS vergleicht Aktien mit Aktien). "Trust" fehlt bewusst (REITs, Banken), ebenso "Ultra" allein.
FUND_NAME_PATTERN = re.compile(
    r"\b(ETF|ETN|ETP|Fund|iShares|SPDR|ProShares|Direxion|WisdomTree|GraniteShares|Leveraged|Inverse|"
    r"UltraPro|UltraShort|[1-3]X|-[1-3]X)\b", re.IGNORECASE)


def looks_like_fund(name: str | None) -> bool:
    return bool(name and FUND_NAME_PATTERN.search(name))


def filter_assets(assets: list[dict]) -> dict[str, str]:
    """Alpaca-Assets (Rohdaten) -> {Symbol: Börse}.

    ARCA, BATS u. a. fehlen bewusst: dort sind fast nur ETFs gelistet. ETFs an NYSE/NASDAQ werden
    über den Namen erkannt; full_screen gleicht zusätzlich mit der SEC-Tickerliste ab."""
    ok_exchanges = {"NYSE", "NASDAQ", "AMEX"}
    return {
        a["symbol"]: a["exchange"]
        for a in assets
        if a.get("tradable") and a.get("exchange") in ok_exchanges
        and "." not in a["symbol"] and not looks_like_fund(a.get("name"))
    }


_RAW_BAR_KEYS = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}


def bars_from_raw(raw: dict[str, list[dict]]) -> dict[str, pd.DataFrame]:
    """Alpaca-Rohantwort {Symbol: [{t, o, h, l, c, v, ...}, ...]} -> {Symbol: DataFrame (BAR_COLUMNS)}."""
    out = {}
    for sym, bars in raw.items():
        if not bars:
            continue
        df = pd.DataFrame(bars)
        df.index = pd.to_datetime(df["t"], utc=True).dt.tz_localize(None).dt.normalize().rename("timestamp")
        out[str(sym)] = df.rename(columns=_RAW_BAR_KEYS)[BAR_COLUMNS].astype(float)
    return out


class PriceProvider(Protocol):
    def get_bars(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]: ...

    def list_symbols(self) -> list[str]: ...


def _bars_end(end: date, now: datetime | None = None) -> datetime:
    """Ende des Abfragefensters (UTC, naiv): inklusive des ganzen Tages `end`, damit der Schlusskurs
    des Stichtags dabei ist – aber nie jünger als 16 Minuten (Alpaca Basic sperrt die letzten 15)."""
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    return min(datetime.combine(end + timedelta(days=1), datetime.min.time()), now - timedelta(minutes=16))


# --------------------------------------------------------------------------- Alpaca
class AlpacaPriceProvider:
    """Wrapper um alpaca-py. Ungetestet, solange keine Keys gesetzt sind."""

    def __init__(self, api_key: str, secret_key: str, paper: bool = True, feed: str = "sip"):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        # raw_data: alpaca-py würde sonst jeden Balken als pydantic-Objekt bauen (~5x langsamer)
        self._data = StockHistoricalDataClient(api_key, secret_key, raw_data=True)
        self._trading = TradingClient(api_key, secret_key, paper=paper)
        self._feed = feed
        self._keys = (api_key, secret_key, paper)
        self._exchanges: dict[str, str] = {}

    def exchanges(self) -> dict[str, str]:
        """Symbol -> Börse (NYSE, NASDAQ, ...), gefüllt durch list_symbols()."""
        return dict(self._exchanges)

    def list_symbols(self) -> list[str]:
        """Aktive, handelbare US-Aktien an NYSE, NASDAQ, AMEX – ohne ETFs/ETNs/Fonds (filter_assets).

        Rohdaten statt alpaca-py-Modelle: Die Bibliothek bricht bei unbekannten Börsen-Codes ab
        (z. B. TXSE, Texas Stock Exchange, ab 2026), obwohl wir diese Titel ohnehin nicht brauchen."""
        from alpaca.trading.client import TradingClient
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest

        raw_client = TradingClient(self._keys[0], self._keys[1], paper=self._keys[2], raw_data=True)
        assets = raw_client.get_all_assets(
            GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
        )
        self._exchanges = filter_assets(assets)
        return sorted(self._exchanges)

    def get_bars(self, symbols: list[str], start: date, end: date, chunk: int = 200) -> dict[str, pd.DataFrame]:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        def fetch(syms: list[str], adjustment) -> dict[str, pd.DataFrame]:
            req = StockBarsRequest(
                symbol_or_symbols=syms,
                timeframe=TimeFrame.Day,
                start=datetime.combine(start, datetime.min.time()),
                end=_bars_end(end),
                adjustment=adjustment,
                feed=DataFeed.SIP if self._feed == "sip" else DataFeed.IEX,
            )
            return bars_from_raw(self._data.get_stock_bars(req))

        out: dict[str, pd.DataFrame] = {}
        for i in range(0, len(symbols), chunk):
            syms = symbols[i : i + chunk]
            adj, raw = fetch(syms, Adjustment.ALL), fetch(syms, Adjustment.RAW)
            for sym, g in adj.items():
                if sym in raw:
                    r = raw[sym][["close", "volume"]].set_axis(RAW_COLUMNS, axis=1)
                    g = g.join(r)
                out[sym] = g
        return out

    def trading_days(self, start: date, end: date) -> list[date]:
        from alpaca.trading.requests import GetCalendarRequest

        cal = self._trading.get_calendar(GetCalendarRequest(start=start, end=end))
        return [c.date for c in cal]


# --------------------------------------------------------------------------- Lokal
class LocalPriceProvider:
    def __init__(self) -> None:
        from canslim.data import store

        self._store = store

    def list_symbols(self) -> list[str]:
        return sorted(self._store.load_all_bars().keys())

    def get_bars(self, symbols: list[str], start: date, end: date) -> dict[str, pd.DataFrame]:
        out = {}
        for s in symbols:
            df = self._store.load_bars(s)
            if df is not None:
                out[s] = df.loc[pd.Timestamp(start) : pd.Timestamp(end)]
        return out


# --------------------------------------------------------------------------- Synthetisch
class SyntheticPriceProvider:
    """Erzeugt reproduzierbare Zufallskurse. Einige Symbole bekommen einen eingebauten
    Cup-with-Handle mit Breakout am Ende, damit die Pipeline etwas zu finden hat."""

    def __init__(self, n_symbols: int = 60, seed: int = 7, days: int = 600):
        self.n = n_symbols
        self.seed = seed
        self.days = days
        self.symbols = [f"SYN{i:03d}" for i in range(n_symbols)]
        self.index_symbols = ["SPY", "QQQ", "DIA"]

    def list_symbols(self) -> list[str]:
        return list(self.symbols)

    def _make(self, rng: np.random.Generator, idx: pd.DatetimeIndex, drift: float, vol: float,
              base_price: float, cup: bool) -> pd.DataFrame:
        n = len(idx)
        rets = rng.normal(drift, vol, n)
        close = base_price * np.exp(np.cumsum(rets))
        if cup:
            # 30 % Aufwärtstrend, dann Cup (-25 %), Handle (-8 %), Breakout auf Volumen
            m = n - 140
            close[:m] = np.linspace(base_price, base_price * 1.0, m) * np.exp(np.cumsum(rng.normal(0, 0.008, m)))
            pre = np.linspace(close[m - 1], close[m - 1] * 1.45, 40)
            peak = pre[-1]
            down = np.linspace(peak, peak * 0.75, 35)
            up = np.linspace(peak * 0.75, peak * 0.99, 40)
            handle = np.linspace(peak * 0.99, peak * 0.92, 15)
            hrec = np.linspace(peak * 0.92, peak * 0.985, 8)
            brk = np.array([peak * 1.01, peak * 1.025])
            seg = np.concatenate([pre, down, up, handle, hrec, brk])
            seg = seg * np.exp(rng.normal(0, 0.004, len(seg)))
            close = np.concatenate([close[:m], seg])[:n]
            close = np.pad(close, (0, n - len(close)), mode="edge")
        high = close * (1 + np.abs(rng.normal(0, 0.008, n)))
        low = close * (1 - np.abs(rng.normal(0, 0.008, n)))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
        high = np.maximum.reduce([high, open_, close])
        low = np.minimum.reduce([low, open_, close])
        volume = rng.lognormal(np.log(1_500_000), 0.25, n)
        if cup:
            volume[-2:] *= 2.5      # Breakout-Volumen
            volume[-30:-5] *= 0.6   # Dry-up im Handle
        return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)

    def get_bars(self, symbols: list[str] | None = None, start: date | None = None,
                 end: date | None = None) -> dict[str, pd.DataFrame]:
        rng = np.random.default_rng(self.seed)
        idx = pd.bdate_range(end=pd.Timestamp(end or date.today()), periods=self.days)
        out: dict[str, pd.DataFrame] = {}
        for s in self.index_symbols:
            out[s] = self._make(rng, idx, 0.0004, 0.010, 400.0, cup=False)
        for i, s in enumerate(self.symbols):
            cup = i % 6 == 0
            out[s] = self._make(rng, idx, rng.normal(0.0004, 0.0006), rng.uniform(0.012, 0.025),
                                rng.uniform(15, 120), cup=cup)
        if symbols is not None:
            keep = set(symbols) | set(self.index_symbols)
            out = {k: v for k, v in out.items() if k in keep}
        if start is not None:
            out = {k: v.loc[pd.Timestamp(start):] for k, v in out.items()}
        return out

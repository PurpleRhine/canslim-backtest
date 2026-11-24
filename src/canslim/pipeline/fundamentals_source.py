"""Verbindet EDGAR-Daten mit der C/A-Bewertung -> FundamentalsFn für Screener und Backtest."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from canslim.data.edgar import EdgarClient, annual_series, facts_to_frame, instant_series, quarterly_series
from canslim.screen.fundamentals import FundamentalResult, evaluate_fundamentals

log = logging.getLogger(__name__)


class EdgarFundamentals:
    """Callable(symbol, as_of) -> FundamentalResult | None. Lädt companyfacts einmal pro Symbol."""

    def __init__(self, client: EdgarClient):
        self.client = client
        self._ciks = client.ticker_map()
        self._frames: dict[str, pd.DataFrame | None] = {}
        self._filed: dict[str, np.ndarray] = {}                      # Symbol -> sortierte Einreichungstage
        self._cache: dict[str, tuple[int, FundamentalResult | None]] = {}   # Symbol -> (Berichtsstand, Ergebnis)

    def has_symbol(self, symbol: str) -> bool:
        """Firma reicht Berichte bei der SEC ein (ETFs und die meisten Fonds tun das nicht)."""
        return symbol.upper().replace(".", "-") in self._ciks

    def cik(self, symbol: str) -> int | None:
        return self._ciks.get(symbol.upper().replace(".", "-"))

    def frame(self, symbol: str) -> pd.DataFrame | None:
        if symbol not in self._frames:
            cik = self.cik(symbol)
            if cik is None:
                self._frames[symbol] = None
            else:
                try:
                    self._frames[symbol] = facts_to_frame(self.client.company_facts(cik))
                except Exception as e:  # noqa: BLE001 – einzelne Firmen dürfen scheitern
                    log.warning("EDGAR %s: %s", symbol, e)
                    self._frames[symbol] = None
        return self._frames[symbol]

    def __call__(self, symbol: str, as_of: pd.Timestamp) -> FundamentalResult | None:
        f = self.frame(symbol)
        if f is None or f.empty:
            return None
        # Das Ergebnis hängt nur von den bis as_of eingereichten Werten ab (point-in-time). Solange keine
        # neue Einreichung dazukommt, ist es identisch -> im Backtest einmal je Quartal statt je Screen rechnen.
        filed, cache = self.__dict__.setdefault("_filed", {}), self.__dict__.setdefault("_cache", {})
        try:
            if symbol not in filed:
                filed[symbol] = np.sort(f["filed"].unique())
            state = int(np.searchsorted(filed[symbol], np.datetime64(pd.Timestamp(as_of)), side="right"))
            # nur der letzte Stand je Symbol: Backtest und Live laufen vorwärts, ältere Stände kommen nicht wieder
            hit = cache.get(symbol)
            if hit is None or hit[0] != state:
                hit = cache[symbol] = (state, self._evaluate(symbol, f, as_of))
            return hit[1]
        except Exception:  # noqa: BLE001 – ungewöhnliche XBRL-Daten einer Firma dürfen den Lauf nicht stoppen
            log.warning("EDGAR-Auswertung %s fehlgeschlagen -> C/A fehlen", symbol, exc_info=True)
            return None

    def _by_metric(self, symbol: str, f: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Tabelle je Kennzahl einmal aufteilen (statt bei jeder Auswertung die ganze Tabelle zu filtern)."""
        cache = self.__dict__.setdefault("_split", {})
        parts = cache.get(symbol)
        if parts is None:
            parts = cache[symbol] = {str(m): g for m, g in f.groupby("metric", observed=True, sort=False)}
        return parts

    def _evaluate(self, symbol: str, f: pd.DataFrame, as_of: pd.Timestamp) -> FundamentalResult:
        parts = self._by_metric(symbol, f)
        part = lambda m: parts.get(m, f.iloc[:0])                       # noqa: E731
        eps_q = quarterly_series(part("eps_diluted"), "eps_diluted", as_of)["value"]
        rev_q = quarterly_series(part("revenue"), "revenue", as_of)["value"]
        eps_y = annual_series(part("eps_diluted"), "eps_diluted", as_of)["value"]
        ni_q = quarterly_series(part("net_income"), "net_income", as_of)["value"]
        pt_q = quarterly_series(part("pretax_income"), "pretax_income", as_of)["value"]
        eq = instant_series(part("equity"), "equity", as_of)["value"]
        ni_ttm = float(ni_q.iloc[-4:].sum()) if len(ni_q) >= 4 else None
        equity = float(eq.iloc[-1]) if len(eq) else None
        # TTM-Vorsteuermarge nur, wenn Vorsteuergewinn und Umsatz dieselben 4 Quartale abdecken
        common = pt_q.index.intersection(rev_q.index).sort_values()[-4:]
        pretax_ttm = float(pt_q.loc[common].sum()) if len(common) == 4 else None
        revenue_ttm = float(rev_q.loc[common].sum()) if len(common) == 4 else None
        res = evaluate_fundamentals(eps_q, rev_q, eps_y, ni_ttm, equity,
                                    pretax_ttm=pretax_ttm, revenue_ttm=revenue_ttm)
        if len(eps_q):
            res.metrics["last_quarter_end"] = eps_q.index[-1].date().isoformat()
        return res


# Sharadar SF1 -> dieselben Kennzahlen wie aus EDGAR (TAG_CANDIDATES); Bestandsgrößen ohne Zeitraum
SF1_METRICS = {"eps_diluted": "epsdil", "revenue": "revenue", "net_income": "netinc", "pretax_income": "ebt",
               "equity": "equity"}
SF1_INSTANT = {"equity"}
SF1_PERIOD_DAYS = {"ARQ": 91, "ARY": 364}       # Länge für die Einordnung Quartal/Jahr (QUARTER_DAYS/YEAR_DAYS)


def sf1_to_frame(rows: pd.DataFrame | None) -> pd.DataFrame:
    """SF1-Zeilen (ARQ/ARY) einer Firma -> Tabelle wie edgar.facts_to_frame (metric, prio, start, end, days,
    value, filed). end = reportperiod (Ende der Berichtsperiode), filed = datekey (ab wann bekannt)."""
    if rows is None or rows.empty:
        return pd.DataFrame()
    days = rows["dimension"].map(SF1_PERIOD_DAYS)
    rows, days = rows[days.notna()], days[days.notna()].astype("float64")
    end = pd.to_datetime(rows["reportperiod"]).astype("datetime64[ns]")
    filed = pd.to_datetime(rows["datekey"]).astype("datetime64[ns]")
    parts = []
    for metric, col in SF1_METRICS.items():
        if col not in rows:
            continue
        instant = metric in SF1_INSTANT
        start = (pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]") if instant
                 else end - pd.to_timedelta(days, unit="D"))
        parts.append(pd.DataFrame({"metric": metric, "prio": 0, "start": start, "end": end,
                                   "days": np.nan if instant else days, "value": rows[col].astype("float64"),
                                   "filed": filed}))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if df.empty or not df["value"].notna().any():
        return pd.DataFrame()
    df = df[df["value"].notna()].copy()
    df["days"] = df["days"].astype("float32")
    df["metric"] = df["metric"].astype("category")
    df["prio"] = df["prio"].astype("int8")
    return df[["metric", "prio", "start", "end", "days", "value", "filed"]].reset_index(drop=True)


class SharadarFundamentals(EdgarFundamentals):
    """Wie EdgarFundamentals (gleiche Schnittstelle und Auswertung), Daten aus dem Sharadar-Cache
    (data/sharadar_cache/fundamentals.parquet, SF1 ARQ/ARY). Point-in-time über datekey <= as_of; kein Netz."""

    def __init__(self, path):
        self.client = None                      # keine SEC-Dokumente (Claude-Review gibt es im Backtest nicht)
        self._ciks: dict[str, int] = {}
        df = pd.read_parquet(path)
        self._rows = {str(t): g for t, g in df.groupby("ticker", sort=False)}
        self._frames: dict[str, pd.DataFrame | None] = {}
        self._filed: dict[str, np.ndarray] = {}
        self._cache: dict[str, tuple[int, FundamentalResult | None]] = {}

    def has_symbol(self, symbol: str) -> bool:
        return symbol in self._rows

    def cik(self, symbol: str) -> int | None:
        return None

    def frame(self, symbol: str) -> pd.DataFrame | None:
        if symbol not in self._frames:
            self._frames[symbol] = sf1_to_frame(self._rows.get(symbol)) if symbol in self._rows else None
        return self._frames[symbol]

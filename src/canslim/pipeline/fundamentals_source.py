"""Verbindet EDGAR-Daten mit der C/A-Bewertung -> FundamentalsFn für Screener und Backtest."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from canslim.config import P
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
            state = self._state(symbol, int(np.searchsorted(filed[symbol], np.datetime64(pd.Timestamp(as_of)),
                                                            side="right")), as_of)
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

    def _state(self, symbol: str, filings: int, as_of: pd.Timestamp):
        """Berichtsstand für den Ergebnis-Cache: Zahl der bis as_of bekannten Einreichungen."""
        return filings

    def _parts(self, symbol: str, f: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, pd.DataFrame]:
        return self._by_metric(symbol, f)

    def _evaluate(self, symbol: str, f: pd.DataFrame, as_of: pd.Timestamp) -> FundamentalResult:
        parts = self._parts(symbol, f, as_of)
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
SF1_PER_SHARE = {"eps_diluted"}                 # je Aktie -> Split-Bereinigung (C16); Umsatz, Gewinn, EK nicht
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
    (data/sharadar_cache/fundamentals.parquet, SF1 ARQ/ARY). Point-in-time über datekey <= as_of; kein Netz.

    Split-Bereinigung (C16, ``implementation.data.sharadar_split_adjust``): SF1 ARQ/ARY melden EPS „as reported“,
    also vor einem Split in der alten Aktienbasis. Zum Stichtag as_of wird jeder EPS-Wert mit datekey < Split-Datum
    <= as_of durch das Produkt der Verhältnisse dieser Splits geteilt (Reverse-Split 0.1 -> × 10). Splits nach as_of
    gelten nie (kein Lookahead); Werte mit datekey >= Split-Datum gelten als schon bereinigt."""

    def __init__(self, path, splits_path=None, split_adjust: bool | None = None):
        self.client = None                      # keine SEC-Dokumente (Claude-Review gibt es im Backtest nicht)
        self._ciks: dict[str, int] = {}
        df = pd.read_parquet(path)
        self._rows = {str(t): g for t, g in df.groupby("ticker", sort=False)}
        self._frames: dict[str, pd.DataFrame | None] = {}
        self._filed: dict[str, np.ndarray] = {}
        self._cache: dict[str, tuple[int, FundamentalResult | None]] = {}
        if split_adjust is None:
            split_adjust = bool(P("implementation", "data", "sharadar_split_adjust", default=True))
        self.split_adjust = split_adjust
        self._splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # Ticker -> (Split-Tage, Verhältnisse)
        if split_adjust:
            sp = Path(splits_path) if splits_path else Path(path).with_name("splits.parquet")
            if not sp.exists():
                raise SystemExit(f"{sp} fehlt (Split-Bereinigung der SF1-EPS, implementation.data."
                                 "sharadar_split_adjust: true) – den Sharadar-Cache mit 'canslim sharadar "
                                 "build-cache' neu bauen.")
            s = pd.read_parquet(sp)
            for t, g in s.groupby("ticker", sort=False):
                g = g.sort_values("date")
                self._splits[str(t)] = (pd.to_datetime(g["date"]).to_numpy(dtype="datetime64[ns]"),
                                        g["value"].to_numpy(dtype="float64"))

    def _known_splits(self, symbol: str, as_of) -> int:
        sp = self._splits.get(symbol)
        return 0 if sp is None else int(np.searchsorted(sp[0], np.datetime64(pd.Timestamp(as_of)), side="right"))

    def _state(self, symbol: str, filings: int, as_of: pd.Timestamp):
        # Splits zählen als Ereignisse: nach einem Split ohne neue Einreichung ändert sich die Bereinigung
        return (filings, self._known_splits(symbol, as_of)) if symbol in self._splits else filings

    def _factors(self, symbol: str, filed: pd.Series, as_of) -> np.ndarray | None:
        """Teiler je Zeile: Produkt der Verhältnisse aller Splits mit datekey < Split-Tag <= as_of (None = keiner)."""
        n = self._known_splits(symbol, as_of)
        if n == 0:
            return None
        dates, vals = self._splits[symbol]
        suffix = np.append(np.cumprod(vals[:n][::-1])[::-1], 1.0)    # suffix[i] = Produkt vals[i:n]
        i = np.searchsorted(dates[:n], filed.to_numpy(dtype="datetime64[ns]"), side="right")
        return suffix[i]

    def _parts(self, symbol: str, f: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, pd.DataFrame]:
        parts = super()._parts(symbol, f, as_of)
        if not self._known_splits(symbol, as_of):
            return parts
        out = dict(parts)
        for m in SF1_PER_SHARE:
            g = parts.get(m)
            if g is None or g.empty:
                continue
            k = self._factors(symbol, g["filed"], as_of)
            if k is not None and (k != 1.0).any():
                g = g.copy()
                g["value"] = g["value"].to_numpy(dtype="float64") / k
                out[m] = g
        return out

    def frame_at(self, symbol: str, as_of) -> pd.DataFrame | None:
        """SF1-Tabelle wie frame(), EPS split-bereinigt zum Stichtag as_of (Rohtabelle bleibt unverändert)."""
        f = self.frame(symbol)
        if f is None or f.empty or not self._known_splits(symbol, as_of):
            return f
        mask = f["metric"].astype(str).isin(SF1_PER_SHARE).to_numpy()
        k = self._factors(symbol, f["filed"], as_of)
        if not (k[mask] != 1.0).any():
            return f
        out = f.copy()
        out.loc[mask, "value"] = f["value"].to_numpy(dtype="float64")[mask] / k[mask]
        return out

    def has_symbol(self, symbol: str) -> bool:
        return symbol in self._rows

    def cik(self, symbol: str) -> int | None:
        return None

    def frame(self, symbol: str) -> pd.DataFrame | None:
        if symbol not in self._frames:
            self._frames[symbol] = sf1_to_frame(self._rows.get(symbol)) if symbol in self._rows else None
        return self._frames[symbol]

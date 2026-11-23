"""SEC-EDGAR-Client für Fundamentaldaten – point-in-time-fähig.

Quellen (kostenlos, kein API-Key; User-Agent mit Name + E-Mail ist Pflicht, max. ~10 Anfragen/s):
    https://www.sec.gov/files/company_tickers.json                 Ticker -> CIK
    https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json  alle XBRL-Werte einer Firma
    https://data.sec.gov/submissions/CIK##########.json            Stammdaten inkl. SIC-Code

Kernidee für den Backtest: Jeder XBRL-Wert hat ein Feld `filed` (Einreichungsdatum).
Ein Wert darf zum Stichtag `as_of` nur verwendet werden, wenn `filed <= as_of`.

Bekannte Tücken (siehe Regelwerk §12):
    * Es gibt kein Q4-Formular -> Q4 = Geschäftsjahr minus (Q1+Q2+Q3), bekannt ab 10-K-Datum.
    * Firmen nutzen unterschiedliche Tags (z. B. für Umsatz) -> TAG_CANDIDATES.
    * Einmaleffekte sind NICHT getrennt -> optional Claude-Prüfung für Endkandidaten.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from canslim.config import data_dir

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# Reihenfolge = Priorität. Erster Tag mit Daten gewinnt (pro Periode).
TAG_CANDIDATES: dict[str, list[tuple[str, str, str]]] = {
    # metric: [(taxonomy, tag, unit), ...]
    "eps_diluted": [
        ("us-gaap", "EarningsPerShareDiluted", "USD/shares"),
        ("us-gaap", "EarningsPerShareBasicAndDiluted", "USD/shares"),
        ("us-gaap", "EarningsPerShareBasic", "USD/shares"),
    ],
    "revenue": [
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
        ("us-gaap", "Revenues", "USD"),
        ("us-gaap", "SalesRevenueNet", "USD"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax", "USD"),
    ],
    "net_income": [("us-gaap", "NetIncomeLoss", "USD")],
    "pretax_income": [   # Vorsteuergewinn (Ausnahme zu A-05: starke Vorsteuermarge)
        ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest", "USD"),
        ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments", "USD"),
    ],
    "equity": [
        ("us-gaap", "StockholdersEquity", "USD"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "USD"),
    ],
    "long_term_debt": [("us-gaap", "LongTermDebtNoncurrent", "USD"), ("us-gaap", "LongTermDebt", "USD")],
    "shares_outstanding": [("dei", "EntityCommonStockSharesOutstanding", "shares")],
    "operating_cash_flow": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD")],
}

FLOW_METRICS = {"eps_diluted", "revenue", "net_income", "operating_cash_flow", "pretax_income"}  # Zeitraumgrößen
QUARTER_DAYS = (70, 105)
YEAR_DAYS = (340, 380)


@dataclass
class EdgarClient:
    user_agent: str
    cache_dir: Path | None = None
    min_interval_s: float = 0.12  # ~8 Anfragen/s
    frozen: bool = False          # Backtest: gespeicherte Dateien gelten unabhängig vom Alter, nur Fehlendes laden

    def __post_init__(self) -> None:
        if not self.user_agent or "@" not in self.user_agent:
            raise ValueError("SEC_USER_AGENT muss Name und E-Mail enthalten (SEC-Vorgabe).")
        self.cache_dir = self.cache_dir or (data_dir() / "edgar")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0

    def _get_json(self, url: str, cache_name: str, max_age_h: float = 24.0) -> dict:
        f = self.cache_dir / cache_name
        packed = cache_name.endswith(".gz")          # companyfacts: gzip spart ~90 % Platz (Tausende Dateien)
        if f.exists() and (self.frozen or (time.time() - f.stat().st_mtime) < max_age_h * 3600):
            return json.loads(gzip.decompress(f.read_bytes()) if packed else f.read_text())
        r = self.fetch(url)
        # atomar über eindeutige tmp-Datei: parallele Backtests (run_jobs) lesen nie eine halb geschriebene Datei
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        if packed:
            tmp.write_bytes(gzip.compress(r.content))
        else:
            tmp.write_text(r.text)
        tmp.replace(f)
        return r.json()

    def fetch(self, url: str) -> requests.Response:
        wait = self.min_interval_s - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = requests.get(url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip"}, timeout=30)
        self._last = time.time()
        r.raise_for_status()
        return r

    def ticker_map(self) -> dict[str, int]:
        raw = self._get_json(TICKERS_URL, "company_tickers.json", max_age_h=24 * 7)
        return {v["ticker"].upper(): int(v["cik_str"]) for v in raw.values()}

    def company_facts(self, cik: int) -> dict:
        """Ohne Daten bei der SEC (404): Vermerk facts_<cik>.none, damit nicht jeder Lauf erneut fragt
        (eingefroren: dauerhaft; sonst 30 Tage)."""
        none = self.cache_dir / f"facts_{cik}.none"
        if none.exists() and (self.frozen or time.time() - none.stat().st_mtime < 30 * 86400):
            return {"facts": {}}
        try:
            return self._get_json(FACTS_URL.format(cik=cik), f"facts_{cik}.json.gz")
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                none.touch()
            raise

    def submissions(self, cik: int) -> dict:
        return self._get_json(SUBMISSIONS_URL.format(cik=cik), f"sub_{cik}.json", max_age_h=24 * 7)

    def sic(self, cik: int) -> tuple[str | None, str | None]:
        """SIC-Code und Branchenname. Die submissions-Datei (Liste aller Einreichungen) wird dafür nicht
        abgelegt – bei einigen tausend Firmen wären das Gigabytes; die Codes speichert store.save_sic_map."""
        s = self.fetch(SUBMISSIONS_URL.format(cik=cik)).json()
        return s.get("sic") or None, s.get("sicDescription") or None


# --------------------------------------------------------------------------- Parsing
def facts_to_frame(facts: dict) -> pd.DataFrame:
    """Wandelt companyfacts-JSON in eine flache Tabelle um.

    Spalten: metric, prio, start, end, days, value, filed (tag/form/fy/fp braucht danach niemand mehr – im Backtest
    liegen Tausende dieser Tabellen gleichzeitig im Speicher)
    """
    # Erst alle Rohwerte sammeln, dann spaltenweise umwandeln: pd.to_datetime je Wert kostete
    # bei großen Firmen > 1 s und machte die SEC-Phase des Screens zum Engpass.
    rows = []
    all_facts = facts.get("facts", {})
    for metric, candidates in TAG_CANDIDATES.items():
        for prio, (tax, tag, unit) in enumerate(candidates):
            entries = all_facts.get(tax, {}).get(tag, {}).get("units", {}).get(unit, [])
            rows.extend((metric, tag, prio, e.get("start"), e["end"], e["val"], e["filed"],
                         e.get("form"), e.get("fy"), e.get("fp")) for e in entries)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["metric", "tag", "prio", "start", "end", "value", "filed", "form", "fy", "fp"])
    df = df[df["form"].isin(["10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "40-F"]) | df["form"].isna()].copy()
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d")
    df["value"] = df["value"].astype(float)
    df["days"] = (df["end"] - df["start"]).dt.days.astype("float32")      # NaN bei Stichtagswerten
    df["metric"] = df["metric"].astype("category")
    df["prio"] = df["prio"].astype("int8")
    return df[["metric", "prio", "start", "end", "days", "value", "filed"]].reset_index(drop=True)


def _known_as_of(df: pd.DataFrame, as_of: pd.Timestamp | None) -> pd.DataFrame:
    if as_of is not None:
        df = df[df["filed"] <= as_of]
    return df


def _pick_per_period(df: pd.DataFrame) -> pd.DataFrame:
    """Pro Periode: bester Tag (prio) und dann der zuletzt eingereichte Wert (Restatements, die bis
    zum Stichtag bekannt waren). 'known_since' = erstes Einreichungsdatum dieser Periode.

    numpy-Fassung (Backtest: viele Tausend Aufrufe); Ergebnis gleich _pick_per_period_pandas in den Spalten,
    die gelesen werden (start, end, value, known_since) – gleiche Sortierung (quicksort wie pandas.sort_values),
    gleiche Wahl bei Gleichstand, NaN-Werte wie groupby().last() übersprungen. Test: test_fundamentals.py."""
    if df.empty:
        return df
    start, end, filed = (df[c].to_numpy() for c in ("start", "end", "filed"))   # Zeiteinheit wie gespeichert
    if (start.dtype != end.dtype or start.dtype.kind != "M" or filed.dtype.kind != "M"
            or np.isnat(start).any() or np.isnat(end).any() or np.isnat(filed).any()):
        return _pick_per_period_pandas(df)                 # fehlende Periodengrenzen: groupby verwirft sie
    prio = df["prio"].to_numpy()
    value = df["value"].to_numpy(dtype=float)
    s_i, e_i = start.view("int64"), end.view("int64")
    # Gruppen (start, end) in sortierter Reihenfolge wie groupby(sort=True)
    keys = np.stack([s_i, e_i], axis=1)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    g = len(uniq)
    first_filed = np.full(g, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_filed, inv, filed.view("int64"))
    best = np.full(g, np.iinfo(prio.dtype).max if prio.dtype.kind in "iu" else np.inf, dtype=prio.dtype)
    np.minimum.at(best, inv, prio)
    keep = np.nonzero(prio == best[inv])[0]                 # Reihenfolge wie df[mask]
    order = keep[np.argsort(filed[keep], kind="quicksort")]  # wie sort_values("filed")
    last_val = np.full(g, np.nan)
    for i in order:                                          # groupby().last(): letzter Wert, NaN übersprungen
        v = value[i]
        if v == v:
            last_val[inv[i]] = v
    return pd.DataFrame({"start": uniq[:, 0].copy().view(start.dtype), "end": uniq[:, 1].copy().view(end.dtype),
                         "value": last_val, "known_since": first_filed.view(filed.dtype)})


def _pick_per_period_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """Ursprüngliche pandas-Fassung (Referenz für den Gleichheitstest, Fallback bei fehlenden Periodengrenzen)."""
    if df.empty:
        return df
    first_filed = df.groupby(["start", "end"])["filed"].min().rename("known_since")
    best_prio = df.groupby(["start", "end"])["prio"].transform("min")
    df = df[df["prio"] == best_prio].sort_values("filed")
    df = df.groupby(["start", "end"], as_index=False).last()
    return df.merge(first_filed, left_on=["start", "end"], right_index=True)


def quarterly_series(frame: pd.DataFrame, metric: str, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Quartalswerte (inkl. abgeleitetem Q4) einer Zeitraumgröße, wie sie zum Stichtag bekannt waren.

    Rückgabe: DataFrame index=end (Quartalsende), Spalten value, known_since, derived(bool)
    """
    df = _known_as_of(frame[frame["metric"] == metric], as_of)
    if df.empty:
        return pd.DataFrame(columns=["value", "known_since", "derived"])
    q = _pick_per_period(df[df["days"].between(*QUARTER_DAYS)])
    y = _pick_per_period(df[df["days"].between(*YEAR_DAYS)])
    rows = {r.end: {"value": r.value, "known_since": r.known_since, "derived": False} for r in q.itertuples()}

    # Q4 ableiten: Geschäftsjahr minus die drei Quartale, die in dieses Jahr fallen.
    # Bei EPS ist das eine Näherung (Aktienanzahl schwankt) – als derived markiert.
    for r in y.itertuples():
        if r.end in rows:
            continue
        inside = [v for e, v in rows.items() if r.start < e < r.end and not v["derived"]]
        if len(inside) == 3:
            rows[r.end] = {
                "value": r.value - sum(v["value"] for v in inside),
                "known_since": max(r.known_since, *(v["known_since"] for v in inside)),
                "derived": True,
            }
    if not rows:  # z. B. nur Jahreswerte (20-F-Filer) -> keine Quartale
        return pd.DataFrame(columns=["value", "known_since", "derived"])
    ends = sorted(rows)                                    # = from_dict(orient="index").sort_index(), nur schneller
    out = pd.DataFrame({"value": [rows[e]["value"] for e in ends],
                        "known_since": [rows[e]["known_since"] for e in ends],
                        "derived": [rows[e]["derived"] for e in ends]}, index=pd.DatetimeIndex(ends, name="end"))
    return out


def annual_series(frame: pd.DataFrame, metric: str, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    df = _known_as_of(frame[frame["metric"] == metric], as_of)
    y = _pick_per_period(df[df["days"].between(*YEAR_DAYS)])
    if y.empty:
        return pd.DataFrame(columns=["value", "known_since"])
    return y.set_index("end")[["value", "known_since"]].sort_index()


def instant_series(frame: pd.DataFrame, metric: str, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Bestandsgrößen (Eigenkapital, Schulden, Aktienanzahl) – Stichtagswerte."""
    df = _known_as_of(frame[frame["metric"] == metric], as_of)
    if df.empty:
        return pd.DataFrame(columns=["value", "known_since"])
    df = df.assign(start=df["end"])
    picked = _pick_per_period(df)
    return picked.set_index("end")[["value", "known_since"]].sort_index()

"""Abgleich der Fundamentaldaten SEC EDGAR vs. Sharadar SF1 (Aufgabe C15, `canslim sharadar compare-fundamentals`).

Hintergrund: derselbe Backtest bringt mit EDGAR 18,0 % p. a., mit SF1 6,9 %. Der Befehl sucht, wo SF1 bzw. die
Übersetzung ``sf1_to_frame`` von EDGAR abweicht (oder EDGAR einen Vorteil hat):

1. Quartalsebene: je Aktie × Quartalsende EPS diluted und Umsatz – SF1 (wie die Pipeline ihn sieht) gegen die
   EDGAR-**Erstmeldung** (beides „as reported“) und gegen den EDGAR-Endstand; Datumsabstand datekey − EDGAR
   erstes Einreichungsdatum; Ursachen der Abweichungen.
2. Screen-Ebene: je Screen-Tag und Aktie ``evaluate_fundamentals`` mit beiden Quellen (gleiche Auswertung wie im
   Backtest), Kreuztabelle, Gründe der Unterschiede, Folge-Renditen der Gruppen (Aggregat).
3. Gewinner-Probe (``--trades``): größte Gewinne eines Laufs, EDGAR-Werte (öffentlich), für SF1 nur Merkmale.
4. Bewertung: Hauptursache nach Häufigkeit.

Lizenz: Bericht und summary.json enthalten **keine SF1-Einzelwerte** – nur Zählungen, Anteile, Verteilungen und für
SF1 Merkmale wie „gleich / abweichend (Richtung, grobe Klasse oder Ursache) / fehlt“. Speicher: Aktie für Aktie, die Tabellen beider
Quellen werden nach jeder Aktie wieder freigegeben (Server 3,7 GB).
"""

from __future__ import annotations

import json
import logging
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from canslim import config
from canslim.data.edgar import annual_series, instant_series, quarterly_series
from canslim.screen.fundamentals import year_ago_value

log = logging.getLogger(__name__)

# Eigene Annahmen des Diagnosewerkzeugs (Regelwerk §12.1 „Abgleich EDGAR/SF1“), keine Handelsregeln
MATCH_REL = 0.01                 # übereinstimmend: |Δ| ≤ 1 % relativ ...
MATCH_ABS_EPS = 0.01             # ... oder bei EPS |Δ| ≤ 0,01 $
END_TOL_DAYS = 10                # Quartalsenden beider Quellen gelten bis ±10 Tage als dasselbe Quartal
SHIFT_MAX_DAYS = 46              # 11–46 Tage auseinander: Periodenende/Geschäftsjahr verschoben
RATIO_TOL = 0.02
SPLIT_FACTORS = (1.5, 2, 3, 4, 5, 6, 8, 10, 20)
HORIZONS = (20, 60, 120)
METRICS = ("eps_diluted", "revenue")
CA_CHECKS = ("C-02", "A-01", "A-05")
SF1_COL = {"eps_diluted": "epsdil", "revenue": "revenue"}
WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4}
REPORT_NAME = "sharadar_fundcheck"            # sharadar_* veröffentlicht das Push-Skript nur als .report.md/.summary.json
WINNER_CAUSE = {"split": "Split-Faktor", "sign": "Vorzeichen", "scale": "Einheitenfaktor"}   # Gewinner-Probe
CAUSE_LABEL = {"sign": "Vorzeichen", "scale": "Faktor 1000/1e6", "split": "Split-Faktor", None: "anderer Wert"}
DATE_BUCKETS = ("0", "1-5", "6-30", ">30", "negativ")
REL_BUCKETS = ("≤ 5 %", "5–20 %", "20–100 %", "> 100 %")


# ------------------------------------------------------------------ Hilfen

def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _close(a, b, metric: str = "") -> bool:
    a, b = _num(a), _num(b)
    if a is None or b is None:
        return False
    if metric == "eps_diluted" and abs(a - b) <= MATCH_ABS_EPS + 1e-9:
        return True
    return abs(a - b) <= MATCH_REL * max(abs(a), abs(b)) + 1e-12


def ratio_cause(value, ref, metric: str = "") -> str | None:
    """Typischer Fehler, der value aus ref macht: 'sign', 'scale' (1000/1e6), 'split' oder None."""
    value, ref = _num(value), _num(ref)
    if value is None or ref is None or value == 0 or ref == 0:
        return None
    if _close(value, -ref, metric):
        return "sign"
    r = abs(value / ref)
    for f in (1e3, 1e6):
        if abs(r / f - 1) <= RATIO_TOL or abs(r * f - 1) <= RATIO_TOL:
            return "scale"
    if value * ref > 0 and metric != "revenue":
        for f in SPLIT_FACTORS:
            if abs(r / f - 1) <= RATIO_TOL or abs(r * f - 1) <= RATIO_TOL:
                return "split"
    return None


def _date_bucket(days: int) -> str:
    if days < 0:
        return "negativ"
    if days == 0:
        return "0"
    return "1-5" if days <= 5 else "6-30" if days <= 30 else ">30"


def _rel_bucket(rel: float) -> str:
    a = abs(rel)
    return "≤ 5 %" if a <= 0.05 else "5–20 %" if a <= 0.2 else "20–100 %" if a <= 1 else "> 100 %"


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f} %" if b else "–"


def _empty(frame) -> bool:
    return frame is None or frame.empty


def _series(frame, metric: str, as_of=None) -> pd.DataFrame:
    out = None if _empty(frame) else quarterly_series(frame, metric, as_of)
    if out is None or out.empty:                  # leere Tabelle mit Datumsindex (Vergleiche mit Stichtagen)
        return pd.DataFrame({"value": pd.Series(dtype=float), "known_since": pd.Series(dtype="datetime64[ns]"),
                             "derived": pd.Series(dtype=bool)}, index=pd.DatetimeIndex([], name="end"))
    return out


def sample_symbols(symbols: list[str], n: int | None) -> list[str]:
    """Gleichmäßige, reproduzierbare Stichprobe (jede k-te Aktie der sortierten Liste)."""
    if not n or n >= len(symbols):
        return list(symbols)
    idx = np.linspace(0, len(symbols) - 1, n).round().astype(int)
    return [symbols[i] for i in dict.fromkeys(idx)]


def _needs_fetch(edgar, sym: str) -> bool:
    """True, wenn EDGAR die Firma gleich neu von der SEC laden muss (weder facts_<cik>.json.gz noch .none im
    Cache) – dann weicht der Datenstand vom eingefrorenen Backtest-Cache ab."""
    cache = getattr(getattr(edgar, "client", None), "cache_dir", None)
    if cache is None or sym in getattr(edgar, "_frames", {}):
        return False
    cik = edgar.cik(sym)
    if cik is None:
        return False
    cache = Path(cache)
    return not ((cache / f"facts_{cik}.json.gz").exists() or (cache / f"facts_{cik}.none").exists())


def _release(src, sym: str) -> None:
    """Tabellen einer Aktie aus den Zwischenspeichern der Quelle entfernen (Aktie für Aktie)."""
    for name in ("_frames", "_filed", "_cache", "_split"):
        d = getattr(src, name, None)
        if isinstance(d, dict):
            d.pop(sym, None)


def _frame_at(src, sym: str, as_of):
    """Tabelle, wie die Auswertung sie zum Stichtag sieht: SF1 split-bereinigt (C16, frame_at), sonst frame."""
    fa = getattr(src, "frame_at", None)
    return fa(sym, as_of) if fa is not None else src.frame(sym)


# ------------------------------------------------------------------ 1. Quartalsebene

def _first_reported(frame, metric: str, lo: pd.Timestamp, hi: pd.Timestamp) -> dict:
    """Quartalsende -> Wert, wie er beim ersten Bekanntwerden aussah (inkl. abgeleitetem Q4)."""
    if _empty(frame):
        return {}
    part = frame[frame["metric"] == metric]
    if part.empty:
        return {}
    out: dict = {}
    for d in np.unique(part["filed"].to_numpy()):
        if d < np.datetime64(lo):
            continue
        qs = quarterly_series(part, metric, pd.Timestamp(d))
        for end, v in zip(qs.index, qs["value"].to_numpy(dtype=float)):
            if end not in out and lo <= end <= hi:
                out[end] = v
    return out


def _sf1_quarter_rows(raw: pd.DataFrame | None) -> pd.DataFrame:
    """ARQ-Zeilen je reportperiod: Anzahl Zeilen, erstes datekey, Werte unterschiedlich?"""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["rows", "first_datekey", "values_differ"], index=pd.DatetimeIndex([]))
    q = raw[raw["dimension"] == "ARQ"]
    if q.empty:
        return pd.DataFrame(columns=["rows", "first_datekey", "values_differ"], index=pd.DatetimeIndex([]))
    rp = pd.to_datetime(q["reportperiod"])
    cols = [c for c in SF1_COL.values() if c in q.columns]
    g = q.assign(_rp=rp, _dk=pd.to_datetime(q["datekey"])).groupby("_rp")
    out = pd.DataFrame({"rows": g.size(), "first_datekey": g["_dk"].min()})
    out["values_differ"] = (g[cols].nunique(dropna=True) > 1).any(axis=1) if cols else False
    return out


def compare_quarters(e_frame, sf1_raw, sf1_frame, lo: pd.Timestamp, hi: pd.Timestamp,
                     bank: bool = False) -> pd.DataFrame:
    """Je Kennzahl × Quartalsende ein Datensatz: kind (quarter | q4_derived), status (match | deviation |
    edgar_only | sf1_only), rel_dev (SF1 vs. EDGAR-Erstmeldung), date_diff (SF1 erstes datekey − EDGAR erstes
    Einreichungsdatum, Tage), cause, sf1_rows (ARQ-Zeilen des Quartals), edgar_changed/edgar_change_cause (EDGAR-
    Endstand ≠ Erstmeldung), sf1_changed/sf1_change_cause (SF1-Endstand ≠ SF1-Erstmeldung). Verglichen wird
    Erstmeldung gegen Erstmeldung (beide as reported, wie zum Zeitpunkt des Bekanntwerdens). Bleibt im Speicher
    des Aufrufers (nur Aggregate gehen in den Bericht)."""
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    sq = _sf1_quarter_rows(sf1_raw)
    recs = []
    for metric in METRICS:
        e_now = _series(e_frame, metric)
        e_now = e_now[(e_now.index >= lo) & (e_now.index <= hi)]
        e_first = _first_reported(e_frame, metric, lo, hi)
        s_now = _series(sf1_frame, metric)
        s_now = s_now[(s_now.index >= lo) & (s_now.index <= hi)]
        s_first = _first_reported(sf1_frame, metric, lo, hi)
        e_years = annual_series(e_frame, metric)["value"] if not _empty(e_frame) else pd.Series(dtype=float)
        s_ends = s_now.index.to_numpy()
        used: set = set()
        tol = np.timedelta64(END_TOL_DAYS, "D")
        for end, row in e_now.iterrows():
            kind = "q4_derived" if bool(row["derived"]) else "quarter"
            e_val = e_first.get(end, row["value"])
            rec = {"metric": metric, "end": end, "kind": kind, "status": "edgar_only", "rel_dev": np.nan,
                   "date_diff": np.nan, "cause": None, "sf1_rows": 0, "edgar_changed": False,
                   "edgar_change_cause": None, "sf1_changed": False, "sf1_change_cause": None}
            if not _close(row["value"], e_val, metric):
                rec["edgar_changed"] = True
                rec["edgar_change_cause"] = ratio_cause(row["value"], e_val, metric) or "restatement"
            j = None
            if len(s_ends):
                diff = np.abs(s_ends - np.datetime64(end))
                k = int(np.argmin(diff))
                if diff[k] <= tol and k not in used:
                    j = k
                elif _shifted(diff):
                    rec["cause"] = "Periodenende verschoben"
            if j is None:
                rec["cause"] = rec["cause"] or "SF1 ohne dieses Quartal"
                recs.append(rec)
                continue
            used.add(j)
            s_end = pd.Timestamp(s_ends[j])
            s_last = s_now["value"].iloc[j]
            s_val = s_first.get(s_end, s_last)                         # SF1-Erstmeldung
            if not _close(s_last, s_val, metric):
                rec["sf1_changed"] = True
                rec["sf1_change_cause"] = ratio_cause(s_last, s_val, metric) or "restatement"
            if s_end in sq.index:
                rec["sf1_rows"] = int(sq.at[s_end, "rows"])
                first_dk = sq.at[s_end, "first_datekey"]
            else:
                first_dk = s_now["known_since"].iloc[j]
            rec["date_diff"] = int((pd.Timestamp(first_dk) - pd.Timestamp(row["known_since"])).days)
            if _close(s_val, e_val, metric):
                rec["status"] = "match"
            else:
                rec["status"] = "deviation"
                rec["rel_dev"] = (s_val - e_val) / abs(e_val) if e_val else np.inf
                rec["cause"] = _deviation_cause(metric, kind, end, s_val, e_val, row["value"], e_years, bank)
            recs.append(rec)
        for k, end in enumerate(s_ends):
            if k in used:
                continue
            end = pd.Timestamp(end)
            shifted = bool(len(e_now)) and _shifted(np.abs(e_now.index.to_numpy() - np.datetime64(end)))
            recs.append({"metric": metric, "end": end, "kind": "quarter", "status": "sf1_only", "rel_dev": np.nan,
                         "date_diff": np.nan,
                         "cause": "Periodenende verschoben" if shifted else "EDGAR ohne dieses Quartal",
                         "sf1_rows": int(sq.at[end, "rows"]) if end in sq.index else 0,
                         "edgar_changed": False, "edgar_change_cause": None,
                         "sf1_changed": False, "sf1_change_cause": None})
    cols = ["metric", "end", "kind", "status", "rel_dev", "date_diff", "cause", "sf1_rows", "edgar_changed",
            "edgar_change_cause", "sf1_changed", "sf1_change_cause"]
    return pd.DataFrame(recs, columns=cols)


def _shifted(diff: np.ndarray) -> bool:
    """Nächstes Quartalsende der anderen Quelle 11–46 Tage entfernt (nicht näher): Periodenende verschoben."""
    if not len(diff):
        return False
    d = np.min(diff)
    return bool(np.timedelta64(END_TOL_DAYS, "D") < d <= np.timedelta64(SHIFT_MAX_DAYS, "D"))


def _deviation_cause(metric, kind, end, s_val, e_first, e_now, e_years: pd.Series, bank: bool) -> str:
    c = ratio_cause(s_val, e_first, metric)
    if c in ("sign", "scale"):
        return CAUSE_LABEL[c]
    if kind == "q4_derived" and len(e_years):
        near = e_years[abs(e_years.index - end) <= pd.Timedelta(days=END_TOL_DAYS)]
        if len(near) and _close(s_val, near.iloc[-1], metric):
            return "Q4 = Jahreswert"
    if c == "split":
        return CAUSE_LABEL[c]
    if _close(s_val, e_now, metric):
        return "SF1 = späterer EDGAR-Wert"
    if bank and metric == "revenue":
        return "Finanzwerte-Umsatz (SIC 60–67)"
    if kind == "q4_derived":
        return "Q4-Ableitung"
    return "sonstige"


# ------------------------------------------------------------------ 2. Screen-Ebene

def _status(res, key: str) -> str:
    if res is None:
        return "missing"
    checks = res.checks
    if key == "C":
        keys = ("C-02",)
    elif key == "A":
        keys = ("A-01", "A-05")
    elif key == "CA":
        keys = CA_CHECKS
    else:
        keys = (key,)
    vals = [checks.get(k) for k in keys]
    if all(v is True for v in vals):
        return "pass"
    if any(v is False for v in vals):
        return "fail"
    return "missing"


class _Inputs:
    """Eingaben der C/A-Auswertung zum Stichtag (wie EdgarFundamentals._evaluate) – nur für Erklärungen."""

    def __init__(self, frame, as_of):
        self.ok = not _empty(frame)
        if not self.ok:
            return
        self.eps_q = quarterly_series(frame, "eps_diluted", as_of)["value"].dropna().sort_index()
        self.rev_q = quarterly_series(frame, "revenue", as_of)["value"].dropna().sort_index()
        self.eps_y = annual_series(frame, "eps_diluted", as_of)["value"].dropna().sort_index()
        ni_q = quarterly_series(frame, "net_income", as_of)["value"]
        eq = instant_series(frame, "equity", as_of)["value"]
        self.ni_ttm = float(ni_q.iloc[-4:].sum()) if len(ni_q) >= 4 else None
        self.equity = float(eq.iloc[-1]) if len(eq) else None


def _explain(check: str, re, rs, ie: _Inputs, is_: _Inputs, e_frame, s_frame) -> str:
    if re is None or not ie.ok:
        return "EDGAR ohne Daten"
    if rs is None or not is_.ok:
        return "SF1 ohne Daten"
    if check == "C-02":
        qe, qs = ie.eps_q, is_.eps_q
        if not len(qe):
            return "EDGAR ohne Quartale"
        if not len(qs):
            return "SF1 ohne Quartale"
        le, ls = qe.index[-1], qs.index[-1]
        if abs(le - ls) > pd.Timedelta(days=END_TOL_DAYS):
            late, other_frame = ("SF1", s_frame) if le > ls else ("EDGAR", e_frame)
            target = max(le, ls)
            full = _series(other_frame, "eps_diluted").index
            known_later = bool(len(full)) and bool((abs(full - target) <= pd.Timedelta(days=END_TOL_DAYS)).any())
            return (f"{late} kennt letztes Quartal noch nicht (späteres Datum)" if known_later
                    else f"{late} fehlt das letzte Quartal")
        if not _close(qs.iloc[-1], qe.iloc[-1], "eps_diluted"):
            return f"aktuelles Quartal anders: {CAUSE_LABEL[ratio_cause(qs.iloc[-1], qe.iloc[-1], 'eps_diluted')]}"
        ye, ys = year_ago_value(qe, le), year_ago_value(qs, ls)
        if ye is None or ys is None:
            return f"Vorjahresquartal fehlt ({'EDGAR' if ye is None else 'SF1'})"
        if not _close(ys, ye, "eps_diluted"):
            return f"Vorjahresquartal anders: {CAUSE_LABEL[ratio_cause(ys, ye, 'eps_diluted')]}"
        return "sonstiges (gleiche Werte)"
    if check == "A-01":
        ye, ys = ie.eps_y, is_.eps_y
        if not len(ye) or not len(ys):
            return f"Jahreswerte fehlen ({'EDGAR' if not len(ye) else 'SF1'})"
        if abs(ye.index[-1] - ys.index[-1]) > pd.Timedelta(days=END_TOL_DAYS):
            return "letztes Geschäftsjahr unterschiedlich bekannt"
        n = min(len(ye), len(ys), 5)
        for a, b in zip(ys.iloc[-n:][::-1], ye.iloc[-n:][::-1]):
            if not _close(a, b, "eps_diluted"):
                return f"Jahres-EPS anders: {CAUSE_LABEL[ratio_cause(a, b, 'eps_diluted')]}"
        if len(ye) != len(ys):
            return f"weniger Geschäftsjahre ({'EDGAR' if len(ye) < len(ys) else 'SF1'})"
        return "Ausnahmeweg A-04/A-09/A-10 (Quartale) anders"
    # A-05
    if ie.equity is None or is_.equity is None:
        return f"Eigenkapital fehlt ({'EDGAR' if ie.equity is None else 'SF1'})"
    if ie.ni_ttm is None or is_.ni_ttm is None:
        return f"Nettogewinn TTM fehlt ({'EDGAR' if ie.ni_ttm is None else 'SF1'})"
    if not _close(is_.equity, ie.equity):
        return "Eigenkapital anders"
    if not _close(is_.ni_ttm, ie.ni_ttm):
        return "Nettogewinn TTM anders"
    return "Vorsteuermarge anders"


class Accumulator:
    """Sammelt nur Aggregate (Zählungen, Folge-Renditen als Zahlenlisten ohne Ticker)."""

    def __init__(self):
        self.q = {m: {k: Counter() for k in ("quarter", "q4_derived")} for m in METRICS}
        self.q_dates = {m: {k: Counter() for k in ("quarter", "q4_derived")} for m in METRICS}
        self.q_rel = {m: {k: Counter() for k in ("quarter", "q4_derived")} for m in METRICS}
        self.q_cause = {m: Counter() for m in METRICS}
        self.q_changed = {m: Counter() for m in METRICS}
        self.q_vs_now = {m: Counter() for m in METRICS}
        self.q_sf1_changed = {m: Counter() for m in METRICS}
        self.fwd_delisted = Counter()               # Fenster über das Kursende einer delisteten Aktie: letzter Kurs
        self.fwd_beyond = Counter()                 # Fenster über das Datenende hinaus: weggelassen
        self.multi = Counter()
        self.checks = {k: Counter() for k in CA_CHECKS + ("C", "A", "CA")}
        self.cross = {k: Counter() for k in ("C", "A", "CA")}
        self.reasons = {k: Counter() for k in CA_CHECKS}
        self.returns = {g: {h: [] for h in HORIZONS} for g in ("beide", "nur EDGAR", "nur SF1")}
        self.screen_rows = 0
        self.screened = 0
        self.symbols_quarters = 0
        self.winners: list[dict] = []
        self.winner_fails = Counter()
        self.winner_ca = Counter()
        self.winner_trades = 0

    # --- Quartale
    def add_quarters(self, q: pd.DataFrame, multi: tuple[int, int]) -> None:
        self.symbols_quarters += 1
        self.multi["quarters"] += multi[0]
        self.multi["values_differ"] += multi[1]
        for r in q.itertuples(index=False):
            self.q[r.metric][r.kind][r.status] += 1
            if r.status in ("match", "deviation"):
                self.q_dates[r.metric][r.kind][_date_bucket(int(r.date_diff))] += 1
            if r.status == "deviation":
                self.q_rel[r.metric][r.kind][_rel_bucket(r.rel_dev)] += 1
            if r.status != "match" and r.cause:
                self.q_cause[r.metric][r.cause] += 1
            if r.sf1_changed:
                self.q_sf1_changed[r.metric][r.sf1_change_cause] += 1
            if r.edgar_changed:
                self.q_changed[r.metric][r.edgar_change_cause] += 1
                if r.status in ("match", "deviation"):
                    self.q_vs_now[r.metric]["SF1 = EDGAR-Erstmeldung" if r.status == "match"
                                            else "SF1 ≠ EDGAR-Erstmeldung"] += 1

    # --- Screens
    def add_screen(self, outcome: dict, fwd: dict[int, float]) -> None:
        self.screen_rows += 1
        for k, (a, b) in outcome["status"].items():
            self.checks[k]["same" if a == b else "different"] += 1
            if k in self.cross:
                self.cross[k][(a, b)] += 1
        for k, reason in outcome["reasons"].items():
            self.reasons[k][reason] += 1
        g = outcome["group"]
        if g:
            for h, v in fwd.items():
                self.returns[g][h].append(v)

    # --- Ausgabe
    def summary(self) -> dict:
        def qblock(m, k):
            c = self.q[m][k]
            return {"match": c["match"], "deviation": c["deviation"], "edgar_only": c["edgar_only"],
                    "sf1_only": c["sf1_only"],
                    "date_diff": {b: self.q_dates[m][k][b] for b in DATE_BUCKETS},
                    "rel_dev": {b: self.q_rel[m][k][b] for b in REL_BUCKETS}}

        quarters = {m: {k: qblock(m, k) for k in ("quarter", "q4_derived")} for m in METRICS}
        for m in METRICS:
            quarters[m]["causes"] = dict(self.q_cause[m].most_common())
            quarters[m]["edgar_changed_later"] = dict(self.q_changed[m].most_common())
            quarters[m]["edgar_changed_vs_sf1"] = dict(self.q_vs_now[m])
            quarters[m]["sf1_changed_later"] = dict(self.q_sf1_changed[m].most_common())
        quarters["sf1_multi_row_quarters"] = self.multi["quarters"]
        quarters["sf1_multi_row_values_differ"] = self.multi["values_differ"]
        states = ("pass", "fail", "missing")
        cross = {k: {a: {b: self.cross[k][(a, b)] for b in states} for a in states} for k in self.cross}
        rets = {}
        for g, hs in self.returns.items():
            rets[g] = {}
            for h, v in hs.items():
                a = np.asarray(v, dtype=float)
                rets[g][str(h)] = {"n": int(len(a)), "mean": round(float(a.mean()), 2) if len(a) else None,
                                   "median": round(float(np.median(a)), 2) if len(a) else None}
        screen = {"rows": self.screen_rows, "symbols_screened": self.screened,
                  "checks": {k: dict(c) for k, c in self.checks.items()},
                  "crosstab_C": cross["C"], "crosstab_A": cross["A"], "crosstab_CA": cross["CA"],
                  "reasons": {k: dict(c.most_common()) for k, c in self.reasons.items()},
                  "forward_returns": rets,
                  "forward_delisted_last_price": {str(h): self.fwd_delisted[h] for h in HORIZONS},
                  "forward_beyond_data_end": {str(h): self.fwd_beyond[h] for h in HORIZONS}}
        winners = {"trades": self.winner_trades, "rows": len(self.winners), "sf1_fails": dict(self.winner_fails),
                   "edgar_vs_sf1_CA": {f"{a}/{b}": n for (a, b), n in self.winner_ca.items()}}
        return {"quarters": quarters, "screen": screen, "winners": winners}


def _outcome(re, rs, e_frame, s_frame, as_of) -> dict:
    status = {k: (_status(re, k), _status(rs, k)) for k in CA_CHECKS + ("C", "A", "CA")}
    reasons = {}
    diff = [k for k in CA_CHECKS if status[k][0] != status[k][1]]
    if diff:
        ie = _Inputs(e_frame, as_of) if re is not None else _Inputs(None, as_of)
        is_ = _Inputs(s_frame, as_of) if rs is not None else _Inputs(None, as_of)
        for k in diff:
            try:
                reasons[k] = _explain(k, re, rs, ie, is_, e_frame, s_frame)
            except Exception:  # noqa: BLE001 – eine ungewöhnliche Aktie darf die Auswertung nicht stoppen
                log.debug("Erklärung %s fehlgeschlagen", k, exc_info=True)
                reasons[k] = "nicht erklärbar"
    ep, sp = status["CA"][0] == "pass", status["CA"][1] == "pass"
    group = "beide" if ep and sp else "nur EDGAR" if ep else "nur SF1" if sp else None
    return {"status": status, "reasons": reasons, "group": group}


def _universe(bars: pd.DataFrame, exchange: str | None, use_filter: bool) -> np.ndarray:
    if not use_filter:
        return np.ones(len(bars), dtype=bool)
    from canslim.screen.technicals import add_indicators
    from canslim.screen.universe import universe_mask

    return universe_mask(add_indicators(bars), exchange)


def _forward(close: np.ndarray, p: int, delisted: bool, acc: Accumulator, counted: bool) -> dict[int, float]:
    """Folge-Renditen ab Index p. Delistete Aktie: Fenster über ihr Kursende hinaus mit dem letzten Kurs bewerten
    (sonst fehlten gerade die Verlierer); andere: Fenster über das Datenende hinaus weglassen und zählen."""
    out: dict[int, float] = {}
    if close[p] <= 0:
        return out
    for h in HORIZONS:
        if p + h < len(close):
            out[h] = (close[p + h] / close[p] - 1) * 100
        elif delisted:
            out[h] = (close[-1] / close[p] - 1) * 100
            if counted:
                acc.fwd_delisted[h] += 1
        elif counted:
            acc.fwd_beyond[h] += 1
    return out


def _screen_symbol(acc: Accumulator, sym: str, edgar, sf1, bars: pd.DataFrame, dates: list[pd.Timestamp],
                   exchange: str | None, use_filter: bool, delisted: bool = False) -> None:
    bars = bars.sort_index()
    mask = _universe(bars, exchange, use_filter)
    idx = bars.index.to_numpy()
    close = bars["close"].to_numpy(dtype=float)
    e_frame = edgar.frame(sym)
    prev = None
    seen = False
    for d in dates:
        p = int(np.searchsorted(idx, np.datetime64(d), side="right")) - 1
        if p < 0 or idx[p] < np.datetime64(d - pd.Timedelta(days=5)) or not mask[p]:
            continue
        seen = True
        re, rs = edgar(sym, d), sf1(sym, d)
        if prev is not None and prev[0] is re and prev[1] is rs:        # gleicher Berichtsstand -> gleiches Ergebnis
            out = prev[2]
        else:
            out = _outcome(re, rs, e_frame, _frame_at(sf1, sym, d), d)     # SF1-EPS bereinigt wie rs
            prev = (re, rs, out)
        acc.add_screen(out, _forward(close, p, delisted, acc, counted=out["group"] is not None))
    acc.screened += int(seen)


# ------------------------------------------------------------------ 3. Gewinner-Probe

def _feature_value(s_val, e_val, metric) -> str:
    if _num(s_val) is None:
        return "fehlt"
    if _num(e_val) is None:
        return "–"
    if _close(s_val, e_val, metric):
        return "gleich"
    # nur grobe Klasse + Richtung bzw. erkannte Ursache: aus EDGAR-Wert + genauem Prozent ließe sich der
    # SF1-Wert zurückrechnen (Lizenz)
    direction = "höher" if s_val > e_val else "niedriger"
    cause = ratio_cause(s_val, e_val, metric)
    if cause in ("split", "sign", "scale"):        # ohne Faktor: sonst wäre der SF1-Wert zurückrechenbar
        return f"abweichend ({direction}, {WINNER_CAUSE[cause]})"
    rel = abs(s_val - e_val) / abs(e_val) if e_val else np.inf
    cls = "< 5 %" if rel < 0.05 else "5–25 %" if rel < 0.25 else "25–100 %" if rel <= 1 else "> 100 %"
    return f"abweichend ({direction}, {cls})"


def _lookup(series: pd.DataFrame, end) -> pd.Series | None:
    if series is None or not len(series):
        return None
    near = series[abs(series.index - end) <= pd.Timedelta(days=END_TOL_DAYS)]
    return near.iloc[-1] if len(near) else None


def _winner_row(sym, d, ret, edgar, sf1, sq) -> tuple[dict, str, str, list[str]]:
    re, rs = edgar(sym, d), sf1(sym, d)
    e_frame, s_frame = edgar.frame(sym), _frame_at(sf1, sym, d)     # SF1-EPS split-bereinigt zum Kaufdatum
    e_ca, s_ca = _status(re, "CA"), _status(rs, "CA")
    fails = []
    for k in CA_CHECKS:
        st = _status(rs, k)
        if st != "pass":
            fails.append(k if st == "fail" else f"{k} (fehlt)")
    row = {"Ticker": sym, "Datum": d.date().isoformat(), "Gewinn %": f"{ret:+.0f}" if _num(ret) is not None else "–",
           "EDGAR C/A": {"pass": "bestanden", "fail": "nicht bestanden", "missing": "fehlt"}[e_ca],
           "SF1 C/A": {"pass": "bestanden", "fail": "nicht bestanden", "missing": "fehlt"}[s_ca],
           "SF1 scheitert an": ", ".join(fails) or "–",
           "EDGAR Quartal": "–", "EDGAR EPS": "–", "EDGAR EPS Vorjahr": "–", "EDGAR Umsatz Mio $": "–",
           "EDGAR eingereicht": "–", "SF1 EPS": "–", "SF1 EPS Vorjahr": "–", "SF1 Umsatz": "–",
           "SF1 datekey": "–"}
    eps_e = _series(e_frame, "eps_diluted", d)
    if len(eps_e):
        end = eps_e.index[-1]
        e_eps = eps_e["value"].iloc[-1]
        e_prev = year_ago_value(eps_e["value"].dropna(), end)
        rev_e = _lookup(_series(e_frame, "revenue", d), end)
        row.update({"EDGAR Quartal": end.date().isoformat(), "EDGAR EPS": f"{e_eps:.2f}",
                    "EDGAR EPS Vorjahr": f"{e_prev:.2f}" if e_prev is not None else "–",
                    "EDGAR Umsatz Mio $": f"{rev_e['value'] / 1e6:,.1f}" if rev_e is not None else "–",
                    "EDGAR eingereicht": pd.Timestamp(eps_e["known_since"].iloc[-1]).date().isoformat()})
        s_eps_all = _series(s_frame, "eps_diluted")                  # ohne Stichtag; Zeitpunkt zeigt datekey
        s_cur = _lookup(s_eps_all, end)
        row["SF1 EPS"] = _feature_value(s_cur["value"] if s_cur is not None else None, e_eps, "eps_diluted")
        s_prev = year_ago_value(s_eps_all["value"].dropna(), end) if len(s_eps_all) else None
        row["SF1 EPS Vorjahr"] = _feature_value(s_prev, e_prev, "eps_diluted") if e_prev is not None else "–"
        s_rev = _lookup(_series(s_frame, "revenue"), end)
        row["SF1 Umsatz"] = _feature_value(s_rev["value"] if s_rev is not None else None,
                                           rev_e["value"] if rev_e is not None else None, "revenue")
        if s_cur is not None:
            near = sq[abs(sq.index - end) <= pd.Timedelta(days=END_TOL_DAYS)] if len(sq) else sq
            dk = near["first_datekey"].iloc[0] if len(near) else s_cur["known_since"]
            n = int((pd.Timestamp(dk) - pd.Timestamp(eps_e["known_since"].iloc[-1])).days)
            row["SF1 datekey"] = ("datekey gleich" if n == 0 else "datekey früher" if n < 0 else
                                  "datekey +1–5 Tage" if n <= 5 else "datekey +6–30 Tage" if n <= 30
                                  else "datekey > +30 Tage")
        else:
            row["SF1 datekey"] = "fehlt"
    return row, e_ca, s_ca, fails


def _winner_probe(acc: Accumulator, trades: pd.DataFrame, edgar, sf1, trading_days, n: int = 30) -> None:
    t = trades.copy()
    if {"exit_price", "avg_entry", "shares"} <= set(t.columns):
        t["profit_sort"] = (t["exit_price"] - t["avg_entry"]) * t["shares"]
    else:
        t["profit_sort"] = t.get("return_pct")
    t = t.dropna(subset=["profit_sort"]).sort_values("profit_sort", ascending=False).head(n)
    acc.winner_trades = len(t)
    days = pd.DatetimeIndex(trading_days) if trading_days is not None else None
    rows = []
    for sym, g in t.groupby("symbol", sort=False):                  # Aktie für Aktie
        sym = str(sym)
        sq = _sf1_quarter_rows(getattr(sf1, "_rows", {}).get(sym))
        for tr in g.itertuples(index=False):
            entry = pd.Timestamp(tr.entry_date).normalize()
            if days is not None and len(days):
                p = int(days.searchsorted(entry, side="right")) - 1
                before = days[p - 5] if p >= 5 else entry - pd.offsets.BDay(5)
            else:
                before = entry - pd.offsets.BDay(5)
            for d in (entry, pd.Timestamp(before)):
                try:
                    row, e_ca, s_ca, fails = _winner_row(sym, d, getattr(tr, "return_pct", None), edgar, sf1, sq)
                except Exception:  # noqa: BLE001
                    log.warning("Gewinner-Probe %s %s fehlgeschlagen", sym, d, exc_info=True)
                    continue
                row["_profit"] = tr.profit_sort
                rows.append(row)
                acc.winner_ca[(e_ca, s_ca)] += 1
                for f in fails:
                    acc.winner_fails[f.split(" ")[0]] += 1
        _release(edgar, sym)
        _release(sf1, sym)
    rows.sort(key=lambda r: -r["_profit"])          # stabil: je Trade Kaufdatum, dann 5 Tage davor
    for r in rows:
        r.pop("_profit")
    acc.winners = rows


# ------------------------------------------------------------------ Lauf

def run_compare(edgar, sf1, symbols: Iterable[str], screen_dates: list, bars_fn: Callable[[str], pd.DataFrame | None],
                *, start, end, quarters_from=None, quarters_to=None, trades: pd.DataFrame | None = None,
                sic: dict | None = None, exchanges: dict | None = None, trading_days=None,
                universe_filter: bool = True, delisted: set[str] | None = None) -> tuple[str, dict]:
    """Vergleicht beide Quellen Aktie für Aktie. Gibt (Markdown-Bericht, summary) zurück – nur Aggregate.
    delisted: Ticker, die laut Sharadar delistet sind (Folge-Renditen dann bis zum letzten Kurs)."""
    t0 = time.time()
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    q_lo = pd.Timestamp(quarters_from) if quarters_from is not None else start - pd.DateOffset(years=2)
    q_hi = pd.Timestamp(quarters_to) if quarters_to is not None else end
    dates = [pd.Timestamp(d) for d in screen_dates if start <= pd.Timestamp(d) <= end]
    sic, exchanges = sic or {}, exchanges or {}
    acc = Accumulator()
    symbols = list(symbols)
    rows_by = getattr(sf1, "_rows", {})
    delisted = delisted or set()
    counts: Counter = Counter()
    for i, sym in enumerate(symbols, 1):
        try:
            if _needs_fetch(edgar, sym):
                counts["edgar_fetched"] += 1
            e_frame = edgar.frame(sym)
            if _empty(e_frame):
                counts["edgar_missing"] += 1
            raw = rows_by.get(sym)
            code = str((sic.get(sym) or {}).get("sic") or "")
            bank = code.isdigit() and 6000 <= int(code) < 6800
            q = compare_quarters(e_frame, raw, sf1.frame(sym), q_lo, q_hi, bank=bank)
            sq = _sf1_quarter_rows(raw)
            sq = sq[(sq.index >= q_lo) & (sq.index <= q_hi)]
            acc.add_quarters(q, (int((sq["rows"] > 1).sum()), int((sq["rows"] > 1).mul(sq["values_differ"]).sum())))
            bars = bars_fn(sym)
            if bars is not None and not bars.empty and dates:
                _screen_symbol(acc, sym, edgar, sf1, bars, dates, exchanges.get(sym), universe_filter,
                               delisted=sym in delisted)
        except Exception:  # noqa: BLE001 – eine Aktie darf den Abgleich nicht stoppen
            counts["symbols_failed"] += 1
            log.warning("Abgleich %s fehlgeschlagen", sym, exc_info=True)
        finally:
            _release(edgar, sym)
            _release(sf1, sym)
        if i % 200 == 0:
            log.info("Abgleich: %d/%d Aktien, %.0f s", i, len(symbols), time.time() - t0)
    if trades is not None and len(trades):
        _winner_probe(acc, trades, edgar, sf1, trading_days)
    summary = acc.summary()
    summary["meta"] = {"start": start.date().isoformat(), "end": end.date().isoformat(),
                       "quarters_from": q_lo.date().isoformat(), "quarters_to": q_hi.date().isoformat(),
                       "symbols": len(symbols), "screen_dates": len(dates), "universe_filter": universe_filter,
                       "symbols_failed": counts["symbols_failed"], "edgar_missing": counts["edgar_missing"],
                       "edgar_fetched": counts["edgar_fetched"], "delisted": len(set(symbols) & delisted),
                       "seconds": round(time.time() - t0, 1),
                       "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0)}
    summary["assessment"] = assess(summary)
    return render(summary, acc.winners), summary


# ------------------------------------------------------------------ Bewertung und Bericht

def assess(s: dict) -> list[str]:
    out = []
    reasons = Counter()
    for k, c in s["screen"]["reasons"].items():
        for r, n in c.items():
            reasons[f"{k}: {r}"] += n
    total = sum(reasons.values())
    if total:
        top = reasons.most_common(3)
        out.append("Häufigste Ursache unterschiedlicher C/A-Ergebnisse (Screen-Tage × Aktien): "
                   + "; ".join(f"{r} ({_pct(n, total)})" for r, n in top) + ".")
    else:
        out.append("Keine unterschiedlichen C/A-Ergebnisse gefunden.")
    causes = Counter()
    for m in METRICS:
        causes.update(s["quarters"][m]["causes"])
    if causes:
        r, n = causes.most_common(1)[0]
        out.append(f"Quartalsebene: häufigste Abweichungsart „{r}“ ({n:,} von {sum(causes.values()):,} "
                   "nicht übereinstimmenden Quartalswerten).")
    ch = s["quarters"]["eps_diluted"]["edgar_changed_later"]
    if ch:
        out.append(f"EDGAR ändert EPS-Werte später (Vergleichszahlen späterer Berichte) bei {sum(ch.values()):,} "
                   f"Quartalen, davon Split-Faktor {ch.get('split', 0):,}; SF1 ARQ bleibt as reported – betrifft "
                   "den Vorjahresvergleich (C-02) und die Jahresreihe (A-01).")
    fr = s["screen"]["forward_returns"]
    a, b = fr["nur EDGAR"]["60"], fr["nur SF1"]["60"]
    if a["n"] and b["n"]:
        better = "„nur EDGAR“" if (a["mean"] or 0) > (b["mean"] or 0) else "„nur SF1“"
        out.append(f"Folge-Rendite 60 Tage: nur EDGAR Ø {a['mean']:+.1f} % (n={a['n']:,}), nur SF1 Ø {b['mean']:+.1f} % "
                   f"(n={b['n']:,}) – {better} wählt die besseren Aktien.")
    return out


def _table(header: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def render(s: dict, winners: list[dict]) -> str:
    m = s["meta"]
    L = ["# Abgleich Fundamentaldaten SEC EDGAR vs. Sharadar SF1 (C15)", "",
         f"Stand {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC · Screens {m['start']} – {m['end']} "
         f"({m['screen_dates']} Screen-Tage) · Quartale {m['quarters_from']} – {m['quarters_to']} · "
         f"{m['symbols']:,} Aktien (in beiden Quellen) · Universumsfilter {'an' if m['universe_filter'] else 'aus'} · "
         f"Laufzeit {m['seconds']:.0f} s, Speicher-Spitze {m['peak_rss_mb']:.0f} MB.", "",
         f"Aktien fehlgeschlagen (Ausnahme, übersprungen): {m.get('symbols_failed', 0):,} · ohne EDGAR-Daten: "
         f"{m.get('edgar_missing', 0):,} · EDGAR neu von der SEC geladen (nicht im eingefrorenen Cache): "
         f"{m.get('edgar_fetched', 0):,} · delistet laut Sharadar: {m.get('delisted', 0):,}.", "",
         "Lizenz: nur Zusammenfassungen, keine SF1-Einzelwerte. EDGAR-Werte (öffentliche SEC-Daten) nur in der "
         "Gewinner-Probe. Übereinstimmend = |Δ| ≤ 1 % relativ oder bei EPS ≤ 0,01 $.", "",
         "## 1. Quartalsebene", "",
         "Verglichen wird **Erstmeldung gegen Erstmeldung**: SF1 = Wert beim ersten `datekey` des Quartals (aus "
         "`sf1_to_frame`, wie die Pipeline ihn damals sah), EDGAR = Wert beim ersten Einreichungsdatum. Spätere "
         "Änderungen beider Quellen werden getrennt gezählt. Datum = SF1 erstes `datekey` − EDGAR erstes "
         "Einreichungsdatum.", ""]
    for metric, title in (("eps_diluted", "EPS diluted"), ("revenue", "Umsatz")):
        q = s["quarters"][metric]
        rows = []
        for kind, label in (("quarter", "echte Quartale"), ("q4_derived", "EDGAR-abgeleitete Q4")):
            b = q[kind]
            tot = b["match"] + b["deviation"] + b["edgar_only"] + b["sf1_only"]
            both = b["match"] + b["deviation"]
            dd = b["date_diff"]
            rows.append([label, f"{tot:,}", _pct(b["match"], tot), _pct(b["deviation"], tot),
                         _pct(b["edgar_only"], tot), _pct(b["sf1_only"], tot)]
                        + [_pct(dd[k], both) for k in DATE_BUCKETS])
        L += [f"### {title}", ""]
        L += _table(["", "Quartale", "gleich", "abweichend", "nur EDGAR", "nur SF1", "Datum = 0", "+1–5 T",
                     "+6–30 T", "> +30 T", "negativ"], rows)
        rel = {k: q["quarter"]["rel_dev"][k] + q["q4_derived"]["rel_dev"][k] for k in REL_BUCKETS}
        L += ["", "Relative Abweichung (nur abweichende): " + ", ".join(f"{k}: {v:,}" for k, v in rel.items()), ""]
        if q["causes"]:
            L += ["Ursachen (abweichend, nur EDGAR, nur SF1):", ""]
            L += _table(["Ursache", "Anzahl"], [[k, f"{v:,}"] for k, v in q["causes"].items()])
            L += [""]
        if q["edgar_changed_later"]:
            L += ["EDGAR-Endstand ≠ EDGAR-Erstmeldung (später geändert, z. B. Split-bereinigte Vergleichszahlen): "
                  + ", ".join(f"{k}: {v:,}" for k, v in q["edgar_changed_later"].items())
                  + (" · davon " + ", ".join(f"{k}: {v:,}" for k, v in q["edgar_changed_vs_sf1"].items())
                     if q["edgar_changed_vs_sf1"] else ""), ""]
        if q["sf1_changed_later"]:
            L += ["SF1 korrigiert später (SF1-Endstand ≠ SF1-Erstmeldung, z. B. weitere ARQ-Zeile): "
                  + ", ".join(f"{k}: {v:,}" for k, v in q["sf1_changed_later"].items()), ""]
    L += [f"SF1 ARQ mit mehreren Zeilen für dasselbe Quartal: {s['quarters']['sf1_multi_row_quarters']:,} "
          f"(davon mit unterschiedlichen Werten {s['quarters']['sf1_multi_row_values_differ']:,}). "
          "`sf1_to_frame` übernimmt alle Zeilen; `_pick_per_period` nimmt je Stichtag den zuletzt eingereichten Wert "
          "(datekey ≤ Stichtag), bekannt ab dem ersten datekey – wie bei EDGAR-Restatements.", ""]

    sc = s["screen"]
    L += ["## 2. Screen-Ebene", "",
          f"{sc['rows']:,} Paare Screen-Tag × Aktie ({sc['symbols_screened']:,} Aktien im Universum). "
          "C = C-02 erfüllt; A = A-01 und A-05 erfüllt; C/A = alle drei (MUST-Regeln).", ""]
    rows = []
    for k in CA_CHECKS + ("C", "A", "CA"):
        c = sc["checks"][k]
        n = c.get("same", 0) + c.get("different", 0)
        rows.append([k if k != "CA" else "C/A", _pct(c.get("same", 0), n), f"{c.get('different', 0):,}"])
    L += _table(["Prüfung", "gleiches Ergebnis", "verschieden"], rows) + [""]
    names = {"pass": "bestanden", "fail": "nicht bestanden", "missing": "fehlt"}
    for k, title in (("CA", "C/A"), ("C", "C"), ("A", "A")):
        ct = sc[f"crosstab_{k}"]
        L += [f"Kreuztabelle {title} (Zeilen EDGAR, Spalten SF1):", ""]
        L += _table(["EDGAR \\ SF1"] + [names[b] for b in names],
                    [[names[a]] + [f"{ct[a][b]:,}" for b in names] for a in names]) + [""]
    for k in CA_CHECKS:
        r = sc["reasons"][k]
        if r:
            tot = sum(r.values())
            L += [f"Gründe für unterschiedliches {k}:", ""]
            L += _table(["Grund", "Anzahl", "Anteil"], [[x, f"{n:,}", _pct(n, tot)] for x, n in r.items()]) + [""]
    L += ["Folge-Renditen (Sharadar-Kurse, ab Schlusskurs des Screen-Tags, %) der Gruppen nach C/A:", ""]
    rows = []
    for g, hs in sc["forward_returns"].items():
        rows.append([g] + [f"{v['mean']:+.1f} / {v['median']:+.1f} / {v['n']:,}" if v["n"] else "– / – / 0"
                           for v in hs.values()])
    L += _table(["Gruppe"] + [f"{h} Tage (Ø / Median / n)" for h in HORIZONS], rows) + [""]
    dl, bd = sc["forward_delisted_last_price"], sc["forward_beyond_data_end"]
    L += ["Delistete Aktien: Fenster über ihr Kursende hinaus mit dem letzten Kurs bewertet ("
          + ", ".join(f"{h} T: {dl[str(h)]:,}" for h in HORIZONS) + "); Fenster über das Datenende hinaus "
          "weggelassen (" + ", ".join(f"{h} T: {bd[str(h)]:,}" for h in HORIZONS) + ").", ""]

    w = s["winners"]
    L += ["## 3. Gewinner-Probe", ""]
    if not w["trades"]:
        L += ["Keine Trades angegeben (`--trades`).", ""]
    else:
        L += [f"{w['trades']} Trades mit dem größten Gewinn, je Kaufdatum und 5 Handelstage davor ({w['rows']} Zeilen). "
              "EDGAR-Werte des letzten bekannten Quartals (öffentlich); für SF1 nur Merkmale gegenüber EDGAR.", "",
              "SF1 scheitert an: " + (", ".join(f"{k} {v}×" for k, v in sorted(w["sf1_fails"].items())) or "–")
              + " · EDGAR/SF1 C/A: " + ", ".join(f"{k} {v}×" for k, v in sorted(w["edgar_vs_sf1_CA"].items())), ""]
        if winners:
            header = list(winners[0].keys())
            L += _table(header, [[r[h] for h in header] for r in winners]) + [""]
    L += ["## 4. Bewertung (automatisch)", ""] + [f"- {x}" for x in s["assessment"]] + [""]
    return "\n".join(L)


# ------------------------------------------------------------------ Server-Einstieg

def _make_edgar():
    from canslim.pipeline.runs import make_fundamentals

    f = make_fundamentals(frozen=True)
    if f is None:
        raise SystemExit("Kein SEC_USER_AGENT – EDGAR-Fundamentaldaten nicht verfügbar.")
    return f


def _weekdays(spec: str) -> set[int]:
    out = set()
    for part in str(spec).lower().replace(" ", "").split(","):
        if part not in WEEKDAYS:
            raise SystemExit(f"Unbekannter Wochentag '{part}' (erlaubt: {', '.join(WEEKDAYS)})")
        out.add(WEEKDAYS[part])
    return out


def compare_fundamentals(start: str = "2017-03-14", end: str = "2025-10-31", screen_days: str = "tue,thu",
                         symbols: list[str] | None = None, max_symbols: int | None = None,
                         trades_path: str | None = None, universe_filter: bool = True,
                         report_path: Path | None = None) -> Path:
    """EDGAR (eingefrorener Cache wie im Backtest) gegen SF1 aus data/sharadar_cache/fundamentals.parquet.
    Schreibt data/runs/sharadar_fundcheck.report.md und .summary.json; gibt den Berichtspfad zurück."""
    from canslim.data import sharadar_cache as sc
    from canslim.pipeline.fundamentals_source import SharadarFundamentals

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    bars_dir = sc.cache_dir() / "bars"
    if not (bars_dir / "SPY.parquet").exists():
        raise SystemExit(sc.missing_cache_message())
    fpath = sc.fundamentals_path()
    if not fpath.exists():
        raise SystemExit(f"{fpath} fehlt – erst '{sc.BUILD_HINT}'.")
    wd = _weekdays(screen_days)
    trading_days = pd.read_parquet(bars_dir / "SPY.parquet", columns=["close"]).index
    dates = [d for d in trading_days if start_ts <= d <= end_ts and d.day_of_week in wd]
    sf1 = SharadarFundamentals(fpath)
    edgar = _make_edgar()
    idx = set(config.P("implementation", "market", "index_symbols", default=["SPY", "QQQ", "DIA"]))
    cand = sorted(set(sf1._rows) & set(symbols)) if symbols else sorted(sf1._rows)
    cand = [s for s in cand if s not in idx and edgar.has_symbol(s) and (bars_dir / f"{s}.parquet").exists()]
    cand = sample_symbols(cand, max_symbols)
    log.info("Abgleich EDGAR/SF1: %d Aktien, %d Screen-Tage", len(cand), len(dates))
    trades = pd.read_parquet(trades_path) if trades_path else None

    def bars_fn(sym):
        f = bars_dir / f"{sym}.parquet"
        return pd.read_parquet(f) if f.exists() else None

    text, summary = run_compare(edgar, sf1, cand, dates, bars_fn, start=start_ts, end=end_ts,
                                quarters_from=start_ts - pd.DateOffset(years=2), quarters_to=end_ts, trades=trades,
                                sic=sc.load_sic_map(), exchanges=sc.load_exchanges(), trading_days=trading_days,
                                universe_filter=universe_filter, delisted=sc.load_delisted())
    summary["meta"].update({"screen_days": screen_days, "max_symbols": max_symbols,
                            "trades": Path(trades_path).name if trades_path else None})
    report_path = Path(report_path or config.data_dir() / "runs" / f"{REPORT_NAME}.report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    report_path.with_name(f"{REPORT_NAME}.summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return report_path

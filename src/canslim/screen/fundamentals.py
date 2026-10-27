"""Stufe 2 – C und A aus Quartals-/Jahreswerten (Regelwerk §4.1, §4.2).

Eingabe sind bereits point-in-time gefilterte Serien (siehe data/edgar.py). Jede Prüfung
liefert True/False oder None (= Daten fehlen; zählt im Ranking nicht als Fehlschlag, wird
aber angezeigt).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from canslim.config import P


def yoy_growth(q: pd.Series) -> pd.Series:
    """Wachstum gegenüber dem GLEICHEN Quartal des Vorjahres (C-01), in %.

    Sucht pro Quartal den Wert mit Periodenende ~1 Jahr früher (±25 Tage). Vorjahreswert <= 0:
    Wachstum nicht sinnvoll definiert -> NaN (Turnaround, separat behandeln).
    """
    q = q.dropna().sort_index()
    if not q.index.is_unique or not isinstance(q.index, pd.DatetimeIndex):
        return _yoy_growth_loop(q)
    # Vorjahresquartal per Binärsuche statt je Quartal die ganze Reihe zu filtern (gleiches Ergebnis)
    idx, vals = q.index.to_numpy(), q.to_numpy(dtype=float)
    left = np.searchsorted(idx, idx - np.timedelta64(390, "D"), side="left")
    right = np.searchsorted(idx, idx - np.timedelta64(340, "D"), side="right")
    out = {}
    for i, end in enumerate(q.index):
        if right[i] <= left[i]:
            continue
        prev = vals[right[i] - 1]                       # = cand.iloc[-1]
        out[end] = np.nan if prev <= 0 else (vals[i] / prev - 1) * 100
    return pd.Series(out, dtype=float)


def _yoy_growth_loop(q: pd.Series) -> pd.Series:
    """Ursprüngliche Schleife (Referenz für den Test, Fallback bei doppelten Quartalsenden); q bereits sortiert."""
    out = {}
    for end, val in q.items():
        target = end - pd.Timedelta(days=365)
        cand = q[(q.index >= target - pd.Timedelta(days=25)) & (q.index <= target + pd.Timedelta(days=25))]
        if cand.empty:
            continue
        prev = cand.iloc[-1]
        out[end] = np.nan if prev <= 0 else (val / prev - 1) * 100
    return pd.Series(out, dtype=float)


def year_ago_value(q: pd.Series, end: pd.Timestamp) -> float | None:
    """Wert des gleichen Quartals im Vorjahr (Periodenende ~1 Jahr früher, ±25 Tage)."""
    target = end - pd.Timedelta(days=365)
    cand = q[(q.index >= target - pd.Timedelta(days=25)) & (q.index <= target + pd.Timedelta(days=25))]
    return float(cand.iloc[-1]) if len(cand) else None


def _growth_or_turnaround(cur: float | None, prev: float | None, min_pct: float) -> bool | None:
    """Wachstum ggü. Vorjahr erfüllt? Verlust -> Gewinn zählt als erfüllt (Turnaround), Verlust heute nie."""
    if cur is None or prev is None or pd.isna(cur) or pd.isna(prev):
        return None
    if cur <= 0:
        return False
    if prev <= 0:
        return True
    return bool((cur / prev - 1) * 100 >= min_pct)          # bool(): numpy.bool_ ist nicht "is True"


def ttm(q: pd.Series) -> pd.Series:
    """Trailing 12 Monate: Summe von 4 aufeinanderfolgenden Quartalen."""
    q = q.dropna().sort_index()
    return q.rolling(4, min_periods=4).sum().dropna()


def a01_paths(eps_y: pd.Series, eps_q: pd.Series, rev_q: pd.Series) -> tuple[bool | None, str | None]:
    """A-01 mit den Ausnahmen aus dem Buch (Regelwerk §4.2):
    rising         EPS in jedem der letzten 3 Jahre gestiegen (A-01)
    one_down_year  1 Minusjahr in 5, wenn das Folgejahr ein neues Rekord-EPS bringt (A-04)
    turnaround     Jahreswachstum >= 5–10 % UND 2 Quartale scharfe Erholung UND TTM-EPS am/nahe Rekord (A-09)
    ipo            < 4 Geschäftsjahre: große EPS- und Umsatzanstiege in den letzten Quartalen (A-10)
    Rückgabe (erfüllt, Weg); (None, None) = nicht prüfbar."""
    A = P("canslim_params", "A_annual", default={})
    F = P("implementation", "fundamentals", default={}) or {}
    years = A.get("years_required", 3)
    y = eps_y.dropna().sort_index() if eps_y is not None else pd.Series(dtype=float)
    q = eps_q.dropna().sort_index() if eps_q is not None else pd.Series(dtype=float)
    r = rev_q.dropna().sort_index() if rev_q is not None else pd.Series(dtype=float)

    if len(y) >= years + 1 and bool((y.iloc[-(years + 1):].diff().iloc[1:] > 0).all()):
        return True, "rising"
    if not F.get("a01_exceptions", True):                     # Schalter für Vergleichs-Backtests
        return (False, None) if len(y) >= years + 1 else (None, None)
    if A.get("allow_one_down_year_in_5", True) and len(y) >= 5:                       # A-04
        last5 = y.iloc[-5:].values
        downs = [i for i in range(1, 5) if last5[i] <= last5[i - 1]]
        if len(downs) == 1 and downs[0] < 4 and last5[downs[0] + 1] > max(last5[: downs[0] + 1]) \
                and last5[-1] >= max(last5):
            return True, "one_down_year"
    ta = A.get("turnaround", {}) or {}
    if len(y) >= 2 and len(q) >= 6:                                                   # A-09
        min_annual = max(ta.get("annual_eps_growth_min_pct", [5, 10]))
        annual_ok = y.iloc[-2] > 0 and (y.iloc[-1] / y.iloc[-2] - 1) * 100 >= min_annual
        n = int(ta.get("sharp_recovery_quarters", 2))
        rec = [_growth_or_turnaround(q.iloc[-k], year_ago_value(q, q.index[-k]),
                                     F.get("turnaround_recovery_min_pct", 25)) for k in range(1, n + 1)]
        t = ttm(q)
        near_high = len(t) >= 2 and t.iloc[-1] >= t.max() * (1 - F.get("ttm_near_high_pct", 5) / 100) and t.iloc[-1] > 0
        if annual_ok and all(x is True for x in rec) and near_high:
            return True, "turnaround"
    if len(y) < years + 1:                                                             # A-10
        k = int(F.get("ipo_quarters", 4))
        mg = F.get("ipo_min_growth_pct", 25)
        if len(q) >= k and not (q.iloc[-k:] > 0).all():
            return False, None                          # "1–2 Gewinnquartale reichen nicht": jedes Quartal mit Gewinn
        if len(q) >= k and len(r) >= k:
            eps_ok = [_growth_or_turnaround(q.iloc[-i], year_ago_value(q, q.index[-i]), mg) for i in range(1, k + 1)]
            rev_ok = [_growth_or_turnaround(r.iloc[-i], year_ago_value(r, r.index[-i]), mg) for i in range(1, k + 1)]
            if all(x is True for x in eps_ok) and all(x is True for x in rev_ok):
                return True, "ipo"
            if any(x is None for x in eps_ok + rev_ok):
                return None, None
            return False, None
        return None, None
    return False, None


def consecutive_acceleration(growth: pd.Series) -> int:
    """Anzahl der letzten Quartale in Folge, in denen die YoY-Rate gestiegen ist."""
    g = growth.dropna().values
    n = 0
    for i in range(len(g) - 1, 0, -1):
        if g[i] > g[i - 1]:
            n += 1
        else:
            break
    return n


def deceleration_warning(growth: pd.Series, frac: float = 0.667, quarters: int = 2) -> bool:
    """C-11: zwei Quartale in Folge mit Rückgang um ~2/3 ggü. der vorherigen Rate."""
    g = growth.dropna()
    if len(g) < quarters + 1:
        return False
    ref = g.iloc[-(quarters + 1)]
    if ref <= 0:
        return False
    return all(x <= ref * (1 - frac) for x in g.iloc[-quarters:])


@dataclass
class FundamentalResult:
    checks: dict[str, bool | None] = field(default_factory=dict)
    metrics: dict[str, float | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def evaluate_fundamentals(eps_q: pd.Series, rev_q: pd.Series, eps_y: pd.Series,
                          net_income_ttm: float | None = None, equity: float | None = None,
                          bull_market: bool = True, pretax_ttm: float | None = None,
                          revenue_ttm: float | None = None) -> FundamentalResult:
    """eps_q/rev_q: Quartalswerte (index=Quartalsende), eps_y: Jahres-EPS (index=GJ-Ende).
    pretax_ttm/revenue_ttm: für die Ausnahme zu A-05 (niedriger ROE, aber starke Vorsteuermarge)."""
    C = P("canslim_params", "C_current_quarter", default={})
    A = P("canslim_params", "A_annual", default={})
    r = FundamentalResult()

    # ---------------- C
    eps_g = yoy_growth(eps_q) if eps_q is not None and len(eps_q) else pd.Series(dtype=float)
    rev_g = yoy_growth(rev_q) if rev_q is not None and len(rev_q) else pd.Series(dtype=float)
    q_clean = eps_q.dropna().sort_index() if eps_q is not None else pd.Series(dtype=float)
    # Wachstum genau des LETZTEN Quartals (yoy_growth lässt Quartale ohne Vorjahreswert aus -> sonst stünde
    # hier unbemerkt ein älteres Quartal)
    last_eps_g = eps_g.get(q_clean.index[-1]) if len(q_clean) else None
    r.metrics.update({
        "eps_q_growth_last": last_eps_g,
        "eps_q_growth_prev": eps_g.iloc[-2] if len(eps_g) > 1 else None,
        "sales_q_growth_last": rev_g.iloc[-1] if len(rev_g) else None,
        "eps_accel_quarters": consecutive_acceleration(eps_g) if len(eps_g) else None,
        "sales_accel_quarters": consecutive_acceleration(rev_g) if len(rev_g) else None,
    })
    F = P("implementation", "fundamentals", default={}) or {}
    if (last_eps_g is None or pd.isna(last_eps_g)) and not F.get("c02_turnaround", True):
        r.checks["C-02"] = None                                # Schalter: altes Verhalten (Vergleichs-Backtests)
        r.notes.append("Q-EPS-Wachstum nicht berechenbar (fehlend oder Vorjahr <= 0)")
    elif last_eps_g is None or pd.isna(last_eps_g):
        # F3: Vorjahresquartal mit Verlust -> Turnaround (heute Gewinn) bzw. weiterhin Verlust (nie "stark")
        cur = float(q_clean.iloc[-1]) if len(q_clean) else None
        prev = year_ago_value(q_clean, q_clean.index[-1]) if len(q_clean) else None
        r.checks["C-02"] = _growth_or_turnaround(cur, prev, C.get("eps_yoy_min_pct_alt", 20))
        if r.checks["C-02"] is None:
            r.notes.append("Q-EPS-Wachstum nicht berechenbar (kein Vorjahresquartal)")
        elif r.checks["C-02"]:
            r.metrics["eps_q_turnaround"] = True
            r.notes.append("C-02: Verlust im Vorjahresquartal, jetzt Gewinn (Turnaround)")
        else:
            r.notes.append("C-02: Verlust im letzten Quartal")
    else:
        r.checks["C-02"] = last_eps_g >= C.get("eps_yoy_min_pct_alt", 20)
        r.checks["C-02+"] = last_eps_g >= C.get("eps_yoy_preferred_min_pct", 25)
        if bull_market:
            r.checks["C-02bull"] = last_eps_g >= C.get("eps_yoy_bull_market_range_pct", [40])[0]
    if len(eps_g) >= 2:
        r.checks["C-03"] = bool((eps_g.iloc[-2:] >= C.get("eps_yoy_preferred_min_pct", 25)).all())
    r.checks["C-06"] = None if not len(eps_g) else bool(
        consecutive_acceleration(eps_g.iloc[-C.get("acceleration_lookback_quarters", 10):]) >= 1)
    if len(rev_g):
        r.checks["C-07"] = bool(rev_g.iloc[-1] >= C.get("sales_yoy_min_pct", 25)
                                or consecutive_acceleration(rev_g) >= C.get("sales_accel_quarters", 3))
    else:
        r.checks["C-07"] = None
    r.checks["C-11_decel_warning"] = deceleration_warning(eps_g) if len(eps_g) else None

    # ---------------- A
    y = eps_y.dropna().sort_index() if eps_y is not None else pd.Series(dtype=float)
    years = A.get("years_required", 3)
    if len(y) >= years + 1:
        last = y.iloc[-(years + 1):]
        growth = (last / last.shift(1) - 1).iloc[1:] * 100
        growth[last.shift(1).iloc[1:] <= 0] = np.nan
        r.metrics["eps_annual_growth"] = [round(x, 1) if pd.notna(x) else None for x in growth]
        r.checks["A-02"] = bool(growth.notna().all() and (growth >= A.get("eps_growth_each_year_min_pct", 25)).all())
    else:
        r.checks["A-02"] = None
        r.notes.append(f"weniger als {years + 1} Geschäftsjahre EPS verfügbar")
    # F1: A-01 mit den Buch-Ausnahmen A-04 (1 Minusjahr), A-09 (Turnaround), A-10 (junge Firma/IPO)
    r.checks["A-01"], path = a01_paths(eps_y, eps_q, rev_q)
    r.metrics["a01_path"] = path

    # F2: A-05 ROE; negatives Eigenkapital (meist Aktienrückkäufe) bei Gewinn = ROE nicht aussagekräftig,
    # zu niedriger ROE wird durch eine starke Vorsteuermarge ausgeglichen (Buch S.162)
    a05_path = None
    alt = F.get("a05_exceptions", True)                        # Schalter für Vergleichs-Backtests
    if alt and net_income_ttm is not None and equity is not None and equity <= 0:
        r.checks["A-05"] = bool(net_income_ttm > 0 and F.get("negative_equity_counts_as_roe_pass", True))
        a05_path = "negative_equity" if r.checks["A-05"] else None
        r.notes.append("negatives Eigenkapital: ROE nicht aussagekräftig")
    elif net_income_ttm is not None and equity:
        roe = net_income_ttm / equity * 100
        r.metrics["roe_pct"] = round(roe, 1)
        r.checks["A-05"] = roe >= A.get("roe_min_pct", 17)
        a05_path = "roe" if r.checks["A-05"] else None
    else:
        r.checks["A-05"] = None
    if alt and pretax_ttm is not None and revenue_ttm:
        margin = pretax_ttm / revenue_ttm * 100
        r.metrics["pretax_margin_pct"] = round(margin, 1)
        if r.checks["A-05"] is not True and margin >= F.get("roe_alt_pretax_margin_min_pct", 20):
            r.checks["A-05"], a05_path = True, "pretax_margin"
    r.metrics["a05_path"] = a05_path
    r.checks = {k: (None if v is None else bool(v)) for k, v in r.checks.items()}  # numpy.bool_ -> bool
    return r

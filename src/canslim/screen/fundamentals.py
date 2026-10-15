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
    out = {}
    for end, val in q.items():
        target = end - pd.Timedelta(days=365)
        cand = q[(q.index >= target - pd.Timedelta(days=25)) & (q.index <= target + pd.Timedelta(days=25))]
        if cand.empty:
            continue
        prev = cand.iloc[-1]
        out[end] = np.nan if prev <= 0 else (val / prev - 1) * 100
    return pd.Series(out, dtype=float)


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
                          bull_market: bool = True) -> FundamentalResult:
    """eps_q/rev_q: Quartalswerte (index=Quartalsende), eps_y: Jahres-EPS (index=GJ-Ende)."""
    C = P("canslim_params", "C_current_quarter", default={})
    A = P("canslim_params", "A_annual", default={})
    r = FundamentalResult()

    # ---------------- C
    eps_g = yoy_growth(eps_q) if eps_q is not None and len(eps_q) else pd.Series(dtype=float)
    rev_g = yoy_growth(rev_q) if rev_q is not None and len(rev_q) else pd.Series(dtype=float)
    last_eps_g = eps_g.iloc[-1] if len(eps_g) else None
    r.metrics.update({
        "eps_q_growth_last": last_eps_g,
        "eps_q_growth_prev": eps_g.iloc[-2] if len(eps_g) > 1 else None,
        "sales_q_growth_last": rev_g.iloc[-1] if len(rev_g) else None,
        "eps_accel_quarters": consecutive_acceleration(eps_g) if len(eps_g) else None,
        "sales_accel_quarters": consecutive_acceleration(rev_g) if len(rev_g) else None,
    })
    if last_eps_g is None or pd.isna(last_eps_g):
        r.checks["C-02"] = None
        r.notes.append("Q-EPS-Wachstum nicht berechenbar (fehlend oder Vorjahr <= 0)")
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
        r.checks["A-01"] = bool((last.diff().iloc[1:] > 0).all())
        r.checks["A-02"] = bool(growth.notna().all() and (growth >= A.get("eps_growth_each_year_min_pct", 25)).all())
    else:
        r.checks["A-01"] = r.checks["A-02"] = None
        r.notes.append(f"weniger als {years + 1} Geschäftsjahre EPS verfügbar")

    if net_income_ttm is not None and equity:
        roe = net_income_ttm / equity * 100
        r.metrics["roe_pct"] = round(roe, 1)
        r.checks["A-05"] = roe >= A.get("roe_min_pct", 17)
    else:
        r.checks["A-05"] = None
    r.checks = {k: (None if v is None else bool(v)) for k, v in r.checks.items()}  # numpy.bool_ -> bool
    return r

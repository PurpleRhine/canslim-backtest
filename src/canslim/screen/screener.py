"""Führt Stufe 1-5 für einen Stichtag aus (ohne Claude). Wird von Live-Pipeline UND Backtest genutzt,
damit beide exakt dieselbe Logik verwenden.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from canslim.config import P
from canslim.screen import bases as B
from canslim.screen.fundamentals import FundamentalResult, evaluate_fundamentals
from canslim.screen.groups import GroupTable, group_checks
from canslim.screen.ranking import is_buy_candidate, rank
from canslim.screen.technicals import WEEK_COLS, week_label, weekly, weekly_upto
from canslim.screen.universe import universe_filter, universe_mask

log = logging.getLogger(__name__)

# Signatur: (symbol, as_of) -> FundamentalResult | None   (point-in-time!)
FundamentalsFn = Callable[[str, pd.Timestamp], FundamentalResult | None]


def base_window(ind: pd.DataFrame) -> pd.DataFrame:
    """Tagesdaten, die bases.detect_base höchstens nutzt: Lookback (65 Wochen) + 26 Wochen vor dem Base-Hoch
    (B-01) + 10 Wochen für die 10-Wochen-Linie, mit Reserve; die angeschnittene erste Woche fällt weg."""
    weeks = int(P("implementation", "bases", "lookback_weeks", default=65)) + 27 + 12 + 6
    cut = ind.index[-1] - pd.Timedelta(weeks=weeks)
    if ind.index[0] >= cut:
        return ind
    start = cut + pd.Timedelta(days=(4 - cut.weekday()) % 7 + 1)          # Montag nach dem ersten Freitag
    return ind.loc[start:]


class Prepared:
    """Einmal vorberechnet für viele Stichtage (Backtest): Universumsfilter je Tag, Schlusskurse, Wochenbalken der
    ganzen Historie. Screen und Gruppen-Tabelle liefern damit dieselben Ergebnisse wie ohne, müssen aber nicht je
    Stichtag jede Aktie ausschneiden, filtern und in Wochen umrechnen."""

    def __init__(self, indicators: dict[str, pd.DataFrame], exchanges: dict[str, str] | None = None):
        exchanges = exchanges or {}
        self.indicators = indicators
        self.dates = {s: i.index.to_numpy() for s, i in indicators.items()}
        self.universe = {s: universe_mask(i, exchanges.get(s)) for s, i in indicators.items()}
        self.close = {s: i["close"].to_numpy() for s, i in indicators.items()}
        self._weekly: dict[str, pd.DataFrame] = {}

    def pos(self, symbol: str, as_of: pd.Timestamp) -> int:
        """Zeile des letzten Handelstags <= as_of (-1: keiner)."""
        return int(np.searchsorted(self.dates[symbol], np.datetime64(as_of), side="right")) - 1

    @staticmethod
    def cutoff(as_of: pd.Timestamp) -> np.datetime64:
        """Ältester noch aktueller Kurstag: höchstens 5 Tage vor dem Stichtag (sonst z. B. delistet) – wie im Screen."""
        return np.datetime64(as_of - pd.Timedelta(days=5))

    def recent(self, symbol: str, p: int, cutoff: np.datetime64) -> bool:
        return p >= 0 and self.dates[symbol][p] >= cutoff

    def _wk(self, symbol: str) -> pd.DataFrame:
        wf = self._weekly.get(symbol)
        if wf is None:
            wf = self._weekly[symbol] = weekly(self.indicators[symbol][WEEK_COLS])
        return wf

    def weekly_done(self, symbol: str, as_of: pd.Timestamp) -> pd.DataFrame:
        """Abgeschlossene Wochen vor der Woche von as_of (Ausschnitt, keine Kopie) – für bases.detect_base_done."""
        wf = self._wk(symbol)
        k = int(wf.index.searchsorted(week_label(as_of), side="left"))
        return wf.iloc[:k]

    def weekly_upto(self, symbol: str, daily_upto: pd.DataFrame) -> pd.DataFrame:
        """= weekly(daily_upto), aus den einmal gerechneten Wochen der ganzen Historie (technicals.weekly_upto)."""
        if symbol not in self.indicators:
            return weekly(daily_upto[WEEK_COLS])
        return weekly_upto(self._wk(symbol), daily_upto)


def screen_universe(as_of: pd.Timestamp, indicators: dict[str, pd.DataFrame], rs: pd.DataFrame,
                    market_state: str, fundamentals_fn: FundamentalsFn | None = None,
                    rs_lines: dict[str, pd.DataFrame] | None = None,
                    exchanges: dict[str, str] | None = None,
                    allow_missing_must: bool | None = None,
                    groups: GroupTable | None = None, prepared: Prepared | None = None) -> pd.DataFrame:
    """indicators: je Symbol Indikator-DataFrame (technicals.add_indicators), ungeschnitten.
    rs: RS-Ratings (Datum x Symbol). Es wird strikt nur auf Daten <= as_of zugegriffen.
    exchanges: Symbol -> Börse (für den NYSE-Mindestpreis); fehlt sie, gilt der Nasdaq-Wert.
    groups: Industriegruppen zum Stichtag (groups.group_table); None -> G-Regeln nicht geprüft.
    allow_missing_must: None -> config implementation.ranking.allow_missing_must.
    prepared: vorberechnete Daten (Backtest) – gleiches Ergebnis, schneller."""
    L = P("canslim_params", "L_leader", default={})
    if allow_missing_must is None:
        allow_missing_must = bool(P("implementation", "ranking", "allow_missing_must", default=False))
    exchanges = exchanges or {}
    rows = []
    rs_row = rs.loc[:as_of]
    # als dict: Nachschlagen je Aktie viel schneller als Series.get (gleiche Werte, NaN bleibt NaN)
    last_rs = rs_row.iloc[-1] if len(rs_row) else pd.Series(dtype=float)
    rs_today = dict(zip(last_rs.index, last_rs.to_numpy()))       # numpy-Werte behalten (Spaltentyp wie zuvor)
    bull = market_state != "correction"

    rs_min = L.get("rs_rating_min", 80)
    cutoff = Prepared.cutoff(as_of)

    def one(sym: str, ind_full: pd.DataFrame) -> dict | None:
        # L-01 ist ein harter Filter und kostet nur einen Nachschlag: zuerst prüfen (die meisten Aktien scheitern hier;
        # jeder andere Ausschluss liefert ebenfalls None, das Ergebnis ist also dasselbe)
        rs_val = rs_today.get(sym)
        if pd.notna(rs_val) and rs_val < rs_min:
            return None
        if prepared is not None and sym in prepared.dates:
            p = prepared.pos(sym, as_of)
            if not prepared.recent(sym, p, cutoff) or not prepared.universe[sym][p]:
                return None
            ind = ind_full.iloc[: p + 1]
            last = {c: ind_full[c].to_numpy()[p] for c in ("close", "pct_off_high", "vol_pct_vs_avg")}
        else:
            ind = ind_full.loc[:as_of]
            if len(ind) == 0 or ind.index[-1] < as_of - pd.Timedelta(days=5):
                return None  # kein aktueller Kurs (z. B. delistet)
            if not universe_filter(ind, exchanges.get(sym))["pass"]:
                return None
            last = ind.iloc[-1]
        checks: dict[str, bool | None] = {"U-universe": True}

        # --- L (billig, deshalb vor den Fundamentaldaten)
        checks["L-01"] = None if pd.isna(rs_val) else bool(rs_val >= rs_min)
        checks["L-01bull"] = None if pd.isna(rs_val) else bool(rs_val >= L.get("rs_rating_bull_market_min", 85))
        if rs_lines and sym in rs_lines:
            rl = rs_lines[sym]
            if prepared is not None and sym in prepared.dates and len(rl) == len(ind_full):   # gleiche Tage
                checks["L-05_rs_line_high"] = bool(rl["rs_line_new_high"].to_numpy()[p])
            else:
                rl = rl.loc[:as_of]
                checks["L-05_rs_line_high"] = bool(rl["rs_line_new_high"].iloc[-1]) if len(rl) else None
        checks["N-02_near_high"] = bool(last["pct_off_high"] >= -15) if pd.notna(last["pct_off_high"]) else None

        # --- G (Industriegruppe: Rang und Bestätigung durch andere starke Gruppenmitglieder)
        g_checks, g_info = group_checks(sym, groups, rs_today)
        checks.update(g_checks)

        # --- C / A
        fres = fundamentals_fn(sym, as_of) if fundamentals_fn else None
        if fres is not None:
            checks.update(fres.checks)
        else:
            for k in ("C-02", "A-01", "A-05"):
                checks.setdefault(k, None)

        # --- Base (nur das Fenster, das detect_base braucht: schneller bei langer Historie, gleiches Ergebnis)
        if prepared is not None and sym in prepared.dates:
            base = B.detect_base_done(prepared.weekly_done(sym, as_of))
        else:
            base = B.detect_base(weekly(base_window(ind)[WEEK_COLS]))
        checks.update({k: v for k, v in base.checks.items()})
        if not base.found:
            checks["B-02"] = False  # keine fertige Base (z. B. Kurs macht noch neue Tiefs) -> kein Tier A/B
        checks["B-05_tight"] = (base.tight_weeks or 0) >= 2 if base.found else None
        checks["B-06_dry_up"] = base.dry_up if base.found else None
        checks = {k: (None if v is None else bool(v)) for k, v in checks.items()}
        timing, dist = B.timing_state(float(last["close"]), base)
        rr = rank(checks, allow_missing_must=allow_missing_must)
        return {
            "symbol": sym, "date": as_of, "close": float(last["close"]), "rs_rating": rs_val,
            "pct_off_high": round(float(last["pct_off_high"]), 1) if pd.notna(last["pct_off_high"]) else None,
            "vol_pct_vs_avg": round(float(last["vol_pct_vs_avg"]), 0) if pd.notna(last["vol_pct_vs_avg"]) else None,
            "base_type": base.base_type, "base_weeks": base.weeks, "base_depth_pct": base.depth_pct,
            "pivot": base.pivot, "pct_from_pivot": dist, "timing": timing,
            "breakout_today": B.breakout_signal(ind, base.pivot) if base.found else False,
            "buy_zone_days_ago": B.buy_zone_signal(ind, base.pivot) if base.found else None,
            "tier": rr.tier, "score": rr.score, "incomplete": rr.incomplete,
            "must_failed": rr.must_failed, "must_missing": rr.must_missing,
            "should_passed": rr.should_passed, "should_failed": rr.should_failed,
            "warnings": rr.warnings,
            "buy_candidate": is_buy_candidate(rr.tier, timing, market_state),
            "group": g_info.get("group"), "group_name": g_info.get("group_name"),
            "group_rank": g_info.get("group_rank"), "group_count": g_info.get("group_count"),
            "group_perf_6m": g_info.get("group_perf_6m"), "group_confirmed_by": g_info.get("group_confirmed_by"),
            "fund_metrics": (fres.metrics if fres else {}),
            "checks": checks,
        }

    for sym, ind_full in indicators.items():
        try:
            row = one(sym, ind_full)
        except Exception:  # noqa: BLE001 – eine Aktie mit ungewöhnlichen Daten darf den Lauf nicht stoppen
            log.warning("Screening %s fehlgeschlagen -> übersprungen", sym, exc_info=True)
            continue
        if row is not None:
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    tier_order = {"A": 0, "B": 1, "C": 2, "-": 3}
    df["tier_order"] = df["tier"].map(tier_order)
    return df.sort_values(["buy_candidate", "tier_order", "score", "rs_rating"],
                          ascending=[False, True, False, False]).drop(columns="tier_order").reset_index(drop=True)

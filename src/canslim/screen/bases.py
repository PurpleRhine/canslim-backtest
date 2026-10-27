"""Stufe 4 – Base-Erkennung auf Wochenbalken (Regelwerk §5).

Version 0.1 – bewusst einfach und transparent:
    * Cup with Handle (inkl. Cup ohne Handle), Flat Base
    * Prüfungen: Prior Uptrend, Dauer, Tiefe, Handle-Lage/-Tiefe, Tightness, Volume Dry-up
    * Pivot = Hoch des Handles (bzw. Base-Hoch ohne Handle)
TODO (spätere Versionen): Double Bottom, Square Box, High Tight Flag, Ascending Base,
Base-on-Base, Stage-Zählung, Abgleich Korrekturtiefe vs. Index (B-08).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from canslim.config import P


@dataclass
class BaseResult:
    found: bool = False
    base_type: str | None = None          # cup_with_handle | cup_no_handle | flat_base
    start: pd.Timestamp | None = None
    weeks: int | None = None
    depth_pct: float | None = None
    peak: float | None = None
    low: float | None = None
    pivot: float | None = None
    handle_weeks: int | None = None
    handle_depth_pct: float | None = None
    prior_uptrend_pct: float | None = None
    tight_weeks: int | None = None
    dry_up: bool | None = None
    checks: dict[str, bool | None] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.found and all(v is not False for k, v in self.checks.items() if k.startswith("B-"))


def detect_base(weekly: pd.DataFrame) -> BaseResult:
    """weekly: Wochenbalken bis zum Stichtag (siehe technicals.weekly); die letzte Zeile ist die laufende Woche."""
    return detect_base_done(weekly.iloc[:-1])


def detect_base_done(done: pd.DataFrame) -> BaseResult:
    """Wie detect_base, aber nur mit den ABGESCHLOSSENEN Wochen (ohne die laufende): die Struktur hängt nur von
    ihnen ab. Der Backtest übergibt hier einen Ausschnitt der einmal gerechneten Wochen (screener.Prepared).
    Rechnet auf numpy-Arrays (etwa 10x schneller); Ergebnis bitgleich mit _detect_base_done_pandas (Test
    test_bases.py). Fehlende Werte im Fenster -> die pandas-Fassung, damit NaN genauso behandelt wird."""
    bp = P("canslim_params", "base_patterns", default={})
    cwh = bp.get("cup_with_handle", {})
    flat = bp.get("flat_base", {})
    impl = P("implementation", "bases", default={})
    lookback = impl.get("lookback_weeks", 65)
    res = BaseResult()
    n_all = len(done)
    w0 = max(0, n_all - lookback)                      # w = done.iloc[-lookback:]
    nw = n_all - w0
    if nw < 10:
        res.reasons.append("zu wenig Wochen")
        return res
    hi_all, lo_all = done["high"].to_numpy(), done["low"].to_numpy()
    W_hi, W_lo, W_cl = hi_all[w0:], lo_all[w0:], done["close"].to_numpy()[w0:]
    W_vol = done["volume"].to_numpy()[w0:]
    if np.isnan(W_hi).any() or np.isnan(W_lo).any() or np.isnan(W_cl).any() or np.isnan(W_vol).any():
        return _detect_base_done_pandas(done)

    # Base-Beginn = höchstes Hoch im Lookback, das mind. 4 Wochen zurückliegt (linke Seite)
    pk = int(np.argmax(W_hi[: nw - 3]))                # erstes Maximum wie idxmax
    peak_week = done.index[w0 + pk]
    peak = float(W_hi[pk])
    weeks = nw - pk - 1
    lw = pk + int(np.argmin(W_lo[pk:]))
    low = float(W_lo[lw])
    depth = (1 - low / peak) * 100
    res.start, res.weeks, res.peak, res.low, res.depth_pct = peak_week, weeks, peak, low, round(depth, 1)

    # Prior uptrend (B-01): Anstieg ins Base-Hoch, gemessen vom Tief der 26 Wochen davor
    p_abs = w0 + pk
    before = lo_all[max(0, p_abs - 26): p_abs]         # = done.loc[:peak_week].iloc[-27:-1]
    if len(before) >= 8 and not np.isnan(before).any():
        res.prior_uptrend_pct = round((peak / before.min() - 1) * 100, 1)
        res.checks["B-01"] = res.prior_uptrend_pct >= cwh.get("prior_uptrend_min_pct", 30)
    elif len(before) >= 8:
        return _detect_base_done_pandas(done)
    else:
        res.checks["B-01"] = None

    # Typ bestimmen
    if depth <= flat.get("max_depth_pct", 15) and weeks >= flat.get("min_weeks", 5):
        res.base_type = "flat_base"
        res.pivot = peak
        res.checks["B-02"] = True
    else:
        lo_d, hi_d = cwh.get("depth_pct", [12, 33])
        min_w, max_w = cwh.get("duration_weeks", [7, 65])
        res.checks["B-02"] = min_w <= weeks <= max_w
        res.checks["B-08_depth"] = depth <= max(hi_d, 35) if depth >= lo_d * 0.5 else None
        if nw - lw < 2:
            res.reasons.append("rechte Seite fehlt noch")
            return res
        # Handle: höchstes Hoch der rechten Seite, danach Rücksetzer
        rh_i = lw + int(np.argmax(W_hi[lw:]))
        rh = float(W_hi[rh_i])
        h_low = float(W_lo[rh_i:].min()) if nw - rh_i > 1 else rh
        h_weeks = nw - rh_i - 1
        handle_ok = h_weeks >= cwh.get("handle_min_weeks", 1)
        if handle_ok:
            depth_h = round((1 - h_low / rh) * 100, 1)
            upper_half = h_low >= low + (peak - low) / 2
            s10 = done["sma10w"].to_numpy()[-1] if "sma10w" in done else np.nan
            sma10 = float(s10) if pd.notna(s10) else None
            above_10w = None if sma10 is None else h_low >= sma10 * 0.97
            broken = [n for n, bad in (("untere Hälfte", not upper_half),
                                       ("zu tief", depth_h > impl.get("handle_invalid_depth_pct", 15))) if bad]
            if broken:
                handle_ok = False
                res.reasons.append(f"Handle ungültig ({', '.join(broken)}) -> Pivot = Base-Hoch")
            else:
                res.base_type = "cup_with_handle"
                res.pivot = rh
                res.handle_weeks, res.handle_depth_pct = h_weeks, depth_h
                res.checks["B-handle_upper_half"] = True
                res.checks["B-handle_depth"] = depth_h <= cwh.get("handle_max_depth_pct", 12)
                res.checks["B-handle_above_10w"] = above_10w
        if not handle_ok:
            res.base_type = "cup_no_handle"
            res.pivot = peak
            res.reasons.append("kein Handle (höhere Fehlerquote)")
        res.checks["B-09_not_v"] = (rh_i - lw) >= 3       # V-Form (B-09): Tief -> Hoch der rechten Seite

    # Tightness (B-05): Wochen-Schlusskurse der letzten Wochen nahe beieinander (gleiche Rechnung wie pct_change)
    tight_pct = impl.get("tight_weekly_close_pct", 1.5)
    chg = np.abs(W_cl[1:] / W_cl[:-1] - 1) * 100
    tight = 0
    for x in chg[::-1]:
        if x <= tight_pct:
            tight += 1
        else:
            break
    res.tight_weeks = tight

    # Volume Dry-up (B-06): Mittel wie pandas (gleiche Rundung), Minimum exakt
    base_vol = pd.Series(W_vol[pk:]).mean()
    recent_min = W_vol[-10:].min()
    res.dry_up = bool(recent_min <= base_vol * impl.get("dry_up_volume_ratio", 0.6))

    res.found = res.pivot is not None and res.checks.get("B-02") is not False
    return res


def _detect_base_done_pandas(done: pd.DataFrame) -> BaseResult:
    """Ursprüngliche pandas-Fassung von detect_base_done (Referenz für den Gleichheitstest, Fallback bei NaN)."""
    bp = P("canslim_params", "base_patterns", default={})
    cwh = bp.get("cup_with_handle", {})
    flat = bp.get("flat_base", {})
    impl = P("implementation", "bases", default={})
    lookback = impl.get("lookback_weeks", 65)
    res = BaseResult()

    # Struktur nur aus ABGESCHLOSSENEN Wochen bestimmen; die aktuelle Woche ist der mögliche
    # Breakout und darf das Pivot nicht verschieben.
    w = done.iloc[-lookback:]
    if len(w) < 10:
        res.reasons.append("zu wenig Wochen")
        return res

    # Base-Beginn = höchstes Hoch im Lookback, das mind. 4 Wochen zurückliegt (linke Seite)
    search = w.iloc[:-3]
    peak_week = search["high"].idxmax()
    peak = float(search.loc[peak_week, "high"])
    after = w.loc[peak_week:]
    weeks = len(after) - 1
    low_week = after["low"].idxmin()
    low = float(after.loc[low_week, "low"])
    depth = (1 - low / peak) * 100
    res.start, res.weeks, res.peak, res.low, res.depth_pct = peak_week, weeks, peak, low, round(depth, 1)

    # Prior uptrend (B-01): Anstieg ins Base-Hoch, gemessen vom Tief der 26 Wochen davor
    before = done.loc[:peak_week].iloc[-27:-1]
    if len(before) >= 8:
        res.prior_uptrend_pct = round((peak / before["low"].min() - 1) * 100, 1)
        res.checks["B-01"] = res.prior_uptrend_pct >= cwh.get("prior_uptrend_min_pct", 30)
    else:
        res.checks["B-01"] = None

    # Typ bestimmen
    if depth <= flat.get("max_depth_pct", 15) and weeks >= flat.get("min_weeks", 5):
        res.base_type = "flat_base"
        res.pivot = peak
        res.checks["B-02"] = True
    else:
        lo_d, hi_d = cwh.get("depth_pct", [12, 33])
        min_w, max_w = cwh.get("duration_weeks", [7, 65])
        res.checks["B-02"] = min_w <= weeks <= max_w
        res.checks["B-08_depth"] = depth <= max(hi_d, 35) if depth >= lo_d * 0.5 else None
        right = w.loc[low_week:]
        if len(right) < 2:
            res.reasons.append("rechte Seite fehlt noch")
            return res
        # Handle: höchstes Hoch der rechten Seite, danach Rücksetzer
        rh_week = right["high"].idxmax()
        rh = float(right.loc[rh_week, "high"])
        handle = w.loc[rh_week:]
        h_low = float(handle["low"].min()) if len(handle) > 1 else rh
        h_weeks = len(handle) - 1
        handle_ok = h_weeks >= cwh.get("handle_min_weeks", 1)
        if handle_ok:
            depth_h = round((1 - h_low / rh) * 100, 1)
            upper_half = h_low >= low + (peak - low) / 2
            sma10 = float(w["sma10w"].iloc[-1]) if "sma10w" in w and pd.notna(w["sma10w"].iloc[-1]) else None
            above_10w = None if sma10 is None else h_low >= sma10 * 0.97
            # §5.2: Handle in der oberen Hälfte, ~20 % = zu weit. Klar verletzt -> kein Handle, sondern
            # ein Rücksetzer in der noch unfertigen Base. "Über der 10-Wochen-Linie" bleibt SHOULD:
            # nach steiler rechter Seite liegt die Linie oft genau am Handle-Tief.
            broken = [n for n, bad in (("untere Hälfte", not upper_half),
                                       ("zu tief", depth_h > impl.get("handle_invalid_depth_pct", 15))) if bad]
            if broken:
                handle_ok = False
                res.reasons.append(f"Handle ungültig ({', '.join(broken)}) -> Pivot = Base-Hoch")
            else:
                res.base_type = "cup_with_handle"
                res.pivot = rh
                res.handle_weeks, res.handle_depth_pct = h_weeks, depth_h
                res.checks["B-handle_upper_half"] = True
                res.checks["B-handle_depth"] = depth_h <= cwh.get("handle_max_depth_pct", 12)
                res.checks["B-handle_above_10w"] = above_10w
        if not handle_ok:
            res.base_type = "cup_no_handle"
            res.pivot = peak
            res.reasons.append("kein Handle (höhere Fehlerquote)")
        # V-Form vermeiden (B-09): rechte Seite zu schnell (< 3 Wochen vom Tief zum Hoch)
        v_weeks = len(w.loc[low_week:rh_week]) - 1
        res.checks["B-09_not_v"] = v_weeks >= 3

    # Tightness (B-05): Wochen-Schlusskurse der letzten Wochen nahe beieinander
    tight_pct = impl.get("tight_weekly_close_pct", 1.5)
    chg = w["close"].pct_change().abs() * 100
    tight = 0
    for x in chg.iloc[::-1]:
        if x <= tight_pct:
            tight += 1
        else:
            break
    res.tight_weeks = tight

    # Volume Dry-up (B-06): niedrigste Wochenvolumen der letzten 10 Wochen vs. Base-Durchschnitt
    base_vol = after["volume"].mean()
    recent_min = w["volume"].iloc[-10:].min()
    res.dry_up = bool(recent_min <= base_vol * impl.get("dry_up_volume_ratio", 0.6))

    res.found = res.pivot is not None and res.checks.get("B-02") is not False
    return res


def timing_state(close: float, base: BaseResult) -> tuple[str, float | None]:
    """Timing-Achse des Rankings: near_pivot | building | extended | broken | no_base."""
    rk = P("implementation", "ranking", default={})
    if not base.found or base.pivot is None:
        return "no_base", None
    d = (close / base.pivot - 1) * 100
    if base.low is not None and close < base.low:
        return "broken", round(d, 1)
    if 0 <= d <= rk.get("near_pivot_max_pct", 5.0):
        return "near_pivot", round(d, 1)
    if d > rk.get("near_pivot_max_pct", 5.0):
        return "extended", round(d, 1)
    if d >= -rk.get("building_base_max_below_pivot_pct", 15.0):
        return "building", round(d, 1)
    return "deep_in_base", round(d, 1)


def breakout_signal(ind: pd.DataFrame, pivot: float | None) -> bool:
    """BUY-02/03/04 am letzten Tag von ind: Der Kurs KREUZT heute das Pivot (gestern Schluss <= Pivot,
    heute Schluss darüber), höchstens 5 % darüber, Volumen >= +40 % über dem 50-Tage-Schnitt.

    Ohne die Kreuzungs-Bedingung würde eine Aktie, die schon Tage zuvor mit schwachem Volumen
    ausgebrochen ist (BUY-13: meiden), an jedem späteren Volumentag in der Kaufzone erneut auslösen.
    Schlusskurs statt Intraday: mit Tagesdaten erkennbar ist nur der Schluss über dem Pivot; gekauft
    wird zur nächsten Eröffnung mit Limit Pivot + 5 %."""
    ep = P("canslim_params", "entry", default={})
    if pivot is None or pd.isna(pivot) or len(ind) < 2:
        return False
    day, prev_close = ind.iloc[-1], float(ind["close"].iloc[-2])
    if np.isnan(day.get("vol_pct_vs_avg", np.nan)):
        return False
    return bool(prev_close <= pivot < day["close"] <= pivot * (1 + ep.get("max_chase_above_pivot_pct", 5) / 100)
                and day["vol_pct_vs_avg"] >= ep.get("breakout_volume_min_pct_above_avg", 40))


def buy_zone_signal(ind: pd.DataFrame, pivot: float | None, days: int | None = None) -> int | None:
    """E1 – Kauf in der Kaufzone (BUY-04: bis 5 % über dem Pivot): Der Breakout (Schluss kreuzt das Pivot bei
    Volumen >= +40 %) liegt höchstens `days` Handelstage zurück, seitdem schloss die Aktie nie wieder unter dem
    Pivot, und heute liegt der Schluss noch in der Kaufzone. Rückgabe: Tage seit dem Breakout (0 = heute) oder None.
    Mit days=1 ist das genau breakout_signal(); größere Werte fangen Aktien, die schon über dem Pivot standen,
    als der Screen sie gefunden hat, oder deren Breakout zwischen zwei Screens lag."""
    ep = P("canslim_params", "entry", default={})
    days = days or int(P("implementation", "entry", "buy_zone_days", default=5))
    if pivot is None or pd.isna(pivot) or len(ind) < 2 or "vol_pct_vs_avg" not in ind:
        return None
    close, vol = ind["close"].to_numpy(dtype=float), ind["vol_pct_vs_avg"].to_numpy(dtype=float)
    if not (pivot < close[-1] <= pivot * (1 + ep.get("max_chase_above_pivot_pct", 5) / 100)):
        return None
    min_vol = ep.get("breakout_volume_min_pct_above_avg", 40)
    n = len(close)
    for k in range(min(days, n - 1)):
        i = n - 1 - k
        if close[i - 1] > pivot:
            continue
        if close[i] > pivot and not np.isnan(vol[i]) and vol[i] >= min_vol and (close[i:] > pivot).all():
            return k
        return None                                  # letzter Schluss <= Pivot vor heute: kein Breakout im Fenster
    return None

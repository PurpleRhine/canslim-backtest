"""M – Marktrichtung: Distribution Days, Rally-Versuche, Follow-Through Days.

Regeln (docs/CANSLIM_Regelwerk.md §3):
    M-01  Distribution Day: Index -> mehr als 0,2 % im Minus UND Volumen > Vortag
    M-02  Stall Day: Volumen > Vortag, aber kaum Fortschritt (Impl.: 0 <= Anstieg <= stall_max_gain_pct)
    M-03  5-6 Distribution Days in 4-5 Wochen -> Correction (Verkaufen, Cash)
    M-05  Ein Index genügt
    M-20  Rally Day 1: erster Schluss im Plus nach neuem Korrekturtief
    M-21  FTD: ab Rally-Tag 4, kräftiger Anstieg, Volumen > Vortag
    M-23  Tag-3-Ausnahme (nicht implementiert, bewusst konservativ)
    M-24  Ohne FTD kein Bullenmarkt: Startzustand ist standardmäßig "correction"
          (config implementation.market.initial_state), Käufe erst nach dem ersten FTD.

Indizes (M2) und Volumen (M1): direction_indexes() liefert S&P 500 (SPY) und Nasdaq (QQQ) mit dem
Gesamtvolumen der NYSE bzw. Nasdaq aus der Kursablage – so misst das Buch Distribution Days.

Alles ist kausal: der Zustand an Tag t nutzt nur Daten bis einschließlich t.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import pandas as pd

from canslim.config import P


class MarketState(str, Enum):
    CONFIRMED_UPTREND = "confirmed_uptrend"
    UNDER_PRESSURE = "uptrend_under_pressure"
    CORRECTION = "correction"


@dataclass
class MarketParams:
    dist_decline_pct: float = 0.2
    window_days: int = 25
    sell_count: int = 5
    pressure_count: int = 4
    ftd_min_gain_pct: float = 1.7
    ftd_earliest_day: int = 4
    stall_max_gain_pct: float = 0.2
    count_stall_days: bool = True

    @classmethod
    def from_config(cls) -> "MarketParams":
        impl = P("implementation", "market", default={}) or {}
        dd = P("canslim_params", "M_market", "distribution_day", default={}) or {}
        return cls(
            dist_decline_pct=abs(dd.get("index_change_pct_lt", -0.2)),
            window_days=impl.get("distribution_window_days", 25),
            sell_count=impl.get("distribution_sell_count", 5),
            pressure_count=impl.get("distribution_pressure_count", 4),
            ftd_min_gain_pct=impl.get("ftd_min_gain_pct", 1.7),
            stall_max_gain_pct=impl.get("stall_max_gain_pct", 0.2),
            count_stall_days=dd.get("also_count_stall_days", True),
        )


def daily_features(index_bars: pd.DataFrame, p: MarketParams) -> pd.DataFrame:
    df = index_bars[["high", "low", "close", "volume"]].copy()
    df["pct"] = df["close"].pct_change() * 100
    df["vol_up"] = df["volume"] > df["volume"].shift(1)
    df["distribution"] = (df["pct"] < -p.dist_decline_pct) & df["vol_up"]
    df["stall"] = df["vol_up"] & df["pct"].between(0, p.stall_max_gain_pct)
    df["dist_or_stall"] = df["distribution"] | (df["stall"] if p.count_stall_days else False)
    return df


@dataclass
class _RallyTracker:
    low: float | None = None       # Tief des aktuellen Korrektur-/Rally-Versuchs
    day: int = 0                   # 0 = kein Rally-Versuch aktiv
    day1_low: float | None = None

    def update(self, row: pd.Series, prev_close: float) -> None:
        # Neues Tief unter dem Rally-Tief -> Versuch zurücksetzen
        if self.low is None or row["low"] < self.low:
            self.low = row["low"]
            self.day = 0
            self.day1_low = None
        if self.day == 0:
            if row["close"] > prev_close:
                self.day = 1
                self.day1_low = row["low"]
        else:
            if self.day1_low is not None and row["low"] < self.day1_low:
                self.day, self.day1_low = 0, None
            else:
                self.day += 1


@dataclass
class MarketTimeline:
    states: pd.Series                       # Zustand je Tag
    distribution_counts: pd.DataFrame       # je Index: Distribution Days im Fenster
    events: list[dict] = field(default_factory=list)

    def state_on(self, ts) -> MarketState:
        s = self.states.loc[: pd.Timestamp(ts)]
        return MarketState(s.iloc[-1]) if len(s) else MarketState.CORRECTION

    def summary(self, ts=None) -> dict:
        ts = pd.Timestamp(ts) if ts is not None else self.states.index[-1]
        counts = self.distribution_counts.loc[:ts].iloc[-1].to_dict()
        recent = [e for e in self.events if e["date"] <= ts][-8:]
        return {"date": ts.date().isoformat(), "state": self.state_on(ts).value,
                "distribution_days": {k: int(v) for k, v in counts.items()}, "recent_events": recent}


def compute_market_timeline(indexes: dict[str, pd.DataFrame], p: MarketParams | None = None,
                            initial_state: MarketState | None = None) -> MarketTimeline:
    """Berechnet den Marktzustand Tag für Tag über alle übergebenen Indizes (ETF-Proxys)."""
    p = p or MarketParams.from_config()
    if initial_state is None:
        initial_state = MarketState(P("implementation", "market", "initial_state", default="correction"))
    feats = {k: daily_features(v, p) for k, v in indexes.items()}
    dates = sorted(set().union(*[f.index for f in feats.values()]))
    state = initial_state
    # Distribution Days zählen nur seit dem letzten FTD (Reset), im rollierenden Fenster
    dist_dates: dict[str, list[pd.Timestamp]] = {k: [] for k in feats}
    rally = {k: _RallyTracker() for k in feats}
    pos = {k: {d: i for i, d in enumerate(f.index)} for k, f in feats.items()}
    states, counts, events = [], [], []

    for d in dates:
        for k, f in feats.items():
            i = pos[k].get(d)
            if i is None or i == 0:
                continue
            row, prev = f.iloc[i], f.iloc[i - 1]
            # --- Distribution
            if row["dist_or_stall"]:
                dist_dates[k].append(d)
                if row["distribution"]:
                    events.append({"date": d, "index": k, "type": "distribution_day", "pct": round(row["pct"], 2)})
            # Fenster: nur die letzten window_days Handelstage dieses Index
            cutoff_i = max(0, i - p.window_days + 1)
            cutoff = f.index[cutoff_i]
            dist_dates[k] = [x for x in dist_dates[k] if x >= cutoff]
            # --- Rally / FTD (nur in Correction relevant)
            if state == MarketState.CORRECTION:
                rally[k].update(row, prev["close"])
                if (rally[k].day >= p.ftd_earliest_day and row["pct"] >= p.ftd_min_gain_pct and row["vol_up"]):
                    state = MarketState.CONFIRMED_UPTREND
                    events.append({"date": d, "index": k, "type": "follow_through_day",
                                   "rally_day": rally[k].day, "pct": round(row["pct"], 2)})
                    for kk in dist_dates:
                        dist_dates[kk] = []
                    rally = {kk: _RallyTracker() for kk in feats}
        max_count = max(len(v) for v in dist_dates.values())
        if state != MarketState.CORRECTION:
            if max_count >= p.sell_count:
                state = MarketState.CORRECTION
                events.append({"date": d, "type": "market_in_correction", "count": max_count})
                rally = {kk: _RallyTracker() for kk in feats}
            elif max_count >= p.pressure_count:
                state = MarketState.UNDER_PRESSURE
            else:
                state = MarketState.CONFIRMED_UPTREND
        states.append(state.value)
        counts.append({k: len(v) for k, v in dist_dates.items()})

    idx = pd.DatetimeIndex(dates)
    return MarketTimeline(pd.Series(states, index=idx, name="state"), pd.DataFrame(counts, index=idx), events)


# --------------------------------------------------------------------------- Indizes und Volumen (M1, M2)
def exchange_volume(bars: dict[str, pd.DataFrame], exchanges: dict[str, str],
                    exclude: set[str] | None = None) -> dict[str, pd.Series]:
    """Gesamtvolumen je Börse: Summe der damals gehandelten Stückzahlen (volume_raw) aller Aktien der Ablage.
    Das Buch misst Distribution Days am Volumen der Börse (NYSE bzw. Nasdaq), nicht an einem ETF."""
    return _sum_exchange_volume(bars.items(), exchanges, exclude)


def exchange_volume_from_store(exchanges: dict[str, str], exclude: set[str] | None = None,
                               bars_dir=None, dtype: str = "float32") -> dict[str, pd.Series]:
    """Wie exchange_volume über alle Aktien einer Kursablage (Standard data/bars), aber Speicher sparend (C14):
    jede Datei einzeln und nur die Volumenspalte lesen. Gleiche Reihenfolge (sortierte Dateien) und gleicher
    Zwischentyp (float32 wie store.load_all_bars im Backtest) -> gleiches Ergebnis wie exchange_volume."""
    from pathlib import Path

    import pyarrow.parquet as pq

    from canslim.config import data_dir

    exclude = exclude or set()
    d = Path(bars_dir) if bars_dir is not None else data_dir() / "bars"

    def items():
        for f in sorted(d.glob("*.parquet")):
            sym = f.stem
            if sym in exclude or not (exchanges.get(sym) or ""):
                continue
            names = pq.read_schema(f).names
            col = "volume_raw" if "volume_raw" in names else "volume"
            if col not in names:
                continue
            yield sym, pd.read_parquet(f, columns=[col]).astype(dtype)

    return _sum_exchange_volume(items(), exchanges, exclude)


def _sum_exchange_volume(items, exchanges: dict[str, str], exclude: set[str] | None) -> dict[str, pd.Series]:
    exclude = exclude or set()
    totals: dict[str, pd.Series] = {}
    counts: dict[str, int] = {}
    for sym, b in items:
        ex = (exchanges.get(sym) or "").upper()
        if sym in exclude or not ex or b is None or b.empty:
            continue
        v = (b["volume_raw"] if "volume_raw" in b else b["volume"]).astype("float64")
        totals[ex] = v if ex not in totals else totals[ex].add(v, fill_value=0.0)
        counts[ex] = counts.get(ex, 0) + 1
    out = {}
    for ex, v in totals.items():
        v = v.sort_index()
        v.attrs["stocks"] = counts[ex]
        out[ex] = v
    return out


def direction_indexes(bars: dict[str, pd.DataFrame], exchanges: dict[str, str] | None = None,
                      volumes: dict[str, pd.Series] | None = None) -> dict[str, pd.DataFrame]:
    """Index-Kurse für die Marktrichtung (M2: implementation.market.direction_indexes) – mit dem Volumen der
    Börse statt des ETF-Volumens (M1: volume_source = exchange). Ohne Börsenzuordnung oder mit zu wenigen
    Aktien je Börse bleibt es beim ETF-Volumen (z. B. Demo). volumes: schon summiertes Börsenvolumen
    (exchange_volume_from_store, C14); dann braucht ``bars`` nur die Index-ETFs."""
    cfg = P("implementation", "market", default={}) or {}
    idx = [s for s in cfg.get("direction_indexes", ["SPY", "QQQ"]) if s in bars]
    out = {s: bars[s] for s in idx}
    if cfg.get("volume_source", "exchange") != "exchange" or not exchanges:
        return out
    mapping = cfg.get("index_volume_exchange", {"SPY": "NYSE", "QQQ": "NASDAQ"}) or {}
    all_idx = set(cfg.get("index_symbols", [])) | set(idx)
    vols = volumes if volumes is not None else exchange_volume(bars, exchanges, exclude=all_idx)
    for s in idx:
        v = vols.get(str(mapping.get(s, "")).upper())
        if v is None or v.attrs.get("stocks", 0) < int(cfg.get("min_exchange_stocks", 50)):
            continue
        df = bars[s].copy()
        df["volume"] = v.reindex(df.index)
        out[s] = df
    return out

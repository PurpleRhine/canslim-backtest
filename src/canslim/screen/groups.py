"""G – Industriegruppen (Regelwerk §8).

Gruppe = SIC-Code der Firma aus den SEC-Stammdaten (4-stellig). Hat eine Gruppe am Stichtag weniger als
`min_members` Aktien im Universum, wird sie auf 3 bzw. 2 Stellen zusammengefasst (G-11: zwei kleine
Firmen sind keine echte Gruppe). Mitglieder sind nur Aktien, die den Universumsfilter bestehen.

Gruppenrang (G-02, §9 Industry Group RS): Median der 6-Monats-Kursperformance der Mitglieder,
Rang 1 = stärkste Gruppe. Das Buch rechnet mit 197 IBD-Gruppen; unsere Gruppenzahl weicht ab, deshalb
werden "Top 20" und "Bottom 20" als Anteil (20/197) auf die eigene Gruppenzahl übertragen.

Bekannte Grenze: Der SIC-Code ist der heutige Stand, nicht point-in-time. Firmen wechseln ihn selten;
für den Backtest ist das ein kleiner Lookahead (Regelwerk §12.1).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from canslim.config import P
from canslim.screen.universe import universe_filter


@dataclass
class GroupTable:
    members: dict[str, str] = field(default_factory=dict)   # Symbol -> Gruppenschlüssel
    table: pd.DataFrame = field(default_factory=pd.DataFrame)  # Index Gruppenschlüssel

    def __post_init__(self) -> None:
        self._by_group: dict[str, list[str]] = {}
        for s, k in self.members.items():
            self._by_group.setdefault(k, []).append(s)

    def group_of(self, symbol: str) -> str | None:
        return self.members.get(symbol)

    def symbols_in(self, key: str) -> list[str]:
        return self._by_group.get(key, [])


def _sic(info: dict | None) -> str | None:
    code = str((info or {}).get("sic") or "").strip()
    return code if len(code) == 4 and code.isdigit() and code != "0000" else None


def resolve_groups(sic_map: dict[str, dict], symbols: list[str], min_members: int) -> dict[str, str]:
    """Symbol -> Gruppenschlüssel ('3674', '367x', '36xx'); Aktien ohne tragfähige Gruppe fehlen."""
    codes = {s: c for s in symbols if (c := _sic(sic_map.get(s)))}
    out: dict[str, str] = {}
    rest = dict(codes)
    for digits in (4, 3, 2):
        keys = {s: c[:digits] + "x" * (4 - digits) for s, c in rest.items()}
        counts = Counter(keys.values())
        for s, k in keys.items():
            if counts[k] >= min_members:
                out[s] = k
        rest = {s: c for s, c in rest.items() if s not in out}
    return out


def _name(key: str, symbols: list[str], sic_map: dict[str, dict]) -> str:
    names = Counter((sic_map.get(s) or {}).get("name") or "" for s in symbols)
    names.pop("", None)
    if not names:
        return f"SIC {key}"
    top = names.most_common(1)[0][0]
    return top if len(names) == 1 else f"{top} u. a. (SIC {key})"


def group_table(as_of: pd.Timestamp, indicators: dict[str, pd.DataFrame], sic_map: dict[str, dict],
                exchanges: dict[str, str] | None = None, prepared=None) -> GroupTable:
    """Gruppen und Gruppenrang zum Stichtag (nur Daten <= as_of).
    prepared: screener.Prepared (Backtest) – gleiches Ergebnis ohne jede Aktie neu auszuschneiden."""
    G = P("canslim_params", "G_groups", default={})
    ig = P("implementation", "groups", default={})
    period = int(ig.get("perf_days", 126))
    exchanges = exchanges or {}
    perf: dict[str, float] = {}
    cutoff = prepared.cutoff(as_of) if prepared is not None else None
    for sym, ind_full in indicators.items():
        if sym not in sic_map:
            continue
        if prepared is not None and sym in prepared.dates:
            p = prepared.pos(sym, as_of)
            if p + 1 <= period or not prepared.recent(sym, p, cutoff) or not prepared.universe[sym][p]:
                continue
            c_now, c_then = float(prepared.close[sym][p]), float(prepared.close[sym][p - period])
            if c_then > 0:
                perf[sym] = (c_now / c_then - 1) * 100
            continue
        ind = ind_full.loc[:as_of]
        if len(ind) <= period or ind.index[-1] < as_of - pd.Timedelta(days=5):
            continue
        if not universe_filter(ind, exchanges.get(sym))["pass"]:
            continue
        c_now, c_then = float(ind["close"].iloc[-1]), float(ind["close"].iloc[-1 - period])
        if c_then > 0:
            perf[sym] = (c_now / c_then - 1) * 100
    members = resolve_groups(sic_map, list(perf), int(ig.get("min_members", 3)))
    if not members:
        return GroupTable()
    df = pd.DataFrame({"group": pd.Series(members), "perf": pd.Series(perf)}).dropna(subset=["group"])
    agg = df.groupby("group")["perf"].agg(perf_6m="median", members="size")
    agg = agg.sort_values("perf_6m", ascending=False)
    n = len(agg)
    agg["rank"] = range(1, n + 1)
    total = G.get("total_groups_ibd", 197)
    top_n = max(1, math.ceil(n * G.get("top_groups", 20) / total))
    bottom_n = math.floor(n * G.get("avoid_bottom_groups", 20) / total)   # < 10 Gruppen: keine Bottom-Gruppe
    agg["top"] = agg["rank"] <= top_n
    agg["bottom"] = agg["rank"] > n - bottom_n
    agg["n_groups"] = n
    gt = GroupTable(members, agg)
    agg["name"] = [_name(k, gt.symbols_in(k), sic_map) for k in agg.index]
    agg.index.name = "group"
    return gt


def group_checks(symbol: str, gt: GroupTable | None, rs_today: pd.Series) -> tuple[dict[str, bool | None], dict]:
    """G-02 (Top-Gruppe, SHOULD), G-02_bottom (Bottom-Gruppe, AVOID), G-05 (Gruppenbestätigung, MUST).

    G-05: mindestens `confirm_min_other_stocks` andere Mitglieder mit RS >= `confirm_min_rs`.
    Ohne Gruppe (kein SIC-Code, Gruppe zu klein) sind alle drei None – nicht geprüft."""
    G = P("canslim_params", "G_groups", default={})
    ig = P("implementation", "groups", default={})
    key = gt.group_of(symbol) if gt else None
    if key is None or key not in gt.table.index:
        return {"G-02": None, "G-02_bottom": None, "G-05": None}, {}
    rows = gt.__dict__.get("_rows")
    if rows is None:                                   # Tabellenzeilen einmal je Screen statt .loc je Aktie
        rows = gt.__dict__["_rows"] = gt.table.to_dict("index")
    row = rows[key]
    min_rs = ig.get("confirm_min_rs", P("canslim_params", "L_leader", "rs_rating_min", default=80))
    # Starke Mitglieder je Gruppe einmal je Screen statt je Aktie neu zählen. Der Eintrag merkt sich das
    # rs_today-Objekt selbst (nicht seine id: die vergibt Python nach dem Löschen neu) und gilt nur dafür.
    cache = gt.__dict__.setdefault("_strong", {})
    hit = cache.get((key, min_rs))
    if hit is not None and hit[0] is rs_today:
        members = hit[1]
    else:
        members = [s for s in gt.symbols_in(key) if pd.notna(rs_today.get(s)) and rs_today.get(s) >= min_rs]
        cache[(key, min_rs)] = (rs_today, members)
    strong = [s for s in members if s != symbol]
    checks = {"G-02": bool(row["top"]), "G-02_bottom": bool(row["bottom"]),
              "G-05": len(strong) >= G.get("confirm_min_other_stocks", 1)}
    info = {"group": key, "group_name": row["name"], "group_rank": int(row["rank"]),
            "group_count": int(row["n_groups"]), "group_perf_6m": round(float(row["perf_6m"]), 1),
            "group_members": int(row["members"]), "group_confirmed_by": ", ".join(sorted(strong, key=lambda s: -rs_today.get(s))[:5])}
    return checks, info

"""Diagnose eines gespeicherten Backtests, ohne ihn neu zu rechnen: `canslim report <name>`.

Beantwortet, WO die Strategie Rendite liegen lässt – getrennt nach Auswahl, Einstieg und Ausstieg:
    A  Watchlist halten: Jede Aufnahme auf die Watchlist (Tier A/B, Near Pivot/Building) ohne Verkaufsregeln
       3/6/12 Monate gehalten – im Vergleich zu allen Aktien mit RS >= 80 und zum S&P 500 (SPY). Nach Jahren
       und nach Marktzustand (prüft zugleich den Marktfilter).
    B  Kurs nach jedem Verkauf: höchster/tiefster Kurs in den 6 Monaten danach, je Verkaufsregel.
    C  Kaufsignal-Varianten: dieselben Aufnahmen mit verschiedenen Einstiegen, je 6 Monate gehalten.
    D  Große Gewinner: wann und mit welchem Volumen sie über das Pivot liefen.
Eingaben: data/runs/<name>.screens/.trades/.curves.parquet und die Kursablage des Laufs (data/bars bzw. bei
Sharadar-Läufen data/sharadar_cache/bars).
Alles rein beschreibend; keine Regel wird geändert. Survivorship Bias gilt hier besonders: "einfach halten"
sieht zu gut aus, weil Pleiten in den Daten fehlen.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from canslim.backtest.report import _json_default, _num, _pct, _table
from canslim.config import P, data_dir
from canslim.data.sharadar_cache import bars_dir_for_run

HORIZONS = {"3 M": 63, "6 M": 126, "12 M": 252}
GAP_DAYS = 30                 # neue "Aufnahme", wenn die Aktie > 30 Tage nicht auf der Liste stand
BIG_GAIN = 50                 # "großer Gewinner": +50 % in 6 Monaten


# --------------------------------------------------------------------------- Daten
def _bars(symbols, cols=("open", "close", "volume"), bars_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """bars_dir: Kursablage des Laufs (sharadar_cache.bars_dir_for_run); Standard data/bars."""
    out = {}
    d = bars_dir or data_dir() / "bars"
    for s in sorted(set(symbols)):
        f = d / f"{s}.parquet"
        if f.exists():
            df = pd.read_parquet(f, columns=list(cols))
            out[s] = df.astype("float64").sort_index()
    return out


def aufnahmen(rows: pd.DataFrame, gap_days: int = GAP_DAYS) -> pd.DataFrame:
    """Erster Tag einer Serie auf der Liste je Aktie (neue Serie nach > gap_days Pause)."""
    if rows.empty:
        return rows
    r = rows.sort_values(["symbol", "date"])
    prev = r.groupby("symbol")["date"].shift(1)
    new = prev.isna() | ((r["date"] - prev).dt.days > gap_days)
    return r[new].reset_index(drop=True)


def forward(b: pd.DataFrame | None, d: pd.Timestamp, horizons=HORIZONS) -> dict:
    """Kauf zur Eröffnung des nächsten Handelstags nach d, Ergebnis nach h Handelstagen (Schluss), höchster Kurs."""
    out = {"entry_date": pd.NaT, "entry": np.nan}
    if b is None or b.empty:
        return out
    i = int(b.index.searchsorted(pd.Timestamp(d), side="right"))
    if i >= len(b):
        return out
    entry = float(b["open"].iloc[i]) or float(b["close"].iloc[i])
    out.update(entry_date=b.index[i], entry=entry)
    close = b["close"].to_numpy()
    for name, h in horizons.items():
        j = i + h
        out[f"ret {name}"] = (close[j] / entry - 1) * 100 if j < len(close) and entry > 0 else np.nan
        out[f"max {name}"] = (close[i: j + 1].max() / entry - 1) * 100 if j < len(close) and entry > 0 else np.nan
    return out


def _vol_pct(b: pd.DataFrame) -> pd.Series:
    avg = b["volume"].rolling(50, min_periods=50).mean().shift(1)
    return (b["volume"] / avg - 1) * 100


def _f(x) -> float | None:
    """Zahl für JSON/HTML: NaN und Inf werden None."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _share(mask: pd.Series) -> float | None:
    return _f(mask.mean() * 100) if len(mask) else None


def _stats(df: pd.DataFrame, h: str) -> dict:
    """Kennzahlen einer Liste für Horizont h: nur Aufnahmen mit Kursdaten über den ganzen Horizont."""
    x = df[df[f"ret {h}"].notna()] if len(df) else df
    if x.empty:
        return {"n": 0}
    r, ex = x[f"ret {h}"], x[f"ret {h}"] - x[f"spy {h}"]
    return {"n": int(len(x)), "mean": _f(r.mean()), "median": _f(r.median()), "pos": _share(r > 0),
            "beat": _share(ex.dropna() > 0), "vs_spy": _f(ex.mean()), "spy": _f(x[f"spy {h}"].mean()),
            "big": _share(x[f"max {h}"] >= BIG_GAIN)}


# --------------------------------------------------------------------------- Auswertungen
def compute_diagnosis(name: str) -> dict:
    """Alle Diagnose-Zahlen als dict (Grundlage für .md, .html und .json)."""
    runs = data_dir() / "runs"
    scr_f, tr_f, cv_f, sm_f = (runs / f"{name}.screens.parquet", runs / f"{name}.trades.parquet",
                               runs / f"{name}.curves.parquet", runs / f"{name}.summary.json")
    if not scr_f.exists():
        raise SystemExit(f"{scr_f} fehlt – Diagnose braucht einen Backtest mit gespeicherten Screens (canslim backtest).")
    scr = pd.read_parquet(scr_f)
    scr["date"] = pd.to_datetime(scr["date"])
    trades = pd.read_parquet(tr_f) if tr_f.exists() else pd.DataFrame()
    curves = pd.read_parquet(cv_f) if cv_f.exists() else pd.DataFrame()
    try:
        bt = json.loads(sm_f.read_text()) if sm_f.exists() else {}
    except ValueError:
        bt = {}
    market = curves["market"] if "market" in curves else pd.Series(dtype=object)
    ep = P("canslim_params", "entry", default={})
    chase_pct = ep.get("max_chase_above_pivot_pct", 5)
    min_vol = ep.get("breakout_volume_min_pct_above_avg", 40)
    rs_min = P("canslim_params", "L_leader", "rs_rating_min", default=80)

    watch_rows = scr[scr["tier"].isin(["A", "B"]) & scr["timing"].isin(["near_pivot", "building"])]
    ab_rows = scr[scr["tier"].isin(["A", "B"])]
    syms = set(scr["symbol"]) | set(trades["symbol"] if len(trades) else []) | {"SPY"}
    bars = _bars(syms, bars_dir=bars_dir_for_run(bt.get("meta") if isinstance(bt, dict) else None))
    spy = bars.get("SPY")

    # ---------------------------------------------------------------- Kopf: Lauf, Strategie vs. SPY
    data: dict = {"name": name, "big_gain": BIG_GAIN, "gap_days": GAP_DAYS, "min_vol": min_vol, "chase_pct": chase_pct,
                  "rs_min": rs_min, "horizons": list(HORIZONS)}
    eq = curves["equity"].dropna() if "equity" in curves else pd.Series(dtype=float)
    # ältere summary.json (vor PR #8) enthalten Zahlen als Text -> hier in Zahlen umwandeln
    num = lambda m: {k: (_f(v) if k != "max_dd_date" else v) for k, v in (m or {}).items()}  # noqa: E731
    run = {"strategy": num(bt.get("strategy")), "spy": num(bt.get("spy")),
           "invested_avg_pct": _f(bt.get("invested_avg_pct")), "curve": []}
    if len(eq):
        run.update(start=str(eq.index[0].date()), end=str(eq.index[-1].date()))
        wk = eq.resample("W-FRI").last().dropna()
        sp = spy["close"].reindex(wk.index, method="ffill") if spy is not None else pd.Series(np.nan, index=wk.index)
        run["curve"] = [[str(d.date()), _f(e / wk.iloc[0] * 100), _f(p / sp.iloc[0] * 100)]
                        for d, e, p in zip(wk.index, wk, sp)]
        if len(market):
            m = market.reindex(eq.index).dropna()
            run["market_share"] = {k: _f(v * 100) for k, v in m.value_counts(normalize=True).items()}
    data["run"] = run

    def enrich(a: pd.DataFrame) -> pd.DataFrame:
        recs = []
        for r in a.itertuples():
            f = forward(bars.get(r.symbol), r.date)
            s = forward(spy, r.date)
            f.update({f"spy {h}": s.get(f"ret {h}") for h in HORIZONS})
            k = int(market.index.searchsorted(r.date, side="right")) - 1
            f.update(symbol=r.symbol, date=r.date, pivot=getattr(r, "pivot", np.nan),
                     market=market.iloc[k] if k >= 0 else None)
            recs.append(f)
        cols = ["symbol", "date", "pivot", "market"] + [f"{p} {h}" for p in ("ret", "max", "spy") for h in HORIZONS]
        return pd.DataFrame(recs).reindex(columns=cols) if recs else pd.DataFrame(columns=cols)

    w = enrich(aufnahmen(watch_rows))
    ab = enrich(aufnahmen(ab_rows))
    # RS >= 80 allgemein: Stichprobe, damit die Diagnose schnell bleibt (gleiche Logik, zufällig 3.000 Aufnahmen)
    rs_all = aufnahmen(scr[scr["rs_rating"] >= rs_min])
    rs = enrich(rs_all.sample(min(len(rs_all), 3000), random_state=1) if len(rs_all) else rs_all)

    # ---------------------------------------------------------------- A
    groups = [("watch", "Watchlist (Tier A/B, nahe Pivot/Basis im Aufbau)", w), ("ab", "Tier A/B (alle Timings)", ab),
              ("rs", f"alle Aktien mit RS ≥ {rs_min} (Stichprobe)", rs)]
    data["A"] = {"lists": {h: [{"key": k, "label": lbl, **_stats(df, h)} for k, lbl, df in groups] for h in HORIZONS},
                 "by_year": [{"year": int(y), **_stats(g, "6 M")} for y, g in w.groupby(w["date"].dt.year)] if len(w) else [],
                 "by_market": [{"state": st, **_stats(g, "6 M")} for st, g in w.groupby("market")] if len(w) else []}

    # ---------------------------------------------------------------- B
    post = pd.DataFrame()
    if len(trades) and trades["exit_date"].notna().any():
        t = trades[trades["exit_date"].notna()].copy()
        t["exit_date"] = pd.to_datetime(t["exit_date"])
        recs = []
        for r in t.itertuples():
            b = bars.get(r.symbol)
            if b is None:
                continue
            after = b["close"].loc[b.index > r.exit_date]
            px = float(r.exit_price)
            recs.append({"symbol": r.symbol, "entry_date": str(pd.Timestamp(r.entry_date).date()),
                         "exit_date": str(r.exit_date.date()), "reason": str(r.reason_out), "return_pct": _f(r.return_pct),
                         "max_6m": (after.iloc[:126].max() / px - 1) * 100 if len(after) else np.nan,
                         "ret_6m": (after.iloc[125] / px - 1) * 100 if len(after) > 125 else np.nan,
                         "min_60": (after.iloc[:60].min() / px - 1) * 100 if len(after) else np.nan})
        post = pd.DataFrame(recs)
    data["B"] = {"by_reason": [], "top": []}
    if not post.empty:
        rows = [{"reason": k, "n": int(len(g)), "trade": _f(g["return_pct"].mean()), "max_6m": _f(g["max_6m"].mean()),
                 "share_20": _share(g["max_6m"].dropna() >= 20), "share_50": _share(g["max_6m"].dropna() >= 50),
                 "ret_6m": _f(g["ret_6m"].mean()), "min_60": _f(g["min_60"].mean())}
                for k, g in post.groupby("reason")]
        data["B"]["by_reason"] = sorted(rows, key=lambda r: -r["n"])
        data["B"]["top"] = [{k: (_f(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                            for r in post.dropna(subset=["max_6m"]).nlargest(15, "max_6m").to_dict("records")]

    # ---------------------------------------------------------------- C + D
    variants = [("now", "sofort kaufen (Tag nach der Aufnahme)"), ("above", "erster Schlusskurs über dem Pivot"),
                ("cross", f"Pivot-Durchbruch, höchstens +{chase_pct} % darüber, Volumen egal"),
                ("book", f"Buchregel: Pivot-Durchbruch + Volumen ≥ +{min_vol} %")]
    vres = {k: [] for k, _ in variants}
    big = []
    chase = 1 + chase_pct / 100
    for r in aufnahmen(watch_rows).itertuples():
        b = bars.get(r.symbol)
        if b is None or not pd.notna(r.pivot):
            continue
        i0 = int(b.index.searchsorted(r.date, side="right"))
        win = b.iloc[i0: i0 + 126]
        if win.empty:
            continue
        vol = _vol_pct(b).iloc[i0: i0 + 126]
        prev = b["close"].shift(1).iloc[i0: i0 + 126]
        c = win["close"]
        piv = float(r.pivot)
        hits = {"now": r.date, "above": c.index[c > piv].min() if (c > piv).any() else None, "cross": None, "book": None}
        cross = (prev <= piv) & (c > piv) & (c <= piv * chase)
        if cross.any():
            hits["cross"] = cross.index[cross.argmax()]
            book = cross & (vol >= min_vol)
            hits["book"] = book.index[book.argmax()] if book.any() else None
        for k, _ in variants:
            day = hits[k]
            f = forward(b, day, {"6 M": 126}) if day is not None and pd.notna(day) else {}
            s = forward(spy, day, {"6 M": 126}) if day is not None and pd.notna(day) else {}
            vres[k].append({"hit": bool(f), "ret 6 M": f.get("ret 6 M", np.nan), "spy 6 M": s.get("ret 6 M", np.nan),
                            "max 6 M": f.get("max 6 M", np.nan)})
        f0 = forward(b, r.date, {"6 M": 126})
        if (f0.get("max 6 M") or 0) >= BIG_GAIN:
            above = c > piv
            first = c.index[above.argmax()] if above.any() else None
            big.append({"symbol": r.symbol, "date": str(r.date.date()), "max": f0["max 6 M"],
                        "days_to_pivot": int(c.index.get_loc(first)) if first is not None else None,
                        "vol_at_pivot": float(vol.loc[first]) if first is not None and pd.notna(vol.loc[first]) else np.nan,
                        "gap_over_zone": bool(first is not None and c.loc[first] > piv * chase),
                        "already_above": bool(prev.iloc[0] > piv) if len(prev) and pd.notna(prev.iloc[0]) else False})
    data["C"] = []
    for k, lbl in variants:
        df = pd.DataFrame(vres[k])
        if df.empty:
            continue
        data["C"].append({"key": k, "label": lbl, "total": int(len(df)), "triggered": int(df["hit"].sum()),
                          "trig_pct": _share(df["hit"]), **_stats(df[df["hit"]], "6 M")})

    bg = pd.DataFrame(big)
    data["D"] = {"n": 0}
    if not bg.empty:
        crossed = bg["days_to_pivot"].notna()
        v = bg.loc[crossed, "vol_at_pivot"].dropna()
        data["D"] = {"n": int(len(bg)), "crossed": int(crossed.sum()), "already_above": int(bg["already_above"].sum()),
                     "median_days": _f(bg.loc[crossed, "days_to_pivot"].median()),
                     "late": int((bg["days_to_pivot"] > 21).sum()), "median_vol": _f(v.median()) if len(v) else None,
                     "vol_ok": int((v >= min_vol).sum()), "vol_n": int(len(v)), "gap": int(bg["gap_over_zone"].sum()),
                     "vol_hist": _vol_hist(v),
                     "top": [{k: (_f(x) if isinstance(x, (float, np.floating)) else x) for k, x in r.items()}
                             for r in bg.nlargest(15, "max").to_dict("records")]}
    return data


VOL_BINS = [(-1e9, 0, "unter Ø"), (0, 20, "0 bis +20 %"), (20, 40, "+20 bis +40 %"), (40, 100, "+40 bis +100 %"),
            (100, 1e9, "über +100 %")]


def _vol_hist(v: pd.Series) -> list[dict]:
    return [{"label": lbl, "n": int(((v >= lo) & (v < hi)).sum())} for lo, hi, lbl in VOL_BINS]


# --------------------------------------------------------------------------- Markdown (Terminal F6)
def render_md(d: dict) -> str:
    md = [f"# Diagnose {d['name']}\n",
          "Rechnet aus dem gespeicherten Backtest, wo Rendite liegen bleibt: bei der **Auswahl** (A), beim "
          "**Ausstieg** (B) oder beim **Einstieg** (C, D). Gekauft wird jeweils zur Eröffnung des Folgetags; "
          "„halten“ heißt ohne Stop und ohne Verkaufsregel. **Achtung Survivorship Bias:** Pleiten und "
          "Übernahmen fehlen in den Kursdaten – „einfach halten“ wirkt dadurch zu gut. Ausführlich mit Grafiken: "
          f"`data/runs/{d['name']}.diagnose.html`.\n"]
    big = d["big_gain"]

    def srow(label, s, *extra):
        if not s.get("n"):
            return [label, 0, *extra, "–", "–", "–", "–", "–", "–"]
        return [label, s["n"], *extra, _pct(s["mean"]), _pct(s["median"]), _pct(s["pos"], 0, False),
                _pct(s["beat"], 0, False), _pct(s["vs_spy"]), _pct(s["big"], 0, False)]

    hdr = ["Ø Rendite", "Median", "im Plus", "besser als SPY", "Ø vs. SPY", f"je ≥ +{big} %"]
    md.append("## A. Auswahl: Watchlist ohne Verkaufsregeln gehalten\n")
    md.append(f"Aufnahme = erster Tag einer Serie auf der Liste (neue Serie nach > {d['gap_days']} Tagen Pause).\n")
    for h, rows in d["A"]["lists"].items():
        md.append(f"\n**Halten {h}**\n\n" + _table(["Liste", "Aufnahmen", *hdr], [srow(r["label"], r) for r in rows]))
    md.append("\n**Watchlist 6 Monate nach Jahr der Aufnahme**\n\n" + _table(
        ["Jahr", "Aufnahmen", "Watchlist", "SPY", "Differenz"],
        [[r["year"], r["n"], _pct(r.get("mean")), _pct(r.get("spy")), _pct(r.get("vs_spy"))] for r in d["A"]["by_year"]]))
    md.append("\n**Watchlist 6 Monate nach Marktzustand am Aufnahmetag**\n\n" + _table(
        ["Marktzustand", "Aufnahmen", "Ø Rendite", "Ø vs. SPY", f"je ≥ +{big} %"],
        [[MARKET_LABELS.get(r["state"], r["state"]), r["n"], _pct(r.get("mean")), _pct(r.get("vs_spy")),
          _pct(r.get("big"), 0, False)] for r in d["A"]["by_market"]]))

    md.append("## B. Ausstieg: Kurs nach jedem Verkauf\n")
    md.append(_table(["Grund", "Verkäufe", "Ø Rendite Trade", "Ø höchster Kurs 6 M danach", "danach ≥ +20 %",
                      "danach ≥ +50 %", "Ø Kurs nach 6 M", "Ø tiefster 60 T"],
                     [[exit_label(r["reason"]), r["n"], _pct(r["trade"]), _pct(r["max_6m"]), _pct(r["share_20"], 0, False),
                       _pct(r["share_50"], 0, False), _pct(r["ret_6m"]), _pct(r["min_60"])] for r in d["B"]["by_reason"]]))
    md.append("\n**Die 15 Verkäufe mit dem größten Anstieg danach**\n\n" + _table(
        ["Aktie", "Kauf", "Verkauf", "Grund", "Trade", "höchster Kurs 6 M danach", "nach 6 M"],
        [[r["symbol"], r["entry_date"], r["exit_date"], exit_label(r["reason"]), _pct(r["return_pct"]), _pct(r["max_6m"]),
          _pct(r["ret_6m"])] for r in d["B"]["top"]]))

    md.append("## C. Einstieg: Kaufsignal-Varianten auf denselben Watchlist-Aufnahmen\n")
    md.append("Jede Variante sucht in den 6 Monaten nach der Aufnahme den ersten Kauftag und hält dann 6 Monate.\n")
    md.append(_table(["Einstieg", "ausgelöst", "Aufnahmen mit Ergebnis", *hdr],
                     [[r["label"], f"{_pct(r['trig_pct'], 0, False)} ({r['triggered']})", *srow(r["label"], r)[1:]]
                      for r in d["C"]]))

    md.append("## D. Große Gewinner: Wann und wie liefen sie über das Pivot?\n")
    D = d["D"]
    if not D.get("n"):
        md.append("_keine_\n")
    else:
        md.append(_table(["Kennzahl", "Wert"], [
            [f"Watchlist-Aufnahmen mit ≥ +{big} % in 6 Monaten", D["n"]],
            ["davon in 6 Monaten über dem Pivot geschlossen", D["crossed"]],
            ["… standen schon bei der Aufnahme über dem Pivot", D["already_above"]],
            ["Median Handelstage bis zum ersten Schluss über dem Pivot", _num(D["median_days"])],
            ["… davon erst nach mehr als 21 Handelstagen (≈ 1 Monat)", D["late"]],
            ["Volumen am ersten Tag über dem Pivot: Median ggü. Ø 50 T", _pct(D["median_vol"])],
            [f"… Volumen ≥ +{d['min_vol']} % (Buchregel)", f"{D['vol_ok']} von {D['vol_n']}"],
            [f"erster Schluss über dem Pivot schon > Pivot + {d['chase_pct']} %", D["gap"]],
        ]))
    return "\n".join(md)


MARKET_LABELS = {"confirmed_uptrend": "bestätigter Aufwärtstrend", "uptrend_under_pressure": "Aufwärtstrend unter Druck",
                 "correction": "Korrektur", "rally_attempt": "Erholungsversuch"}

EXIT_LABELS = {
    "LOSS-01": "Stop-Loss (Verlustgrenze)", "LOSS-03": "enger Stop bei schwachem Markt", "LOSS-10": "Stop auf Einstand",
    "PROFIT-01": "Gewinnziel erreicht", "PROFIT-09": "Tausch gegen bessere Aktie (E1)",
    "BRK-04": "200-Tage-Linie dreht nach unten", "BRK-05": "lebt unter der 10-Wochen-Linie",
    "BRK-06": "Schluss unter 10-Wochen-Linie mit Volumen", "WEAK-05": "Rückgang vom Hoch", "WEAK-06": "RS fällt unter 70",
    "SELL-01": "größter Tagesanstieg (Climax)", "SELL-02": "höchstes Volumen (Climax)", "SELL-03": "Erschöpfungslücke",
    "SELL-04": "Climax-Lauf", "SELL-05": "Railroad Tracks", "SELL-10": "weit über der 200-Tage-Linie",
    "TIME-01": "Zeit-Ausstieg (V8)", "SWAP-01": "Tausch gegen neue Watchlist-Aktie (V11)", "BRK-30W": "Wochenschluss unter 30-Wochen-Linie (V9)",
    "ETF-01": "Mini-ETF: 30 % unter dem Hoch seit Kauf", "ETF-02": "Mini-ETF: Nachzügler gegenüber SPY",
    "B2": "Teilverkauf über 60 % Gewicht", "C3": "Notbremse (−25 % vom Hoch)", "D2": "Cash-Quote in der Korrektur",
}


def exit_label(reason: str) -> str:
    key = str(reason).split("_")[0]
    return f"{EXIT_LABELS[key]} ({key})" if key in EXIT_LABELS else str(reason)


def save_diagnosis(name: str) -> Path:
    from canslim.backtest.diagnose_html import render_html

    from canslim.backtest.engine import yield_to_live_jobs

    from canslim.backtest.forward import save_analysis

    yield_to_live_jobs()                       # nicht gleichzeitig mit dem Live-Screen (RAM)
    save_analysis(name)                        # .forward/.market.analysis.parquet (C4); ohne Screens übersprungen
    d = compute_diagnosis(name)
    runs = data_dir() / "runs"
    (runs / f"{name}.diagnose.md").write_text(render_md(d), encoding="utf-8")
    (runs / f"{name}.diagnose.json").write_text(json.dumps(d, indent=1, default=_json_default), encoding="utf-8")
    (runs / f"{name}.diagnose.html").write_text(render_html(d), encoding="utf-8")
    return runs / f"{name}.diagnose.html"

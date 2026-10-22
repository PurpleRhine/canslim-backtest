"""Diagnose eines gespeicherten Backtests, ohne ihn neu zu rechnen: `canslim report <name>`.

Beantwortet, WO die Strategie Rendite liegen lässt – getrennt nach Auswahl, Einstieg und Ausstieg:
    A  Watchlist halten: Jede Aufnahme auf die Watchlist (Tier A/B, Near Pivot/Building) ohne Verkaufsregeln
       3/6/12 Monate gehalten – im Vergleich zu allen Aktien mit RS >= 80 und zum S&P 500 (SPY). Nach Jahren
       und nach Marktzustand (prüft zugleich den Marktfilter).
    B  Kurs nach jedem Verkauf: höchster/tiefster Kurs in den 6 Monaten danach, je Verkaufsregel.
    C  Kaufsignal-Varianten: dieselben Aufnahmen mit verschiedenen Einstiegen, je 6 Monate gehalten.
    D  Große Gewinner: wann und mit welchem Volumen sie über das Pivot liefen.
Eingaben: data/runs/<name>.screens/.trades/.curves.parquet und die Kursablage (data/bars).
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

HORIZONS = {"3 M": 63, "6 M": 126, "12 M": 252}
GAP_DAYS = 30                 # neue "Aufnahme", wenn die Aktie > 30 Tage nicht auf der Liste stand
BIG_GAIN = 50                 # "großer Gewinner": +50 % in 6 Monaten


# --------------------------------------------------------------------------- Daten
def _bars(symbols, cols=("open", "close", "volume")) -> dict[str, pd.DataFrame]:
    out = {}
    d = data_dir() / "bars"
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


# --------------------------------------------------------------------------- Auswertungen
def _summary_rows(groups: list[tuple[str, pd.DataFrame]], h: str) -> list[list]:
    rows = []
    for name, df in groups:
        x = df[f"ret {h}"].dropna()
        ex = (df[f"ret {h}"] - df[f"spy {h}"]).dropna()
        if x.empty:
            rows.append([name, 0, "–", "–", "–", "–", "–", "–"])
            continue
        rows.append([name, len(x), _pct(x.mean()), _pct(x.median()), _pct((x > 0).mean() * 100, 0, False),
                     _pct((ex > 0).mean() * 100, 0, False) if len(ex) else "–", _pct(ex.mean()) if len(ex) else "–",
                     _pct((df[f"max {h}"].dropna() >= BIG_GAIN).mean() * 100, 0, False)])
    return rows


def build_diagnosis(name: str) -> tuple[str, dict]:
    runs = data_dir() / "runs"
    scr_f, tr_f, cv_f = (runs / f"{name}.screens.parquet", runs / f"{name}.trades.parquet",
                         runs / f"{name}.curves.parquet")
    if not scr_f.exists():
        raise SystemExit(f"{scr_f} fehlt – Diagnose braucht einen Backtest mit gespeicherten Screens (canslim backtest).")
    scr = pd.read_parquet(scr_f)
    scr["date"] = pd.to_datetime(scr["date"])
    trades = pd.read_parquet(tr_f) if tr_f.exists() else pd.DataFrame()
    curves = pd.read_parquet(cv_f) if cv_f.exists() else pd.DataFrame()
    market = curves["market"] if "market" in curves else pd.Series(dtype=object)
    summary: dict = {"name": name}
    md: list[str] = [f"# Diagnose {name}\n",
                     "Rechnet aus dem gespeicherten Backtest, wo Rendite liegen bleibt: bei der **Auswahl** (A), beim "
                     "**Ausstieg** (B) oder beim **Einstieg** (C, D). Gekauft wird jeweils zur Eröffnung des Folgetags; "
                     "„halten“ heißt ohne Stop und ohne Verkaufsregel. **Achtung Survivorship Bias:** Pleiten und "
                     "Übernahmen fehlen in den Kursdaten – „einfach halten“ wirkt dadurch zu gut.\n"]

    watch_rows = scr[scr["tier"].isin(["A", "B"]) & scr["timing"].isin(["near_pivot", "building"])]
    ab_rows = scr[scr["tier"].isin(["A", "B"])]
    syms = set(scr["symbol"]) | set(trades["symbol"] if len(trades) else []) | {"SPY"}
    bars = _bars(syms)
    spy = bars.get("SPY")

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
        return pd.DataFrame(recs)

    w = enrich(aufnahmen(watch_rows))
    ab = enrich(aufnahmen(ab_rows))
    # RS >= 80 allgemein: Stichprobe, damit die Diagnose schnell bleibt (gleiche Logik, zufällig 3.000 Aufnahmen)
    rs_all = aufnahmen(scr[scr["rs_rating"] >= P("canslim_params", "L_leader", "rs_rating_min", default=80)])
    rs = enrich(rs_all.sample(min(len(rs_all), 3000), random_state=1) if len(rs_all) else rs_all)

    # ---------------------------------------------------------------- A
    md.append("## A. Auswahl: Watchlist ohne Verkaufsregeln gehalten\n")
    md.append(f"Aufnahme = erster Tag einer Serie auf der Liste (neue Serie nach > {GAP_DAYS} Tagen Pause). Spalten: Ø und "
              f"Median der Rendite, Anteil im Plus, Anteil besser als SPY im selben Zeitraum, Ø Mehrrendite ggü. SPY, "
              f"Anteil mit zwischenzeitlich ≥ +{BIG_GAIN} %.\n")
    hdr = ["Liste", "Aufnahmen", "Ø Rendite", "Median", "im Plus", "besser als SPY", "Ø vs. SPY", f"je ≥ +{BIG_GAIN} %"]
    groups = [("Watchlist (Tier A/B, Near Pivot/Building)", w), ("Tier A/B (alle Timings)", ab),
              ("alle Aktien mit RS ≥ 80 (Stichprobe)", rs)]
    for h in HORIZONS:
        md.append(f"\n**Halten {h}**\n\n" + _table(hdr, _summary_rows(groups, h)))
    summary["watchlist"] = {h: {"n": int(w[f"ret {h}"].notna().sum()), "mean": float(w[f"ret {h}"].mean()),
                                "vs_spy": float((w[f"ret {h}"] - w[f"spy {h}"]).mean())} for h in HORIZONS if len(w)}
    summary["rs80"] = {h: {"mean": float(rs[f"ret {h}"].mean()), "vs_spy": float((rs[f"ret {h}"] - rs[f"spy {h}"]).mean())}
                       for h in HORIZONS if len(rs)}
    if len(w):
        by_year = []
        for y, g in w.groupby(w["date"].dt.year):
            x, s = g["ret 6 M"].dropna(), g["spy 6 M"].dropna()
            by_year.append([y, len(x), _pct(x.mean()), _pct(s.mean()), _pct((g["ret 6 M"] - g["spy 6 M"]).mean())])
        md.append("\n**Watchlist 6 Monate nach Jahr der Aufnahme**\n\n" + _table(["Jahr", "Aufnahmen", "Watchlist",
                                                                                  "SPY", "Differenz"], by_year))
        by_m = []
        for st, g in w.groupby("market"):
            x = g["ret 6 M"].dropna()
            by_m.append([st, len(x), _pct(x.mean()), _pct((g["ret 6 M"] - g["spy 6 M"]).mean()),
                         _pct((g["max 6 M"] >= BIG_GAIN).mean() * 100, 0, False)])
        md.append("\n**Watchlist 6 Monate nach Marktzustand am Aufnahmetag** – lohnt das Warten auf „bestätigt“?\n\n"
                  + _table(["Marktzustand", "Aufnahmen", "Ø Rendite", "Ø vs. SPY", f"je ≥ +{BIG_GAIN} %"], by_m))

    # ---------------------------------------------------------------- B
    md.append("## B. Ausstieg: Kurs nach jedem Verkauf\n")
    md.append("Je Verkauf (auch Teilverkauf): höchster Kurs in den 6 Monaten danach und Kurs nach 6 Monaten relativ zum "
              "Verkaufskurs; „tiefster 60 T“ zeigt, wie viel der Verkauf erspart hat.\n")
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
            recs.append({"symbol": r.symbol, "entry_date": pd.Timestamp(r.entry_date).date(), "exit_date": r.exit_date.date(),
                         "reason": r.reason_out, "return_pct": r.return_pct,
                         "max_6m": (after.iloc[:126].max() / px - 1) * 100 if len(after) else np.nan,
                         "ret_6m": (after.iloc[125] / px - 1) * 100 if len(after) > 125 else np.nan,
                         "min_60": (after.iloc[:60].min() / px - 1) * 100 if len(after) else np.nan})
        post = pd.DataFrame(recs)
    if post.empty:
        md.append("_keine Verkäufe_\n")
    else:
        rows = []
        for reason, g in post.groupby("reason"):
            rows.append([reason, len(g), _pct(g["return_pct"].mean()), _pct(g["max_6m"].mean()),
                         _pct((g["max_6m"] >= 20).mean() * 100, 0, False), _pct((g["max_6m"] >= 50).mean() * 100, 0, False),
                         _pct(g["ret_6m"].mean()), _pct(g["min_60"].mean())])
        rows.sort(key=lambda r: -r[1])
        md.append(_table(["Grund", "Verkäufe", "Ø Rendite Trade", "Ø höchster Kurs 6 M danach", "danach ≥ +20 %",
                          "danach ≥ +50 %", "Ø Kurs nach 6 M", "Ø tiefster 60 T"], rows))
        top = post.nlargest(15, "max_6m")
        md.append("\n**Die 15 Verkäufe mit dem größten Anstieg danach**\n\n" + _table(
            ["Aktie", "Kauf", "Verkauf", "Grund", "Trade", "höchster Kurs 6 M danach", "nach 6 M"],
            [[r.symbol, r.entry_date, r.exit_date, r.reason, _pct(r.return_pct), _pct(r.max_6m), _pct(r.ret_6m)]
             for r in top.itertuples()]))
        summary["post_exit"] = {k: {"n": int(len(g)), "max_6m": float(g["max_6m"].mean()),
                                    "share_50": float((g["max_6m"] >= 50).mean() * 100)}
                                for k, g in post.groupby("reason")}

    # ---------------------------------------------------------------- C
    md.append("## C. Einstieg: Kaufsignal-Varianten auf denselben Watchlist-Aufnahmen\n")
    ep = P("canslim_params", "entry", default={})
    chase = 1 + ep.get("max_chase_above_pivot_pct", 5) / 100
    min_vol = ep.get("breakout_volume_min_pct_above_avg", 40)
    md.append(f"Jede Variante sucht in den 6 Monaten nach der Aufnahme den ersten Kauftag und hält dann 6 Monate (ohne Stop). "
              f"Pivot = Pivot am Aufnahmetag. Buchregel: Schluss kreuzt das Pivot, höchstens +{(chase - 1) * 100:.0f} % "
              f"darüber, Volumen ≥ +{min_vol} %.\n")
    variants = {"sofort (Folgetag nach Aufnahme)": "now", "erster Schluss über dem Pivot": "above",
                f"Schluss kreuzt Pivot, ≤ +{(chase - 1) * 100:.0f} % (ohne Volumen)": "cross",
                f"Buchregel (+ Volumen ≥ +{min_vol} %)": "book"}
    vres = {k: [] for k in variants}
    big = []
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
        hits = {"now": r.date,
                "above": c.index[c > piv].min() if (c > piv).any() else None,
                "cross": None, "book": None}
        cross = (prev <= piv) & (c > piv) & (c <= piv * chase)
        if cross.any():
            hits["cross"] = cross.index[cross.argmax()]
            book = cross & (vol >= min_vol)
            hits["book"] = book.index[book.argmax()] if book.any() else None
        for k, code in variants.items():
            day = hits[code]
            f = forward(b, day, {"6 M": 126}) if day is not None and pd.notna(day) else {}
            s = forward(spy, day, {"6 M": 126}) if day is not None and pd.notna(day) else {}
            vres[k].append({"hit": bool(f), "ret": f.get("ret 6 M", np.nan), "spy": s.get("ret 6 M", np.nan),
                            "max": f.get("max 6 M", np.nan)})
        # D: große Gewinner (gemessen ab Aufnahme)
        f0 = forward(b, r.date, {"6 M": 126})
        if f0.get("max 6 M", 0) >= BIG_GAIN:
            above = c > piv
            first = c.index[above.argmax()] if above.any() else None
            big.append({"symbol": r.symbol, "date": r.date.date(), "max": f0["max 6 M"],
                        "days_to_pivot": int((c.index.get_loc(first))) if first is not None else None,
                        "vol_at_pivot": float(vol.loc[first]) if first is not None and pd.notna(vol.loc[first]) else np.nan,
                        "gap_over_zone": bool(first is not None and c.loc[first] > piv * chase),
                        "already_above": bool(prev.iloc[0] > piv) if len(prev) and pd.notna(prev.iloc[0]) else False})
    rows = []
    for k, lst in vres.items():
        df = pd.DataFrame(lst)
        if df.empty:
            continue
        x = df[df["hit"] & df["ret"].notna()]          # ausgelöst und 6 Monate Kursdaten danach
        rows.append([k, f"{_pct(df['hit'].mean() * 100, 0, False)} ({int(df['hit'].sum())})", len(x), _pct(x["ret"].mean()),
                     _pct(x["ret"].median()), _pct((x["ret"] > 0).mean() * 100, 0, False),
                     _pct((x["ret"] - x["spy"]).mean()), _pct((x["max"] >= BIG_GAIN).mean() * 100, 0, False)])
    md.append(_table(["Einstieg", "ausgelöst", "mit 6-M-Ergebnis", "Ø Rendite 6 M", "Median", "im Plus", "Ø vs. SPY", f"je ≥ +{BIG_GAIN} %"],
                     rows))
    summary["entry_variants"] = {r[0]: {"triggered": r[1], "n": r[2], "mean": r[3], "vs_spy": r[6]} for r in rows}

    # ---------------------------------------------------------------- D
    md.append("## D. Große Gewinner: Wann und wie liefen sie über das Pivot?\n")
    bg = pd.DataFrame(big)
    if bg.empty:
        md.append("_keine_\n")
    else:
        crossed = bg["days_to_pivot"].notna()
        v = bg.loc[crossed, "vol_at_pivot"].dropna()
        md.append(_table(["Kennzahl", "Wert"], [
            [f"Watchlist-Aufnahmen mit ≥ +{BIG_GAIN} % in 6 Monaten", len(bg)],
            ["davon in 6 Monaten über dem Pivot geschlossen", f"{int(crossed.sum())} ({_pct(crossed.mean() * 100, 0, False)})"],
            ["… standen schon bei der Aufnahme über dem Pivot", int(bg["already_above"].sum())],
            ["Median Handelstage bis zum ersten Schluss über dem Pivot", _num(bg.loc[crossed, "days_to_pivot"].median())],
            ["… davon erst nach mehr als 21 Handelstagen (≈ 1 Monat)", int((bg["days_to_pivot"] > 21).sum())],
            ["Volumen am ersten Tag über dem Pivot: Median ggü. Ø 50 T", _pct(v.median()) if len(v) else "–"],
            [f"… Anteil mit Volumen ≥ +{min_vol} % (Buchregel)", _pct((v >= min_vol).mean() * 100, 0, False) if len(v) else "–"],
            ["erster Schluss über dem Pivot schon > Pivot + 5 % (Lücke über die Kaufzone)", int(bg["gap_over_zone"].sum())],
        ]))
        summary["big_winners"] = {"n": len(bg), "crossed": int(crossed.sum()),
                                  "median_vol": float(v.median()) if len(v) else None,
                                  "share_vol_ok": float((v >= min_vol).mean() * 100) if len(v) else None}
    return "\n".join(md), summary


def save_diagnosis(name: str) -> Path:
    md, summary = build_diagnosis(name)
    runs = data_dir() / "runs"
    (runs / f"{name}.diagnose.md").write_text(md, encoding="utf-8")
    (runs / f"{name}.diagnose.json").write_text(json.dumps(summary, indent=1, default=_json_default), encoding="utf-8")
    return runs / f"{name}.diagnose.md"

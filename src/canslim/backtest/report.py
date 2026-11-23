"""Diagnose-Bericht eines Backtests: Was hat funktioniert, welche Regel und welche Schwelle aus dem Buch kostet Geld?

build_report(res, bars, cfg, meta) -> (Markdown, Kennzahlen-Dict)

Abschnitte: Ergebnis vs. S&P 500, Jahre, Investitionsquote, Trades, Ausstiege je Regel (mit Kursverlauf NACH
dem Verkauf), Einstiege nach Merkmalen (Volumen, Base-Tiefe, RS, Abstand zum Pivot …), Marktrichtung (M),
Screening-Trichter, Fondsregeln, verpasste Gewinner und automatisch erkannte Auffälligkeiten mit Vorschlägen,
welche Schwelle zu prüfen ist. Bewusst nur Beschreibung – Parameter ändert erst der Mensch.
"""

from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from canslim.config import P

MIN_N = 8                     # Mindestanzahl Trades je Gruppe für Aussagen


# --------------------------------------------------------------------------- Hilfen
def _pct(x, d: int = 1, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    txt = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return txt.replace(".", ",") + " %"


def _num(x, d: int = 0) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:,.{d}f}".replace(",", ".") if d == 0 else f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _table(headers: list[str], rows: list[list]) -> str:
    if not rows:
        return "_keine Daten_\n"
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def perf(equity: pd.Series) -> dict:
    eq = equity.dropna()
    if len(eq) < 2:
        return {}
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    ret = eq.pct_change().dropna()
    dd = eq / eq.cummax() - 1
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    vol = ret.std() * np.sqrt(252)
    # Sortino (ohne Zins): wie Sharpe, aber nur Schwankung nach unten – Wurzel aus dem Mittel von min(r, 0)² über alle Tage
    downside = float(np.sqrt((np.minimum(ret, 0) ** 2).mean()))
    # float(): bei float32-Kursen wären es numpy.float32-Werte, die json nur als Text schreibt
    return {"total_pct": float((eq.iloc[-1] / eq.iloc[0] - 1) * 100), "cagr_pct": float(cagr * 100),
            "max_dd_pct": float(dd.min() * 100), "max_dd_date": dd.idxmin().date().isoformat(),
            "vol_pct": float(vol * 100),
            "sharpe": float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else np.nan,
            "sortino": float(ret.mean() / downside * np.sqrt(252)) if downside > 0 else np.nan,
            "calmar": float(cagr / abs(dd.min())) if dd.min() < 0 else np.nan}


SPLIT = pd.Timestamp("2022-01-01")     # Gegenprobe: bis 2021 / ab 2022
LIGHTS = {"green": "🟢", "yellow": "🟡", "red": "🔴", None: "⚪"}


def _beta_alpha(eq: pd.Series, spy: pd.Series) -> tuple[float, float]:
    """Beta zum SPY (Tagesrenditen) und Alpha p. a. in Prozent: der Teil der Rendite, der nicht aus dem
    Marktrisiko kommt (Jensen, ohne Zins). Beta 1,5 heißt: fällt der SPY 20 %, fällt das Depot im Schnitt 30 %."""
    r = pd.concat([eq.pct_change(), spy.pct_change()], axis=1).dropna()
    if len(r) < 20 or r.iloc[:, 1].var() == 0:
        return np.nan, np.nan
    beta = float(r.iloc[:, 0].cov(r.iloc[:, 1]) / r.iloc[:, 1].var())
    return beta, float((r.iloc[:, 0].mean() - beta * r.iloc[:, 1].mean()) * 252 * 100)


def benchmark(equity: pd.Series, spy: pd.Series) -> dict:
    """Messlatte aus docs/FAHRPLAN.md: Vorsprung zum SPY p. a., Sharpe oder Sortino, Drawdown-Verhältnis, beide
    Zeiträume, rollierende 3 Jahre, Information Ratio, Calmar – je Kennzahl eine Ampel (green/yellow/red) und `passed`.
    Calmar ist nur Information und fließt nicht in `passed` ein."""
    eq = equity.dropna()
    spy = spy.dropna().reindex(eq.index).ffill().dropna()
    eq = eq.reindex(spy.index)
    ps, pb = perf(eq), perf(spy)
    if not ps or not pb:
        return {}
    out: dict = {"strategy": ps, "spy": pb, "excess_pa": ps["cagr_pct"] - pb["cagr_pct"]}
    ex = eq.pct_change() - spy.pct_change()
    out["info_ratio"] = float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else np.nan
    out["beta"], out["alpha_pa"] = _beta_alpha(eq, spy)
    out["dd_ratio"] = ps["max_dd_pct"] / pb["max_dd_pct"] if pb["max_dd_pct"] < 0 else np.nan
    periods = {}
    for label, m in (("bis 2021", eq.index < SPLIT), ("ab 2022", eq.index >= SPLIT)):
        if m.sum() >= 60:
            pe, pbh = perf(eq[m]), perf(spy[m])
            beta, alpha = _beta_alpha(eq[m], spy[m])
            periods[label] = {"from": eq.index[m][0].date().isoformat(), "to": eq.index[m][-1].date().isoformat(),
                              "cagr": pe["cagr_pct"], "spy_cagr": pbh["cagr_pct"],
                              "max_dd": pe["max_dd_pct"], "spy_max_dd": pbh["max_dd_pct"],
                              "beta": beta, "alpha_pa": alpha}
    out["periods"] = periods
    # rollierende 3 Jahre, monatlich versetzt: Anteil der Fenster, in denen die Strategie den SPY schlägt
    me, mb = eq.resample("ME").last(), spy.resample("ME").last()
    if len(me) > 36:
        r = (me / me.shift(36)) - (mb / mb.shift(36))
        out["rolling3y_beat_pct"] = float((r.dropna() > 0).mean() * 100)
        out["rolling3y_n"] = int(r.notna().sum())
    else:
        out["rolling3y_beat_pct"], out["rolling3y_n"] = np.nan, 0

    def light(v, green, yellow):
        return None if v is None or not np.isfinite(v) else "green" if v >= green else "yellow" if v >= yellow else "red"

    sharpe_diff = ps["sharpe"] - pb["sharpe"]       # Differenz statt Verhältnis: SPY-Sharpe kann ≤ 0 sein
    sortino_diff = ps["sortino"] - pb["sortino"]
    calmar_diff = ps["calmar"] - pb["calmar"]
    beats = [p["cagr"] > p["spy_cagr"] for p in periods.values()]
    out["lights"] = {
        "excess": light(out["excess_pa"], 2, 0),
        "sharpe": light(sharpe_diff, 0, -0.15),
        "drawdown": light(-out["dd_ratio"], -1.0, -1.2) if np.isfinite(out["dd_ratio"]) else None,
        "periods": (None if len(beats) < 2 else "green" if all(beats) else "yellow" if any(beats) else "red"),
        "rolling3y": light(out["rolling3y_beat_pct"], 60, 40),
        "sortino": light(sortino_diff, 0, -0.15),
        "calmar": light(calmar_diff, 0, -0.1),
    }
    # Sharpe ODER Sortino mindestens wie SPY (Nutzer-Entscheidung 16.11.2026): wenige große Gewinner erhöhen die
    # Schwankung nach oben, die Sharpe bestraft das, die Sortino nicht
    risk_ok = any(np.isfinite(d) and d >= 0 for d in (sharpe_diff, sortino_diff))
    out["passed"] = bool(out["excess_pa"] >= 2 and risk_ok
                         and np.isfinite(out["dd_ratio"]) and out["dd_ratio"] <= 1.2 and len(beats) == 2 and all(beats))
    out["suspicious"] = bool(out["excess_pa"] > 12 or (ps.get("sharpe") or 0) > 1.5)
    return out


def benchmark_md(bm: dict) -> str:
    """Abschnitt „Messlatte“ (Markdown) aus benchmark()."""
    if not bm:
        return ""
    L, ps, pb, pr = bm["lights"], bm["strategy"], bm["spy"], bm["periods"]
    per = " · ".join(f"{k}: {_pct(v['cagr'])} vs. {_pct(v['spy_cagr'])}" for k, v in pr.items()) or "–"
    rows = [
        [LIGHTS[L["excess"]], "Vorsprung zum SPY p. a.", _pct(bm["excess_pa"]), "≥ +2 Punkte (gut: +4 bis +6)"],
        [LIGHTS[L["sharpe"]], "Sharpe", f"{_num(ps.get('sharpe'), 2)} vs. {_num(pb.get('sharpe'), 2)}",
         "mindestens wie SPY (oder Sortino)"],
        [LIGHTS[L["sortino"]], "Sortino", f"{_num(ps.get('sortino'), 2)} vs. {_num(pb.get('sortino'), 2)}",
         "mindestens wie SPY (oder Sharpe)"],
        [LIGHTS[L["drawdown"]], "Max. Drawdown", f"{_pct(ps['max_dd_pct'])} = {_num(bm['dd_ratio'], 2)}× SPY",
         "höchstens 1,2× SPY"],
        [LIGHTS[L["periods"]], "Beide Zeiträume besser als SPY", per, "bis 2021 **und** ab 2022"],
        [LIGHTS[L["rolling3y"]], "Rollierende 3 Jahre besser als SPY",
         f"{_pct(bm['rolling3y_beat_pct'], 0, False)} von {bm['rolling3y_n']} Fenstern", "Mehrheit (≥ 60 %)"],
        [LIGHTS[L["calmar"]], "Calmar (CAGR / Max. DD)", f"{_num(ps.get('calmar'), 2)} vs. {_num(pb.get('calmar'), 2)}",
         "mindestens wie SPY (nur Information)"],
        ["", "Information Ratio", _num(bm["info_ratio"], 2), "> 0,3 gut, > 0,5 sehr gut"],
        ["", "Beta zum SPY · Alpha p. a.", f"{_num(bm['beta'], 2)} · {_pct(bm['alpha_pa'])}",
         "Alpha > 0: Rendite über das Marktrisiko hinaus"],
    ] + [["", f"… {k}", f"Beta {_num(v.get('beta'), 2)} · Alpha {_pct(v.get('alpha_pa'))}", ""] for k, v in pr.items()]
    head = ("**Messlatte erfüllt** ✅" if bm["passed"] else "**Messlatte nicht erfüllt** ❌") + \
        " (Mindestziel aus `docs/FAHRPLAN.md`: Vorsprung ≥ 2 Punkte, Sharpe oder Sortino ≥ SPY, Drawdown ≤ 1,2× SPY, beide Zeiträume)"
    if bm["suspicious"]:
        head += "\n\n⚠️ **Verdächtig gut** (Vorsprung > 12 Punkte oder Sharpe > 1,5): erst Datenfehler, Lookahead und " \
                "Überanpassung prüfen."
    return head + "\n\n" + _table(["", "Kennzahl", "Wert", "Ziel"], rows)


def _fwd(close: pd.Series | None, d, price: float, k: int) -> float:
    """Kursveränderung k Handelstage nach Datum d relativ zu price (in %)."""
    if close is None or price is None or not price or pd.isna(d):
        return np.nan
    after = close.loc[pd.Timestamp(d):]
    return (float(after.iloc[k]) / price - 1) * 100 if len(after) > k else np.nan


def round_trips(trades: pd.DataFrame) -> pd.DataFrame:
    """Teilverkäufe (Trimmen, Stop nach Trim) zu einem Trade je Einstieg zusammenfassen."""
    if trades is None or trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["exit_date"] = pd.to_datetime(t["exit_date"])
    t["cost"] = t["avg_entry"] * t["shares"]
    t["pnl"] = (t["exit_price"] - t["avg_entry"]) * t["shares"]
    rows = []
    for (sym, entry), g in t.groupby(["symbol", "entry_date"], sort=False):
        g = g.sort_values("exit_date", na_position="last")
        closed = g["exit_date"].notna().all()
        rows.append({"symbol": sym, "entry_date": pd.Timestamp(entry), "exit_date": g["exit_date"].max() if closed else pd.NaT,
                     "first_fill": g["first_fill"].iloc[0], "reason_in": g["reason_in"].iloc[0],
                     "reason_out": g["reason_out"].iloc[-1], "partial_exits": len(g) - 1,
                     "cost": g["cost"].sum(), "pnl": g["pnl"].sum(), "return_pct": g["pnl"].sum() / g["cost"].sum() * 100,
                     "closed": closed})
    rt = pd.DataFrame(rows)
    rt["hold_days"] = (rt["exit_date"] - rt["entry_date"]).dt.days
    return rt


def _bucket_table(df: pd.DataFrame, col: str, bins: list, labels: list[str]) -> tuple[list[list], list[dict]]:
    x = df[[col, "return_pct", "pnl"]].dropna(subset=[col])
    if x.empty:
        return [], []
    x = x.assign(b=pd.cut(x[col], bins=bins, labels=labels, right=False))
    rows, stats = [], []
    for lab in labels:
        g = x[x["b"] == lab]
        if g.empty:
            continue
        st = {"bucket": lab, "n": len(g), "hit": (g["return_pct"] > 0).mean() * 100, "avg": g["return_pct"].mean(),
              "med": g["return_pct"].median(), "pnl": g["pnl"].sum()}
        stats.append(st)
        rows.append([lab, st["n"], _pct(st["hit"], 0, False), _pct(st["avg"]), _pct(st["med"]), _num(st["pnl"])])
    return rows, stats


def _cat_table(df: pd.DataFrame, col: str) -> tuple[list[list], list[dict]]:
    rows, stats = [], []
    for lab, g in df.dropna(subset=[col]).groupby(col):
        st = {"bucket": str(lab), "n": len(g), "hit": (g["return_pct"] > 0).mean() * 100, "avg": g["return_pct"].mean(),
              "med": g["return_pct"].median(), "pnl": g["pnl"].sum()}
        stats.append(st)
        rows.append([lab, st["n"], _pct(st["hit"], 0, False), _pct(st["avg"]), _pct(st["med"]), _num(st["pnl"])])
    return rows, stats


# --------------------------------------------------------------------------- Bericht
def build_report(res, bars: dict[str, pd.DataFrame], cfg, meta: dict | None = None) -> tuple[str, dict]:
    meta = meta or {}
    md: list[str] = []
    summary: dict = {}
    flags: list[str] = []
    closes = {s: b["close"] for s, b in bars.items()}
    slots = int((P("implementation", "etf", "positions", default=15) if P("implementation", "strategy", default="canslim")
                 == "etf" else P("implementation", "portfolio", "max_positions", default=5)) or 5)
    stop_pct = float(P("implementation", "exit", "stop_loss_pct", default=None)
                     or P("canslim_params", "exit_loss", "max_loss_pct", default=8))
    eq = res.equity.dropna()
    start, end = eq.index[0], eq.index[-1]
    spy = closes.get("SPY", pd.Series(dtype=float)).loc[start:end]

    # ---------------------------------------------------------------- Kopf
    md.append(f"# Backtest-Bericht {start.date()} – {end.date()}\n")
    md.append(f"Erstellt {pd.Timestamp.now():%Y-%m-%d %H:%M} · Laufzeit {meta.get('runtime_min', '–')} min · "
              f"Startkapital {_num(cfg.initial_equity)} $ · Slippage {cfg.slippage_bps:.0f} bp · "
              f"Screens an Wochentagen {list(cfg.screen_weekdays)}\n")
    mk = P("implementation", "market", default={}) or {}
    md.append(f"Marktrichtung: {', '.join(mk.get('direction_indexes', []))} mit "
              f"{'Börsenvolumen (NYSE/Nasdaq aus der Kursablage)' if mk.get('volume_source') == 'exchange' else 'ETF-Volumen'}, "
              f"FTD ab +{mk.get('ftd_min_gain_pct')} %. Kaufzone: Breakout bis "
              f"{P('implementation', 'entry', 'buy_zone_days', default=1)} Tage zurück.\n")
    if meta.get("overrides"):
        md.append("**Parameter-Änderungen dieses Laufs:** " + ", ".join(f"`{o}`" for o in meta["overrides"]) + "\n")
    uni = getattr(res, "universe", {}) or {}
    md.append(f"Universum: {_num(uni.get('stocks'))} Aktien mit Kursen, davon {_num(uni.get('eligible'))} im Zeitraum "
              f"handelbar (Preis/Liquidität). Fundamentaldaten: {meta.get('fundamentals', '–')}. "
              f"Industriegruppen: {meta.get('groups', '–')}.\n")
    md.append("**Grenzen dieses Backtests:** (1) *Survivorship Bias* – Alpaca liefert nur heute aktive Aktien; Pleiten "
              "und Übernahmen fehlen, das Ergebnis ist zu optimistisch. (2) SIC-Codes sind der heutige Stand. "
              + ("(3) Börsenvolumen aus der eigenen Kursablage (nur heute gelistete Aktien) statt offizieller "
                 "NYSE/Nasdaq-Zahlen. " if mk.get("volume_source") == "exchange" else
                 "(3) Marktrichtung aus ETF-Volumen (SPY/QQQ/DIA) statt Börsenvolumen. ") +
              "(4) Ohne Claude-Review (N-Faktor, "
              "Einmaleffekte) und ohne I-Faktor (13F). (5) Ausführung zur Eröffnung, keine Teilausführungen.\n")

    # ---------------------------------------------------------------- 1. Ergebnis
    ps, pb = perf(eq), perf(spy)
    summary["strategy"], summary["spy"] = ps, pb
    md.append("## 1. Ergebnis\n")
    bm = benchmark(eq, spy) if len(spy) > 1 else {}
    summary["benchmark"] = {k: v for k, v in bm.items() if k not in ("strategy", "spy")}
    md.append(benchmark_md(bm))
    md.append(_table(["", "Strategie", "S&P 500 (SPY, Buy & Hold)"], [
        ["Endkapital", _num(eq.iloc[-1]) + " $", _num(cfg.initial_equity * spy.iloc[-1] / spy.iloc[0]) + " $" if len(spy) else "–"],
        ["Gesamtrendite", _pct(ps.get("total_pct")), _pct(pb.get("total_pct"))],
        ["Rendite p. a. (CAGR)", _pct(ps.get("cagr_pct")), _pct(pb.get("cagr_pct"))],
        ["Max. Drawdown", f"{_pct(ps.get('max_dd_pct'))} ({ps.get('max_dd_date', '–')})",
         f"{_pct(pb.get('max_dd_pct'))} ({pb.get('max_dd_date', '–')})"],
        ["Volatilität p. a.", _pct(ps.get("vol_pct"), 1, False), _pct(pb.get("vol_pct"), 1, False)],
        ["Sharpe (ohne Zins)", _num(ps.get("sharpe"), 2), _num(pb.get("sharpe"), 2)],
        ["Sortino (ohne Zins)", _num(ps.get("sortino"), 2), _num(pb.get("sortino"), 2)],
        ["Calmar (CAGR / Max. DD)", _num(ps.get("calmar"), 2), _num(pb.get("calmar"), 2)],
    ]))
    yr_s = eq.groupby(eq.index.year).agg(["first", "last"])
    yr_b = spy.groupby(spy.index.year).agg(["first", "last"]) if len(spy) else pd.DataFrame()
    rows = []
    prev_s, prev_b = None, None
    for y in yr_s.index:
        s_ret = (yr_s.loc[y, "last"] / (prev_s if prev_s else yr_s.loc[y, "first"]) - 1) * 100
        b_ret = (yr_b.loc[y, "last"] / (prev_b if prev_b else yr_b.loc[y, "first"]) - 1) * 100 if y in yr_b.index else np.nan
        prev_s, prev_b = yr_s.loc[y, "last"], (yr_b.loc[y, "last"] if y in yr_b.index else prev_b)
        rows.append([y, _pct(s_ret), _pct(b_ret), _pct(s_ret - b_ret) if np.isfinite(b_ret) else "–"])
    md.append("\n**Jahre** (erstes Jahr ab Start)\n\n" + _table(["Jahr", "Strategie", "SPY", "Differenz"], rows))
    # Zwei Hälften: Regeln, die nur in einer Hälfte funktionieren, sind wahrscheinlich überangepasst
    hrows = [[f"{k} ({v['from']} – {v['to']})", _pct(v["cagr"]), _pct(v["spy_cagr"]), _pct(v["max_dd"]),
              _pct(v["spy_max_dd"])] for k, v in bm.get("periods", {}).items()]
    if len(hrows) == 2:
        md.append("\n**Zwei Zeiträume** (Gegenprobe: eine gute Regel hilft in beiden)\n\n" + _table(
            ["Zeitraum", "Strategie p. a.", "SPY p. a.", "Max. DD Strategie", "Max. DD SPY"], hrows))

    cash = getattr(res, "cash", None)
    npos = getattr(res, "positions", None)
    if cash is not None and len(cash):
        invested = (1 - cash.reindex(eq.index) / eq) * 100
        summary["invested_avg_pct"] = float(invested.mean())
        md.append(f"\n**Investitionsquote:** Ø {_pct(invested.mean(), 0, False)} · Tage mit 0 Positionen: "
                  f"{_pct((npos == 0).mean() * 100, 0, False)} · mit {slots} Positionen (voll): "
                  f"{_pct((npos >= slots).mean() * 100, 0, False)} · "
                  f"Ø Positionen {_num(npos.mean(), 1)}\n")

    # ---------------------------------------------------------------- 2. Trades
    rt = round_trips(res.trades)
    closed = rt[rt["closed"]] if len(rt) else rt
    md.append("## 2. Trades\n")
    if closed.empty:
        md.append("_Keine abgeschlossenen Trades – siehe Trichter (Abschnitt 6), woran es scheitert._\n")
        flags.append("**Keine Trades:** Die Kaufregeln greifen im Zeitraum nie. Engpass im Trichter (Abschnitt 6) prüfen.")
    else:
        win, loss = closed[closed["return_pct"] > 0], closed[closed["return_pct"] <= 0]
        pf_ = win["pnl"].sum() / abs(loss["pnl"].sum()) if len(loss) and loss["pnl"].sum() else np.nan
        wl = win["return_pct"].mean() / abs(loss["return_pct"].mean()) if len(win) and len(loss) else np.nan
        summary["trades"] = {"n": len(closed), "hit_pct": len(win) / len(closed) * 100, "avg_win": win["return_pct"].mean(),
                             "avg_loss": loss["return_pct"].mean(), "win_loss_ratio": wl, "profit_factor": pf_}
        md.append(_table(["Kennzahl", "Wert", "Buch / Ziel"], [
            ["Abgeschlossene Trades", len(closed), ""],
            ["Offene Positionen am Ende", int((~rt["closed"]).sum()), ""],
            ["Trefferquote", _pct(len(win) / len(closed) * 100, 0, False), "bei CAN SLIM oft 40–50 %"],
            ["Ø Gewinn / Ø Verlust", f"{_pct(win['return_pct'].mean())} / {_pct(loss['return_pct'].mean())}", "Ziel ~3:1 (PROFIT-01)"],
            ["Gewinn-/Verlust-Verhältnis", _num(wl, 2), "≥ 3"],
            ["Profit Factor (Σ Gewinne / Σ Verluste)", _num(pf_, 2), "> 1,5"],
            ["Ø Haltedauer Gewinner / Verlierer", f"{_num(win['hold_days'].mean())} / {_num(loss['hold_days'].mean())} Tage", "Verlierer kurz halten"],
            ["Verluste schlechter als −10 %", f"{int((closed['return_pct'] < -10).sum())} ({_pct((closed['return_pct'] < -10).mean() * 100, 0, False)})",
             "LOSS-05: nie > 10 %"],
        ]))
        bins = [-np.inf, -10, -8, -5, 0, 10, 20, 50, 100, np.inf]
        labels = ["< −10", "−10…−8", "−8…−5", "−5…0", "0…10", "10…20", "20…50", "50…100", "> 100"]
        dist = pd.cut(closed["return_pct"], bins=bins, labels=labels).value_counts().reindex(labels)
        md.append("\n**Verteilung der Trade-Renditen (%)**\n\n" + _table(labels, [[int(v) for v in dist.values]]))
        if summary["trades"]["avg_loss"] < -(stop_pct + 0.5):
            flags.append(f"**Ø Verlust {_pct(summary['trades']['avg_loss'])}** liegt unter dem {stop_pct:g}-%-Stop: Kurslücken "
                         "über Nacht oder Slippage – Stop-Ausführung bzw. Kauf vor Quartalszahlen (E3) prüfen.")
        if np.isfinite(wl) and wl < 2:
            flags.append(f"**Gewinn/Verlust-Verhältnis {_num(wl, 2)}** liegt deutlich unter dem Buchziel 3:1 – "
                         "Gewinner werden zu früh verkauft (siehe PROFIT-01 im Abschnitt 3) oder Verluste zu spät begrenzt.")

    # ---------------------------------------------------------------- 3. Ausstiege
    md.append("## 3. Ausstiege je Regel\n")
    md.append("„Danach“ = Kurs 20 bzw. 60 Handelstage nach dem Verkauf relativ zum Verkaufskurs. Steigt eine Aktie nach "
              "einem Stop im Schnitt deutlich weiter, war der Ausstieg zu früh (Stop zu eng oder Kauf zu früh); fällt sie "
              "nach einem Gewinnverkauf weiter, war der Verkauf richtig.\n")
    t = res.trades.copy() if res.trades is not None else pd.DataFrame()
    exit_stats = {}
    if not t.empty and t["exit_date"].notna().any():
        t = t[t["exit_date"].notna()].copy()
        t["exit_date"] = pd.to_datetime(t["exit_date"])
        t["pnl"] = (t["exit_price"] - t["avg_entry"]) * t["shares"]
        t["hold"] = (t["exit_date"] - pd.to_datetime(t["entry_date"])).dt.days
        t["after20"] = [_fwd(closes.get(r.symbol), r.exit_date, r.exit_price, 20) for r in t.itertuples()]
        t["after60"] = [_fwd(closes.get(r.symbol), r.exit_date, r.exit_price, 60) for r in t.itertuples()]
        t["rule"] = t["reason_out"].str.extract(r"^([A-Z]+[0-9]*-?\d*|B2|D2)", expand=False).fillna(t["reason_out"])
        rows = []
        for reason, g in t.groupby("reason_out"):
            st = {"n": len(g), "avg": g["return_pct"].mean(), "pnl": g["pnl"].sum(), "hold": g["hold"].mean(),
                  "after20": g["after20"].mean(), "after60": g["after60"].mean(),
                  "up20": (g["after20"] > 0).mean() * 100}
            exit_stats[reason] = st
            rows.append([reason, st["n"], _pct(st["avg"]), _num(st["pnl"]), _num(st["hold"]), _pct(st["after20"]),
                         _pct(st["after60"]), _pct(st["up20"], 0, False)])
        rows.sort(key=lambda r: -r[1])
        md.append(_table(["Grund", "Anzahl", "Ø Rendite", "Σ P&L $", "Ø Tage", "danach 20 T", "danach 60 T",
                          "höher nach 20 T"], rows))
        summary["exits"] = exit_stats
        stops = t[t["reason_out"].str.startswith(("LOSS-01", "LOSS-03"))]
        if len(stops) >= MIN_N:
            up = (stops["after20"] > 0).mean() * 100
            rec = (stops["after60"] > abs(stops["return_pct"])).mean() * 100
            if stops["after60"].mean() > 5 or up > 55:
                flags.append(f"**Stops (LOSS-01/03):** {len(stops)} Stop-Verkäufe; {_pct(up, 0, False)} lagen 20 Tage "
                             f"später höher, Ø {_pct(stops['after60'].mean())} nach 60 Tagen; bei {_pct(rec, 0, False)} hätte "
                             f"das Halten den Verlust mehr als ausgeglichen. Kandidaten: Stop {stop_pct:g} % weiter "
                             "fassen, Stop erst auf Schlusskurs-Basis, oder Kauf erst bei stärkerem Breakout-Volumen.")
        prof = t[t["reason_out"].str.startswith("PROFIT-01")]
        if len(prof) >= MIN_N and prof["after60"].mean() > 8:
            flags.append(f"**Gewinnziel PROFIT-01 (+20–25 %):** nach {len(prof)} Verkäufen stiegen die Aktien in 60 Tagen "
                         f"im Schnitt weiter um {_pct(prof['after60'].mean())}. Kandidaten: Gewinnziel höher, nur Teilverkauf "
                         "am Ziel, oder 8-Wochen-Regel schon ab +15 %.")
        for code in ("WEAK-06", "BRK-06", "BRK-05", "SELL-0", "BRK-04"):
            g = t[t["reason_out"].str.startswith(code)]
            if len(g) >= MIN_N and g["after60"].mean() > 10:
                flags.append(f"**{code}:** {len(g)} Verkäufe, danach Ø {_pct(g['after60'].mean())} in 60 Tagen – "
                             "das Signal verkauft Gewinner zu früh; Schwelle prüfen.")
    else:
        md.append("_keine Verkäufe_\n")

    # ---------------------------------------------------------------- 4. Einstiege nach Merkmalen
    md.append("## 4. Einstiege nach Merkmalen\n")
    md.append("Jede Zeile: Trades, deren Einstieg in diese Gruppe fiel (abgeschlossene Trades; Merkmale aus dem letzten "
              "Screen vor dem Kauf). Hier zeigt sich, ob eine Buchschwelle (z. B. Volumen +40 %, Base-Tiefe ≤ 33 %, RS ≥ 80) "
              "die Gewinner von den Verlierern trennt.\n")
    entry_stats: dict[str, list] = {}
    feat = _entry_features(closed, res, bars)
    if feat.empty:
        md.append("_keine Trades_\n")
    else:
        dims = [
            ("Breakout-Volumen ggü. Ø 50 Tage (%)", "breakout_vol", [40, 60, 100, 200, np.inf], ["40–60", "60–100", "100–200", "> 200"], "BUY Volumen ≥ +40 %"),
            ("Kauf über dem Pivot (%)", "above_pivot", [-np.inf, 1, 3, 5, np.inf], ["< 1", "1–3", "3–5", "> 5"], "BUY-04 ≤ 5 %"),
            ("Base-Tiefe (%)", "base_depth", [0, 15, 25, 35, np.inf], ["< 15", "15–25", "25–35", "≥ 35"], "12–33 %"),
            ("Base-Dauer (Wochen)", "base_weeks", [0, 10, 20, 35, np.inf], ["< 10", "10–20", "20–35", "≥ 35"], "≥ 7 Wochen"),
            ("RS Rating", "rs", [80, 85, 90, 95, 100], ["80–85", "85–90", "90–95", "95–99"], "L-01 ≥ 80/85"),
            ("EPS letztes Quartal ggü. Vorjahr (%)", "eps_q", [-np.inf, 25, 50, 100, np.inf], ["< 25", "25–50", "50–100", "≥ 100"], "C-02 ≥ 18–25 %"),
            ("Gruppenrang (Perzentil, 0 = beste)", "group_pct", [0, 10, 30, 70, 101], ["Top 10 %", "10–30 %", "30–70 %", "untere 30 %"], "G-02 Top-Gruppen"),
        ]
        for title, col, bins, labels, book in dims:
            rows, stats = _bucket_table(feat, col, bins, labels)
            entry_stats[col] = stats
            md.append(f"\n**{title}** · Buch: {book}\n\n" + _table(["Gruppe", "Trades", "Treffer", "Ø Rendite", "Median",
                                                                    "Σ P&L $"], rows))
            _flag_buckets(flags, title, stats)
        rows, stats = _bucket_table(feat, "zone_days", [0, 1, 3, 6], ["am Breakout-Tag", "1–2 Tage danach",
                                                                       "3–5 Tage danach"])
        entry_stats["zone_days"] = stats
        md.append("\n**Kauf nach dem Breakout (E1 Kaufzone)** · Buch: BUY-04 Kauf bis 5 % über Pivot\n\n" + _table(
            ["Gruppe", "Trades", "Treffer", "Ø Rendite", "Median", "Σ P&L $"], rows))
        for title, col in (("Tier beim Kauf", "tier"), ("Base-Typ", "base_type"), ("Einstiegsart", "reason_in"),
                           ("Marktzustand am Signaltag", "market"),
                           ("A-01 erfüllt über (F1: rising / one_down_year / turnaround / ipo)", "a01_path"),
                           ("A-05 erfüllt über (F2: roe / negative_equity / pretax_margin)", "a05_path")):
            rows, stats = _cat_table(feat, col)
            entry_stats[col] = stats
            md.append(f"\n**{title}**\n\n" + _table(["Gruppe", "Trades", "Treffer", "Ø Rendite", "Median", "Σ P&L $"], rows))
    summary["entries"] = entry_stats

    # ---------------------------------------------------------------- 5. Marktrichtung
    md.append("## 5. Marktrichtung (M)\n")
    states = res.market_states
    if states is not None and len(states) and len(spy):
        nxt = spy.pct_change().shift(-1)                       # Zustand nach Schluss -> Rendite des Folgetags
        rows = []
        mstats = {}
        for st_name, g in nxt.groupby(states.reindex(nxt.index)):
            ann = ((1 + g.dropna()).prod() ** (252 / max(len(g.dropna()), 1)) - 1) * 100
            mstats[st_name] = {"days_pct": len(g) / len(nxt) * 100, "spy_ann_pct": ann}
            rows.append([st_name, _pct(len(g) / len(nxt) * 100, 0, False), _pct(ann)])
        md.append("SPY-Rendite (annualisiert) an den Tagen nach jedem Zustand – zeigt, ob der Filter die schlechten "
                  "Phasen trifft:\n\n" + _table(["Zustand", "Anteil Tage", "SPY p. a. in diesem Zustand"], rows))
        summary["market"] = mstats
        ev = pd.DataFrame(getattr(res, "market_events", []) or [])
        if not ev.empty:
            rows = []
            for typ, label in (("follow_through_day", "Follow-Through Day"), ("market_in_correction", "Korrektur-Signal")):
                e = ev[ev["type"] == typ]
                if e.empty:
                    continue
                f20 = [_fwd(closes.get("SPY"), d, float(closes["SPY"].loc[:d].iloc[-1]), 20) for d in e["date"]]
                f60 = [_fwd(closes.get("SPY"), d, float(closes["SPY"].loc[:d].iloc[-1]), 60) for d in e["date"]]
                rows.append([label, len(e), _pct(np.nanmean(f20)), _pct(np.nanmean(f60)),
                             _pct(np.mean(np.array(f20) > 0) * 100, 0, False)])
            md.append("\n" + _table(["Signal", "Anzahl", "SPY danach 20 T", "SPY danach 60 T", "Anteil SPY höher nach 20 T"], rows))
        corr = mstats.get("correction", {})
        if corr.get("days_pct", 0) > 35 and corr.get("spy_ann_pct", 0) > 5:
            flags.append(f"**Marktfilter:** {_pct(corr['days_pct'], 0, False)} der Tage im Zustand Korrektur, SPY stieg in "
                         f"diesen Phasen aber {_pct(corr['spy_ann_pct'])} p. a. – der Filter ist zu vorsichtig. Kandidaten: "
                         "FTD-Mindestanstieg (1,7 %), Distribution-Schwelle (5 Tage), Index-Volumen aus Börsenvolumen statt ETFs.")
    else:
        md.append("_keine Daten_\n")

    # ---------------------------------------------------------------- 6. Trichter
    md.append("## 6. Screening-Trichter\n")
    funnel, must = _funnel(res.screens)
    summary["funnel"] = funnel
    if funnel:
        md.append(f"Durchschnitt je Screen über {funnel['screens']} Screens (Zeilen = Aktien im Universum mit RS ≥ 80):\n\n")
        md.append(_table(["Stufe", "Ø Aktien je Screen"], [
            ["RS ≥ 80 (im Universum)", _num(funnel["rs80"], 1)],
            ["C/A nicht verfehlt", _num(funnel["ca_ok"], 1)],
            ["mit fertiger Base", _num(funnel["base"], 1)],
            ["Tier A/B", _num(funnel["tier_ab"], 1)],
            ["Tier A/B nahe Pivot / Building (Watchlist)", _num(funnel["watch"], 1)],
            ["Kaufkandidat (Watchlist + Markt bestätigt)", _num(funnel["buy_cand"], 2)],
            ["Screens ganz ohne Watchlist-Aktie", _pct(funnel["empty_watch_pct"], 0, False)],
        ]))
        md.append("\n**Woran Aktien mit RS ≥ 80 scheitern (MUST-Regeln, Anteil der Zeilen)**\n\n" + _table(
            ["Regel", "verfehlt", "Daten fehlen"],
            [[k, _pct(v.get("failed", 0), 0, False), _pct(v.get("missing", 0), 0, False)] for k, v in must.items()]))
        top = max(must.items(), key=lambda kv: kv[1].get("failed", 0) + kv[1].get("missing", 0), default=None)
        if funnel["watch"] < 3 and top:
            flags.append(f"**Engpass Watchlist:** im Schnitt nur {_num(funnel['watch'], 1)} Aktien je Screen auf der Watchlist; "
                         f"häufigster Ausschluss: {top[0]} ({_pct(top[1].get('failed', 0) + top[1].get('missing', 0), 0, False)} "
                         "der Aktien mit RS ≥ 80). Schwelle bzw. Datenlage dieser Regel prüfen.")
    else:
        md.append("_keine Screens_\n")

    # ---------------------------------------------------------------- 7. Fondsregeln
    md.append("## 7. Fondsregeln und Orders\n")
    ev = [e for day in (res.journal or []) for e in day["events"]]
    c = Counter(e["type"] for e in ev)
    buy_reasons = Counter(e.get("reason") for e in ev if e["type"] == "buy_order")
    sell_reasons = Counter(e.get("reason") for e in ev if e["type"] == "sell")
    summary["events"] = dict(c)
    md.append(_table(["Ereignis", "Anzahl", "Bedeutung"], [
        ["Kauforders Breakout / Tausch / Rückkauf", f"{buy_reasons.get('breakout', 0)} / {buy_reasons.get('swap', 0)} / "
                                                   f"{buy_reasons.get('reentry', 0)}", "A1, E1, E2"],
        ["Nachkauf-Orders", sum(v for k, v in buy_reasons.items() if str(k).startswith("pyramid")), "A3"],
        ["Kauforders nicht ausgeführt (Limit nicht erreicht)", c.get("buy_expired", 0), "Kurs öffnete > 5 % über Pivot"],
        ["Kein Platz / kein Cash / Gruppe voll", f"{c.get('skipped_no_slot', 0)} / {c.get('skipped_no_cash', 0)} / "
                                                f"{c.get('skipped_group_limit', 0)}", "A2, A1, A6"],
        ["Trimmen über 60 %", c.get("trim", 0), "B2"],
        ["Verkäufe Cash-Quote Korrektur", sell_reasons.get("D2_cash_quota", 0), "D2"],
        ["Tausch-Verkäufe", sell_reasons.get("PROFIT-09_swap", 0), "E1"],
        ["Kill-Switch ausgelöst", c.get("kill_switch", 0), "C3"],
        ["Warnungen (SELL-01/02/10, WEAK-05)", c.get("warning", 0), "nur Hinweis"],
    ]))
    if buy_reasons.get("breakout", 0) and c.get("buy_expired", 0) / max(buy_reasons.get("breakout", 0), 1) > 0.3:
        flags.append(f"**{c.get('buy_expired', 0)} von {buy_reasons.get('breakout', 0)} Kauforders** wurden nicht ausgeführt "
                     "(Eröffnung über Pivot + 5 %). Breakouts laufen oft über Nacht davon – Kauf am Folgetag innerhalb der "
                     "Kaufzone zulassen oder Limit prüfen.")
    if c.get("skipped_no_slot", 0) + c.get("skipped_no_cash", 0) > 2 * max(buy_reasons.get("breakout", 0), 1):
        flags.append("**Viele Breakouts ohne Platz/Cash** – das Konto war meist voll. Rangfolge (A4) und Tausch (E1) "
                     "entscheiden über die Qualität; Abschnitt 4 zeigt, ob die gekauften die besseren waren.")
    if c.get("kill_switch", 0):
        if P("implementation", "portfolio", "kill_switch_auto_resume", default=False):
            flags.append(f"**Kill-Switch (C3) hat {c.get('kill_switch', 0)}× ausgelöst** – Käufe ruhten jeweils bis zum "
                         "nächsten bestätigten Aufwärtstrend (V6).")
        else:
            flags.append("**Kill-Switch (C3) hat ausgelöst** – danach wurde bis zum Ende nichts mehr gekauft. Im Backtest "
                         "gibt es kein `resume`; das Ergebnis danach ist nur noch das Auslaufen der Positionen.")

    # ---------------------------------------------------------------- 8. Größte Gewinner/Verlierer
    md.append("## 8. Größte Gewinner und Verlierer\n")
    if not closed.empty:
        cols = ["symbol", "entry_date", "exit_date", "return_pct", "pnl", "hold_days", "reason_in", "reason_out"]

        def rows_of(df):
            return [[r.symbol, r.entry_date.date(), r.exit_date.date(), _pct(r.return_pct), _num(r.pnl), r.hold_days,
                     r.reason_in, r.reason_out] for r in df[cols].itertuples()]
        hdr = ["Aktie", "Kauf", "Verkauf", "Rendite", "P&L $", "Tage", "Einstieg", "Ausstieg"]
        md.append("**Top 10**\n\n" + _table(hdr, rows_of(closed.nlargest(10, "return_pct"))))
        md.append("\n**Flop 10**\n\n" + _table(hdr, rows_of(closed.nsmallest(10, "return_pct"))))

    # ---------------------------------------------------------------- 9. Verpasste Gewinner
    md.append("## 9. Verpasste Gewinner\n")
    missed = _missed(res, closes, rt, bars)
    summary["missed_count"] = len(missed)
    if missed:
        md.append("Aktien, die als Tier A/B auf der Watchlist standen und danach binnen 6 Monaten ≥ 50 % stiegen, aber nicht "
                  "gekauft wurden – mit dem wahrscheinlichen Grund:\n\n")
        md.append(_table(["Aktie", "Watchlist ab", "max. danach", "Anteil Tage Markt bestätigt", "Grund"],
                         [[m["symbol"], m["date"], _pct(m["max_gain"], 0), _pct(m["confirmed_pct"], 0, False), m["reason"]]
                          for m in missed[:20]]))
        why = Counter(m["reason"] for m in missed)
        md.append("\nGründe insgesamt: " + ", ".join(f"{k}: {v}" for k, v in why.most_common()) + "\n")
        no_sig = sum(v for k, v in why.items() if k.startswith("kein Kaufsignal"))
        if no_sig >= max(5, len(missed) // 2):
            top = max(((k, v) for k, v in why.items() if k.startswith("kein Kaufsignal")), key=lambda kv: kv[1])
            flags.append(f"**Verpasste Gewinner:** {no_sig} von {len(missed)} großen Läufen ohne Kaufsignal; häufigster "
                         f"Grund „{top[0].split(': ', 1)[-1]}“ ({top[1]}×). Je nach Grund: Volumen-Schwelle, Länge der "
                         "Kaufzone (implementation.entry.buy_zone_days) oder Pivot-Erkennung prüfen.")
    else:
        md.append("_keine gefunden_\n")

    # ---------------------------------------------------------------- 10. Auffälligkeiten
    md.append("## 10. Auffälligkeiten und Vorschläge\n")
    md.append("Automatisch erkannt (Mindestgröße je Gruppe: %d Trades). Das sind Hypothesen für den nächsten Backtest, "
              "keine Beweise – vor jeder Änderung mit einem zweiten Zeitraum gegenprüfen.\n\n" % MIN_N)
    md.append("\n".join(f"- {f}" for f in flags) + "\n" if flags else "_keine Auffälligkeiten erkannt_\n")
    summary["flags"] = flags
    md.append("\n## Parameter dieses Laufs\n\n```json\n" + json.dumps({
        "universe": P("implementation", "universe"), "market": P("implementation", "market"),
        "fundamentals": P("implementation", "fundamentals"), "entry": P("implementation", "entry"),
        "portfolio": P("implementation", "portfolio"), "exit": P("implementation", "exit"),
        "entry_book": P("canslim_params", "entry"), "exit_loss_book": P("canslim_params", "exit_loss"),
    }, indent=1, default=str) + "\n```\n")
    return "\n".join(md), summary


# --------------------------------------------------------------------------- Teilauswertungen
def _flag_buckets(flags: list[str], title: str, stats: list[dict]) -> None:
    ok = [s for s in stats if s["n"] >= MIN_N]
    if len(ok) < 2:
        return
    best, worst = max(ok, key=lambda s: s["avg"]), min(ok, key=lambda s: s["avg"])
    if best["avg"] - worst["avg"] >= 5:
        flags.append(f"**{title}:** Gruppe „{best['bucket']}“ Ø {_pct(best['avg'])} ({best['n']} Trades, Treffer "
                     f"{_pct(best['hit'], 0, False)}) vs. „{worst['bucket']}“ Ø {_pct(worst['avg'])} ({worst['n']} Trades). "
                     "Schwelle in Richtung der besseren Gruppe prüfen.")


def _entry_features(closed: pd.DataFrame, res, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if closed is None or closed.empty or not res.screens:
        return pd.DataFrame()
    scr = pd.concat([df.assign(date=d) for d, df in res.screens.items() if df is not None and not df.empty],
                    ignore_index=True)
    if scr.empty:
        return pd.DataFrame()
    scr = scr.sort_values("date")
    idx = bars["SPY"].index if "SPY" in bars else None
    states = res.market_states
    zone = {}                                         # (Symbol, Signaltag) -> Tage seit Breakout beim Kaufauftrag
    for day in res.journal or []:
        for e in day["events"]:
            if e["type"] == "buy_order" and e.get("reason") == "breakout":
                zone[(e["symbol"], pd.Timestamp(day["date"]))] = e.get("days_since_breakout")
    out = []
    for r in closed.itertuples():
        sig = idx[idx < r.entry_date][-1] if idx is not None and (idx < r.entry_date).any() else r.entry_date
        rows = scr[(scr["symbol"] == r.symbol) & (scr["date"] <= sig)]
        row = rows.iloc[-1] if len(rows) else None
        b = bars.get(r.symbol)
        vol = np.nan
        if b is not None and sig in b.index:
            v = b["volume"]
            avg = v.rolling(50, min_periods=50).mean().shift(1)
            vol = (v.loc[sig] / avg.loc[sig] - 1) * 100 if pd.notna(avg.loc[sig]) and avg.loc[sig] else np.nan
        fm = row["fund_metrics"] if row is not None and isinstance(row.get("fund_metrics"), dict) else {}
        gpct = (row["group_rank"] - 1) / max(row["group_count"] - 1, 1) * 100 \
            if row is not None and pd.notna(row.get("group_rank")) and pd.notna(row.get("group_count")) else np.nan
        pivot = row["pivot"] if row is not None else np.nan
        out.append({"return_pct": r.return_pct, "pnl": r.pnl, "breakout_vol": vol,
                    "above_pivot": (r.first_fill / pivot - 1) * 100 if pd.notna(pivot) and pivot else np.nan,
                    "base_depth": row["base_depth_pct"] if row is not None else np.nan,
                    "base_weeks": row["base_weeks"] if row is not None else np.nan,
                    "rs": row["rs_rating"] if row is not None else np.nan,
                    "eps_q": fm.get("eps_q_growth_last", np.nan),
                    "group_pct": gpct, "tier": row["tier"] if row is not None else None,
                    "base_type": row["base_type"] if row is not None else None, "reason_in": r.reason_in,
                    "market": states.loc[:sig].iloc[-1] if states is not None and len(states.loc[:sig]) else None,
                    "a01_path": fm.get("a01_path") or "–", "a05_path": fm.get("a05_path") or "–",
                    "zone_days": zone.get((r.symbol, sig))})
    df = pd.DataFrame(out)
    for c in ("breakout_vol", "above_pivot", "base_depth", "base_weeks", "rs", "eps_q", "group_pct", "zone_days"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _funnel(screens: dict) -> tuple[dict, dict]:
    if not screens:
        return {}, {}
    rows, must = [], Counter()
    missing = Counter()
    total = 0
    for d, df in screens.items():
        if df is None or df.empty:
            rows.append({"rs80": 0, "ca_ok": 0, "base": 0, "tier_ab": 0, "watch": 0, "buy_cand": 0})
            continue
        mf = df["must_failed"].map(lambda v: v if isinstance(v, list) else [])
        mm = df["must_missing"].map(lambda v: v if isinstance(v, list) else [])
        ca_ok = ~(mf.map(lambda v: bool({"C-02", "A-01", "A-05"} & set(v))) | mm.map(lambda v: bool({"C-02", "A-01", "A-05"} & set(v))))
        ab = df["tier"].isin(["A", "B"])
        rows.append({"rs80": len(df), "ca_ok": int(ca_ok.sum()), "base": int((df["timing"] != "no_base").sum()),
                     "tier_ab": int(ab.sum()), "watch": int((ab & df["timing"].isin(["near_pivot", "building"])).sum()),
                     "buy_cand": int(df["buy_candidate"].sum()) if "buy_candidate" in df else 0})
        total += len(df)
        for v in mf:
            must.update(v)
        for v in mm:
            missing.update(v)
    f = pd.DataFrame(rows)
    funnel = {k: float(f[k].mean()) for k in f.columns}
    funnel["screens"] = len(f)
    funnel["empty_watch_pct"] = float((f["watch"] == 0).mean() * 100)
    keys = sorted(set(must) | set(missing), key=lambda k: -(must[k] + missing[k]))
    return funnel, {k: {"failed": must[k] / total * 100 if total else 0, "missing": missing[k] / total * 100 if total else 0}
                    for k in keys}


def _breakout_days(bars: pd.DataFrame | None, pivot: float, start, until) -> tuple[list[pd.Timestamp], str]:
    """Tage im Fenster, an denen das Kaufsignal (bases.buy_zone_signal, wie im Lauf) für diesen Pivot ausgelöst
    hätte – und ohne Signal der genaue Grund (R1)."""
    from canslim.screen.bases import buy_zone_signal
    from canslim.screen.technicals import add_indicators

    if bars is None or not pd.notna(pivot):
        return [], "keine Kursdaten"
    pivot = float(pivot)
    ind = add_indicators(bars.loc[: until].astype("float64"))
    days = [d for d in ind.loc[start:until].index if buy_zone_signal(ind.loc[:d], pivot) is not None]
    if days:
        return days, ""
    w = ind.loc[start:until]
    ep = P("canslim_params", "entry", default={})
    chase = 1 + ep.get("max_chase_above_pivot_pct", 5) / 100
    min_vol = ep.get("breakout_volume_min_pct_above_avg", 40)
    before = ind.loc[:start]
    if len(before) >= 2 and float(before["close"].iloc[-1]) > pivot:
        return [], "stand beim Screen schon über dem Pivot (Breakout davor)"
    if not (w["close"] > pivot).any():
        return [], "nie über dem Pivot geschlossen"
    prev = ind["close"].shift(1).loc[start:until]
    cross = w[(prev <= pivot) & (w["close"] > pivot)]
    if len(cross) and (cross["vol_pct_vs_avg"] < min_vol).all():
        return [], f"über dem Pivot, aber Volumen < +{min_vol:.0f} %"
    if len(cross) and (cross["close"] > pivot * chase).all():
        return [], "über die Kaufzone gesprungen (> Pivot + 5 %)"
    return [], "anderer Grund (Pivot verschoben, Rückfall unter Pivot)"


def _missed(res, closes: dict[str, pd.Series], rt: pd.DataFrame, bars: dict[str, pd.DataFrame] | None = None,
            horizon: int = 126, min_gain: float = 50) -> list[dict]:
    if not res.screens:
        return []
    bought = rt.groupby("symbol")["entry_date"].apply(list).to_dict() if len(rt) else {}
    events_by_sym: dict[str, list[tuple]] = {}
    for day in res.journal or []:
        for e in day["events"]:
            events_by_sym.setdefault(e.get("symbol"), []).append((day["date"], e["type"]))
    states = res.market_states
    seen: dict[str, pd.Timestamp] = {}
    out = []
    for d in sorted(res.screens):
        df = res.screens[d]
        if df is None or df.empty:
            continue
        w = df[df["tier"].isin(["A", "B"]) & df["timing"].isin(["near_pivot", "building"])]
        for sym, pivot in zip(w["symbol"], w["pivot"]):
            if sym in seen and (d - seen[sym]).days < 90:
                continue
            seen[sym] = d
            c = closes.get(sym)
            if c is None:
                continue
            fut = c.loc[d:].iloc[1: horizon + 1]
            if fut.empty:
                continue
            gain = (fut.max() / float(c.loc[:d].iloc[-1]) - 1) * 100
            if gain < min_gain:
                continue
            until = fut.index[-1]
            if any(d <= e <= until for e in bought.get(sym, [])):
                continue
            ev = [t for (dd, t) in events_by_sym.get(sym, []) if d <= dd <= until]
            st = states.loc[d:until] if states is not None else pd.Series(dtype=object)
            conf = (st == "confirmed_uptrend").mean() * 100 if len(st) else np.nan
            # Signal-Tage nur bis zum nächsten Screen prüfen (danach gilt ggf. ein neuer Pivot)
            sig_until = min(until, d + pd.Timedelta(days=30))
            bo, why = _breakout_days((bars or {}).get(sym), pivot, d, sig_until)
            bo_conf = [x for x in bo if states is not None and len(states.loc[:x])
                       and states.loc[:x].iloc[-1] == "confirmed_uptrend"]
            if "skipped_no_slot" in ev:
                reason = "kein Platz (Portfolio voll)"
            elif "skipped_no_cash" in ev:
                reason = "kein Cash"
            elif "skipped_group_limit" in ev:
                reason = "Gruppe voll (A6)"
            elif "buy_expired" in ev:
                reason = "Kauforder nicht ausgeführt (Gap)"
            elif bo and not bo_conf:
                reason = "Breakout bei unbestätigtem Markt"
            elif not bo:
                reason = f"kein Kaufsignal: {why}"
            else:
                reason = "Breakout erkannt, nicht gekauft (Rangfolge/Daten)"
            out.append({"symbol": sym, "date": d.date().isoformat(), "max_gain": gain, "confirmed_pct": conf,
                        "reason": reason})
    return sorted(out, key=lambda m: -m["max_gain"])


# --------------------------------------------------------------------------- Ablage
SCREEN_COLUMNS = ["date", "symbol", "tier", "timing", "score", "rs_rating", "close", "pivot", "pct_from_pivot",
                  "base_type", "base_weeks", "base_depth_pct", "breakout_today", "buy_candidate", "group", "group_rank",
                  "group_count", "must_failed", "must_missing", "eps_q", "sales_q", "roe"]


def save_backtest(stem, res, report_md: str, summary: dict, meta: dict) -> None:
    """Alle Ergebnisse eines Backtests unter data/runs/<stem>.*: Equity/Trades/Stats (Terminal F5/F6),
    Cash- und Positionskurve, Journal, Screens (kompakt), Marktzustand, Bericht und Kennzahlen."""
    from pathlib import Path

    stem = Path(stem)

    def p(suffix: str) -> Path:
        return stem.parent / f"{stem.name}{suffix}"

    res.equity.to_frame().to_parquet(p(".equity.parquet"))
    res.trades.to_parquet(p(".trades.parquet"))
    p(".stats.json").write_text(json.dumps(res.stats(), indent=2, default=float))
    curves = pd.DataFrame({"equity": res.equity, "cash": res.cash, "positions": res.positions,
                           "market": res.market_states.reindex(res.equity.index)})
    curves.to_parquet(p(".curves.parquet"))
    with open(p(".journal.jsonl"), "w", encoding="utf-8") as f:
        for day in res.journal or []:
            f.write(json.dumps({"date": day["date"].date().isoformat(), "events": day["events"]}, default=str) + "\n")
    frames = []
    for d, df in (res.screens or {}).items():
        if df is None or df.empty:
            continue
        fm = df["fund_metrics"] if "fund_metrics" in df else pd.Series([{}] * len(df), index=df.index)
        x = df.assign(date=d, eps_q=fm.map(lambda m: (m or {}).get("eps_q_growth_last")),
                      sales_q=fm.map(lambda m: (m or {}).get("sales_q_growth_last")),
                      roe=fm.map(lambda m: (m or {}).get("roe_pct")))
        x = x[[c for c in SCREEN_COLUMNS if c in x]].copy()
        for c in ("must_failed", "must_missing"):
            x[c] = x[c].map(json.dumps)
        frames.append(x)
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(p(".screens.parquet"))
    p(".report.md").write_text(report_md, encoding="utf-8")
    p(".summary.json").write_text(json.dumps({**summary, "meta": meta}, indent=1, default=_json_default),
                                  encoding="utf-8")


def _json_default(x):
    """numpy-Zahlen als Zahl (float32 ist keine Python-float-Unterklasse), alles andere als Text."""
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return str(x)


def compare_runs(names: list[str], runs: Path | None = None, spy: pd.Series | None = None) -> str:
    """Kurzvergleich gespeicherter Backtests (data/runs/<name>.equity.parquet) gegen die Messlatte – eine Zeile
    je Lauf statt kompletter Berichte. names dürfen Muster enthalten (v6_*). spy: SPY-Schlusskurse für alle Läufe
    (Standard: je Lauf aus seiner Kursablage – data/bars bzw. bei Sharadar-Läufen data/sharadar_cache/bars)."""
    from fnmatch import fnmatch

    from canslim.data import store

    runs = runs or store.runs_dir()
    have = sorted(f.name[: -len(".equity.parquet")] for f in runs.glob("*.equity.parquet"))
    chosen = [n for pat in names for n in have if fnmatch(n, pat)]
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        return f"Keine Läufe gefunden für {', '.join(names)} in {runs}"
    from canslim.data.sharadar_cache import bars_dir_for_run, run_meta

    spy_by_dir: dict = {}

    def spy_for(n: str) -> pd.Series:
        """SPY aus der Kursablage des Laufs (Sharadar-Cache bzw. data/bars), je Ablage einmal gelesen."""
        if spy is not None:
            return spy
        d = bars_dir_for_run(run_meta(n, runs))
        if d not in spy_by_dir:
            f = d / "SPY.parquet"
            spy_by_dir[d] = pd.read_parquet(f)["close"] if f.exists() else pd.Series(dtype=float)
        return spy_by_dir[d]

    rows, spy_row = [], None
    for n in chosen:
        eq = pd.read_parquet(runs / f"{n}.equity.parquet").iloc[:, 0]
        bm = benchmark(eq, spy_for(n).astype("float64"))
        if not bm:
            rows.append([n] + ["–"] * 15)
            continue
        tr = {}
        sj = runs / f"{n}.summary.json"
        if sj.exists():
            tr = json.loads(sj.read_text(encoding="utf-8")).get("trades", {}) or {}
        L, pr = bm["lights"], bm["periods"]
        lights = "".join(LIGHTS[L[k]] for k in ("excess", "sharpe", "drawdown", "periods", "rolling3y", "sortino",
                                                 "calmar"))
        rows.append([f"**{n}**", _pct(bm["strategy"]["cagr_pct"]), _pct(bm["excess_pa"]),
                     _pct(bm["strategy"]["max_dd_pct"], 0), _num(bm["strategy"]["sharpe"], 2),
                     _pct(pr.get("bis 2021", {}).get("cagr")), _pct(pr.get("ab 2022", {}).get("cagr")),
                     _pct(bm["rolling3y_beat_pct"], 0, False), _num(bm["beta"], 2), _pct(bm["alpha_pa"]),
                     _pct(pr.get("bis 2021", {}).get("alpha_pa")), _pct(pr.get("ab 2022", {}).get("alpha_pa")),
                     f"{_num(tr.get('n'))} / {_pct(tr.get('hit_pct'), 0, False)}" if tr else "–",
                     lights + (" ✅" if bm["passed"] else "") + (" ⚠️" if bm["suspicious"] else ""),
                     # neue Spalten nur am Ende: andere Skripte lesen die ersten Spalten positionsweise
                     _num(bm["strategy"]["sortino"], 2), _num(bm["strategy"]["calmar"], 2)])
        spy_row = spy_row or ["SPY", _pct(bm["spy"]["cagr_pct"]), "", _pct(bm["spy"]["max_dd_pct"], 0),
                              _num(bm["spy"]["sharpe"], 2), _pct(pr.get("bis 2021", {}).get("spy_cagr")),
                              _pct(pr.get("ab 2022", {}).get("spy_cagr")), "", "1,00", "", "", "", "", "",
                              _num(bm["spy"]["sortino"], 2), _num(bm["spy"]["calmar"], 2)]
    head = ["Lauf", "p. a.", "vs. SPY", "Max. DD", "Sharpe", "bis 2021", "ab 2022", "3-J-Fenster besser", "Beta",
            "Alpha p. a.", "Alpha bis 2021", "Alpha ab 2022", "Trades / Treffer", "Ampel", "Sortino", "Calmar"]
    note = ("\nAmpel in der Reihenfolge Vorsprung · Sharpe · Drawdown · beide Zeiträume · 3-Jahres-Fenster · "
            "Sortino · Calmar; ✅ = Messlatte erfüllt (docs/FAHRPLAN.md; Sharpe oder Sortino reicht, Calmar nur "
            "Information). Alpha = Rendite über das Marktrisiko (Beta) hinaus. "
            "SPY-Zeile für den Zeitraum des ersten Laufs.\n")
    return _table(head, rows + ([spy_row] if spy_row else [])) + note

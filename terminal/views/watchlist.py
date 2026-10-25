"""F7 Watchlist: Welche Aktien standen an einem Tag oder in einer Woche auf der Watchlist eines Backtests, in welcher
Reihenfolge hätte der Fonds sie gekauft, und wie liefen sie danach? Rein lesend aus data/runs/<lauf>.screens.parquet
und der Kursablage. Die Auswahl steht in der Adresse (?run=…&mode=…&d=…) und übersteht das automatische Neuladen."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from terminal import analytics as A
from terminal import data as D
from terminal import ui
from terminal.views import common

TIMING_TEXT = {"near_pivot": "nahe Pivot", "building": "Basis im Aufbau"}
MARKET_SHORT = {"confirmed_uptrend": ("Bestätigt", "up"), "uptrend_under_pressure": ("Unter Druck", "amb"),
                "correction": ("Korrektur", "dn")}
MODES = {"woche": "Woche", "tag": "Tag"}
TOP = 5                                         # Plätze im Portfolio (implementation.portfolio.max_positions)
RET_COLS = ["1M", "3M", "6M", "1J", "3J", "5J"]


def render() -> None:
    common.page_top("watchlist")
    root = D.root()
    stems = D.screen_stems(root)
    if not stems:
        ui.html_panel("Watchlist-Historie", "", ui.empty(
            "Noch kein Backtest mit gespeicherten Screens – entsteht mit `canslim backtest` (Datei <lauf>.screens.parquet)."))
        return
    qp = st.query_params
    c_run, c_mode, c_year, c_sel, c_nav = st.columns([1.5, 0.9, 0.6, 2.2, 0.6])
    run = qp.get("run") if qp.get("run") in stems else stems[0]
    run = c_run.selectbox("BACKTEST-LAUF", stems, index=stems.index(run))
    mtime = (Path(root) / "runs" / f"{run}.screens.parquet").stat().st_mtime
    hist = D.watchlist_history(root, run, mtime)
    w = hist["rows"]
    if w.empty:
        ui.html_panel("Watchlist-Historie", run, ui.empty("In diesem Lauf stand nie eine Aktie auf der Watchlist."))
        return

    mode_keys = list(MODES)
    mode = qp.get("mode") if qp.get("mode") in MODES else "woche"
    picked = c_mode.radio("ZEITRAUM", list(MODES.values()), index=mode_keys.index(mode), horizontal=True)
    mode = mode_keys[list(MODES.values()).index(picked)]
    items = _periods(w, mode)                     # [(start, end, jahr, beschriftung)]
    # ohne Auswahl: der letzte Zeitraum mit 6-Monats-Ergebnis (die jüngsten Wochen haben noch keins)
    done = w.loc[w["ret_6M"].notna(), "date"] if "ret_6M" in w else pd.Series(dtype="datetime64[ns]")
    want = pd.Timestamp(qp["d"]) if qp.get("d") else (done.max() if len(done) else items[-1][0])
    starts = np.array([it[0] for it in items], dtype="datetime64[ns]")
    cur = max(0, int(np.searchsorted(starts, np.datetime64(want), side="right")) - 1)
    years = sorted({it[2] for it in items})
    year = c_year.selectbox("JAHR", years, index=years.index(items[cur][2]))
    in_year = [i for i, it in enumerate(items) if it[2] == year]
    if cur not in in_year:
        cur = in_year[-1]
    cur = c_sel.selectbox("WOCHE" if mode == "woche" else "SCREEN-TAG", in_year, index=in_year.index(cur),
                          format_func=lambda i: items[i][3])
    with c_nav:
        st.html('<div class="kpi-l" style="margin-bottom:6px">BLÄTTERN</div>')
        b1, b2 = st.columns(2)
        step = (-1 if b1.button("◀", disabled=cur == 0, help="vorheriger Zeitraum") else 0) + \
               (1 if b2.button("▶", disabled=cur == len(items) - 1, help="nächster Zeitraum") else 0)
    cur = min(max(cur + step, 0), len(items) - 1)
    start, end, _, label = items[cur]
    new = {"run": run, "mode": mode, "d": start.date().isoformat()}
    if any(qp.get(k) != v for k, v in new.items()):
        for k, v in new.items():
            st.query_params[k] = v
        if step:
            st.rerun()                            # Auswahlfelder auf den neuen Zeitraum setzen

    rows = A.watchlist_period(w, start, end)
    q = A.rank_quality(rows, top=TOP)
    _kpis(rows, q, hist["market"], start, mode)
    ui.html_panel(f"Top {TOP} gegen Rest", "Ø Rendite nach dem Screen · (Fälle)", _top_vs_rest(rows))
    ui.html_panel(f"Watchlist {'der Woche' if mode == 'woche' else 'am'} {label.split(' · ')[0]}",
                  f"{run} · Reihenfolge = Kaufreihenfolge des Fonds", _table(rows))
    ui.html_panel("Ranking über alle Screens dieses Laufs", "Ø Rendite je Rangplatz · (Fälle)", _buckets(w))
    y = w[w["date"].dt.year == start.year]
    ui.html_panel(f"Ranking im Jahr {start.year}", "Ø Rendite je Rangplatz · (Fälle)", _buckets(y))
    ui.html_panel("So liest du diese Ansicht", "", _help())


def _periods(w: pd.DataFrame, mode: str) -> list[tuple[pd.Timestamp, pd.Timestamp, int, str]]:
    dates = pd.DatetimeIndex(sorted(w["date"].unique()))
    sizes = w.groupby("date")["symbol"].size()
    if mode == "tag":
        return [(d, d, d.year, f"{ui.WEEKDAYS[d.weekday()]} {ui.date_de(d, year=True)} · {int(sizes.get(d, 0))} Aktien")
                for d in dates]
    out = []
    for r in A.iso_weeks(dates).itertuples():
        n = int(w[(w["date"] >= r.start) & (w["date"] <= r.end)]["symbol"].nunique())
        out.append((r.start, r.end, int(r.year), f"KW {int(r.week):02d} · {ui.date_de(r.start)}–"
                    f"{ui.date_de(r.start + pd.Timedelta(days=4), year=True)} · {int(r.screens)} Screens · {n} Aktien"))
    return out


def _kpis(rows: pd.DataFrame, q: dict, market: pd.Series, start: pd.Timestamp, mode: str) -> None:
    m = market[market.index <= start] if len(market) else market
    state = m.iloc[-1] if len(m) else None
    stext, scls = MARKET_SHORT.get(state, ("unbekannt", "mut"))
    have = q.get("n", 0) > 0
    corr = q.get("corr", np.nan)
    ui.kpis([
        ("AKTIEN AUF DER LISTE", str(len(rows)), "im Zeitraum (je Aktie der erste Screen)", "mut", ""),
        ("RANGKORRELATION", ui.num(corr, 2, sign=True) if have and not np.isnan(corr) else "—",
         "nach 6 Monaten · +1 = Rang trifft die Reihenfolge, 0 = Zufall", "mut", ui.cls(corr)),
        ("BESTER TITEL", q.get("best_symbol", "—") if have else "—",
         f"Rang {q['best_rank']} · {ui.pct(q['best_ret'])} in 6 M" if have else "6-Monats-Ergebnis fehlt noch",
         "mut", ""),
        (f"MARKT {'ZU WOCHENBEGINN' if mode == 'woche' else 'AM TAG'}", stext, ui.date_de(start, year=True),
         "mut", scls),
    ])


def _table(rows: pd.DataFrame) -> str:
    if rows.empty:
        return ui.empty("In diesem Zeitraum stand keine Aktie auf der Watchlist.")
    head = ["Rang", "Aktie", "Tier", "Lage", "RS", "Gruppe", "Basis", "Wo.", "Tiefe", "zum Pivot", "EPS Q",
            "auf Liste", *[h.replace("M", " M").replace("J", " J") for h in RET_COLS], "bis heute", "Hoch 6 M",
            "vs SPY 6 M", "gekauft"]
    k = 12 + len(RET_COLS)                        # Spalte "bis heute"
    titles = {0: f"Kaufreihenfolge: Tier A vor B, dann RS, dann Gruppenrang. Rang 1–{TOP} = Plätze im Portfolio",
              5: "Rang der Industriegruppe / Anzahl Gruppen (1 = stärkste)", 9: "Abstand Kurs zum Pivot am Screen-Tag",
              11: "an wie vielen Screens des Zeitraums auf der Watchlist",
              12: "Kurs nach 1 Monat (21 Handelstage), gekauft zur Eröffnung nach dem Screen; leer, solange der "
                  "Zeitraum noch nicht vorbei ist (1 J = 252, 3 J = 756, 5 J = 1.260 Handelstage)",
              k: "vom Kauf bis zum letzten Kurs in der Kursablage", k + 1: "höchster Schlusskurs in den 6 Monaten danach",
              k + 2: "6-Monats-Rendite minus SPY im selben Zeitraum",
              k + 3: "Backtest hat die Aktie in den 10 Tagen nach dem Screen gekauft"}
    out = []
    for r in rows.itertuples():
        gr, gc = getattr(r, "group_rank", np.nan), getattr(r, "group_count", np.nan)
        g = f"{ui.num(gr, 0)}/{ui.num(gc, 0)}" if pd.notna(gr) else "—"
        out.append([(str(r.rank), "up" if r.rank <= TOP else "mut"), ui.sym_link(r.symbol), ui.grade_badge(r.tier),
                    (TIMING_TEXT.get(r.timing, r.timing), "mut"), ui.num(r.rs_rating, 0), (g, "mut"),
                    (ui.esc(A.base_label(r.base_type) or "—"), "mut"), ui.num(r.base_weeks, 0),
                    ui.pct(r.base_depth_pct, 0, False), (ui.pct(r.pct_from_pivot), ui.cls(r.pct_from_pivot)),
                    (ui.pct(getattr(r, "eps_q", np.nan), 0), ui.cls(getattr(r, "eps_q", np.nan))), str(r.screens),
                    *[_ret(getattr(r, f"ret_{h}", np.nan)) for h in RET_COLS], _ret(getattr(r, "ret_heute", np.nan)),
                    _ret(r.max_6M) if pd.isna(r.max_6M) or r.max_6M < A.BIG_GAIN_PCT else (ui.pct(r.max_6M), "up"),
                    _ret(r.vs_spy_6M), ("●", "up") if r.bought else ("", "mut")])
    return ui.table(head, out, left={1, 3, 6}, center={0, 2, 11, k + 3}, titles=titles)


def _ret(x) -> tuple[str, str]:
    """Rendite-Zelle; leer, solange der Zeitraum noch nicht vorbei ist."""
    return ("", "mut") if x is None or pd.isna(x) else (ui.pct(x), ui.cls(x))


LONG_HEAD = ["6 M", "1 J", "3 J", "5 J", "bis heute"]
LONG_TITLE = "Durchschnitt; in Klammern die Zahl der Fälle (bei langen Zeiträumen weniger: nur Screens, deren " \
             "Zeitraum schon vorbei ist). Leer = noch kein Fall"


def _mean_cell(v: tuple[float, int]) -> tuple[str, str]:
    mean, n = v
    if not n:
        return "", "mut"
    return f'{ui.esc(ui.pct(mean))} <span class="mut">({n})</span>', ui.cls(mean)


def _top_vs_rest(rows: pd.DataFrame) -> str:
    groups = A.top_vs_rest(rows, TOP)
    if not groups:
        return ui.empty("In diesem Zeitraum stand keine Aktie auf der Watchlist.")
    body = [[label, *[_mean_cell(m[h]) for h in A.LONG_COLS]] for label, m in groups]
    return ui.table(["", *LONG_HEAD], body, left={0}, titles={i + 1: LONG_TITLE for i in range(len(LONG_HEAD))})


def _buckets(w: pd.DataFrame) -> str:
    b = A.rank_buckets(w)
    if not b:
        return ui.empty("Noch keine 6-Monats-Ergebnisse (Zeitraum zu kurz vor dem Datenende).")
    rows = [[x["label"], *[_mean_cell(x["means"][h]) for h in A.LONG_COLS], ui.pct(x["pos"], 0, False),
             ui.pct(x["beat"], 0, False), ui.pct(x["big"], 0, False)] for x in b]
    titles = {i + 1: LONG_TITLE for i in range(len(LONG_HEAD))}
    titles.update({6: "Anteil im Plus nach 6 Monaten", 7: "Anteil besser als der SPY nach 6 Monaten",
                   8: "Anteil, der in den 6 Monaten zwischenzeitlich mindestens +50 % stand"})
    return ui.table(["Rangplatz", *[f"Ø {h}" for h in LONG_HEAD], "im Plus 6 M", "besser als SPY 6 M",
                     f"Hoch ≥ +{A.BIG_GAIN_PCT} %"], rows, left={0}, titles=titles)


def _help() -> str:
    return ui.kv([
        ("Watchlist", "Tier A/B (alle MUST-Regeln erfüllt), Kurs nahe am Pivot oder Basis im Aufbau", ""),
        ("Rang", f"Reihenfolge, in der der Fonds kauft: Tier A vor B, dann RS, dann Gruppenrang. "
                 f"Mit {TOP} Plätzen kommen meist nur die ersten Ränge ins Depot", ""),
        ("Kein Blick in die Zukunft", "die Reihenfolge kommt nur aus Daten bis zum Screen-Tag (Tier, RS, "
                                      "Gruppenrang); die Rendite-Spalten werden danach nur angezeigt, nie sortiert", "up"),
        ("Woche", "jede Aktie einmal, mit den Werten vom ersten Screen der Woche; neu gerankt. Eine erst am Donnerstag "
                  "aufgenommene Aktie stand am Montag noch nicht zur Wahl – die echte Kaufreihenfolge zeigt „Tag“", ""),
        ("1 M … 5 J, bis heute", "Kauf zur Eröffnung nach dem Screen, ohne Stop und ohne Verkaufsregel gehalten; "
                                  "leer, solange der Zeitraum noch nicht vorbei ist", ""),
        ("Rangkorrelation", "positiv: bessere Ränge liefen besser; nahe 0: der Rang sagt nichts über das Ergebnis", ""),
        ("Ranking über alle Screens", "zeigt, ob Rang 1–5 im Schnitt wirklich besser ist als Rang 6+; "
                                      "in Klammern die Zahl der Fälle je Zeitraum", ""),
        ("Hoch 6 M", "höchster Schlusskurs in den 6 Monaten nach dem Kauf (nicht: bis heute)", ""),
        ("bis heute", "vom Kauf bis zum letzten Kurs: ältere Screens sind viel länger gehalten als neue – "
                      "im Durchschnitt über viele Screens deshalb nur grob vergleichbar", ""),
        ("Vorsicht", "Pleiten fehlen in den Kursdaten (Survivorship Bias); einzelne Wochen sind Zufall – "
                     "Aussagen erst über viele Wochen", "amb"),
    ])

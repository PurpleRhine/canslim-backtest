"""F3 Screener (Mockup Screener.dc.html): Trichter, Filter, Rangliste mit Regelmatrix, Ausfallgründe, Diff."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from terminal import analytics as A
from terminal import data as D
from terminal import ui
from terminal.views import common

# Spalte -> (Check-Schlüssel im Screen, Regel-ID für den Tooltip)
RULE_COLS = [("C2", "C-02", "C-02"), ("C7", "C-07", "C-07"), ("A1", "A-01", "A-01"), ("A2", "A-02", "A-02"),
             ("A5", "A-05", "A-05"), ("L1", "L-01", "L-01"), ("L5", "L-05_rs_line_high", "L-05"),
             ("B1", "B-01", "B-01"), ("HD", "B-handle_upper_half", "B-handle"), ("TI", "B-05_tight", "B-05"),
             ("DU", "B-06_dry_up", "B-06"), ("G5", "G-05", "G-05"), ("AI", None, "Claude-Review")]
TIMING_TEXT = {"near_pivot": ("NEAR PIVOT", "up"), "building": ("BUILDING", "amb"), "extended": ("EXTENDED", "mut"),
               "broken": ("BROKEN", "dn"), "deep_in_base": ("DEEP IN BASE", "dn"), "no_base": ("NO BASE", "mut")}
TIMING_CHIP = {"near_pivot": "Near Pivot", "building": "Building", "extended": "Extended", "broken": "Broken",
               "deep_in_base": "Deep", "no_base": "Ohne Base"}
FUNNEL_COLOR = ["#5DB4FF"] * 4 + ["#FFB020"] * 2 + ["#2FD08B"]


def render() -> None:
    common.page_top("screener")
    root = D.root()
    lr = D.latest_run(root)
    if not lr or lr[1].empty:
        ui.html_panel("Screener", "", ui.empty("Noch kein Screening-Lauf. `canslim screen` (Demo: `canslim screen --demo`)."))
        return
    run_day, run, meta = lr
    st.html(f'<div class="t-note" style="padding:2px 0">LAUF {ui.date_de(run_day, True)} · Marktzustand im Lauf: '
            f'{ui.esc(meta.get("state", "—"))}</div>')
    _funnel(run, len(D.load_exchanges_safe(root)) or None)
    run = _filters(run)
    left, right = st.columns([3, 1])
    with left:
        _ranking(run)
    with right:
        _fails(lr[1])
        _groups(lr[1])
        _diff(root, lr[1])


def _funnel(run: pd.DataFrame, universe: int | None) -> None:
    steps = A.funnel(run, universe)
    top = next((n for _, n, _ in steps if n), 1) or 1
    cells = []
    for (step, n, desc), color in zip(steps, FUNNEL_COLOR):
        w = (n / top * 100) if n else 0
        cells.append(f'<div><div style="font-size:11px;color:#8B97A8;letter-spacing:.05em">{ui.esc(step)}</div>'
                     f'<div style="font-size:22px;color:{color}">{ui.num(n, 0) if n is not None else "—"}</div>'
                     f'<div style="height:4px;background:#151C25"><div style="height:4px;background:{color};width:{w:.2f}%"></div></div>'
                     f'<div style="font-size:11px;color:#8B97A8;white-space:normal">{ui.esc(desc)}</div></div>')
    ui.html_panel("Trichter dieses Laufs", "Claude nur auf der letzten Stufe",
                  f'<div class="t-kpis" style="border:0;grid-template-columns:repeat(auto-fit,minmax(150px,1fr))">{"".join(cells)}</div>')


def _filters(run: pd.DataFrame) -> pd.DataFrame:
    c1, c2, c3, c4 = st.columns([0.9, 3.4, 1, 0.9])
    with c1:
        tiers = st.pills("TIER", ["A", "B", "C", "-"], default=["A", "B"], selection_mode="multi", key="s_tier")
    with c2:
        opts = ["near_pivot", "building", "extended", "broken", "deep_in_base", "no_base"]
        timing = st.pills("TIMING", opts, default=["near_pivot", "building"], selection_mode="multi", key="s_timing",
                          format_func=lambda x: TIMING_CHIP[x])
    with c3:
        bases = ["alle"] + sorted({b for b in run["base_type"].dropna()})
        base = st.selectbox("BASE", bases, format_func=lambda b: "alle" if b == "alle" else A.base_label(b), key="s_base")
    with c4:
        q = st.text_input("SUCHE", placeholder="Symbol", key="s_q").strip().upper()
    out = run
    if tiers:
        out = out[out["tier"].isin(tiers)]
    if timing:
        out = out[out["timing"].isin(timing)]
    if base != "alle":
        out = out[out["base_type"] == base]
    if q:
        out = out[out["symbol"].str.contains(q, regex=False)]
    return out


def _ranking(run: pd.DataFrame) -> None:
    texts = D.rule_texts()
    titles = {}
    head = ["SYMBOL", "TIER", "SCORE", "TIMING", "KURS", "PIVOT", "ABST.", "RS", "EPS Q", "UMS. Q", "EPS 3J", "ROE", "BASE",
            "WO.", "TIEFE"]
    for i, (col, key, rid) in enumerate(RULE_COLS):
        titles[len(head) + i] = f"{rid}: {texts.get(rid, '') or (key or 'Claude-Review: N-Faktor erkannt (nur Watchlist)')}"
    head += [c for c, _, _ in RULE_COLS]
    rows = []
    for r in run.itertuples():
        fm = r.fund_metrics if isinstance(r.fund_metrics, dict) else {}
        ch = r.checks if isinstance(r.checks, dict) else {}
        tm, tc = TIMING_TEXT.get(r.timing, (str(r.timing).upper(), "mut"))
        zl = A.zone_label(r)                       # Breakout heute bzw. noch in der Kaufzone (E1)
        if zl:
            tm, tc = zl
        growth = [g for g in (fm.get("eps_annual_growth") or []) if g is not None]
        tier_c = {"A": "up", "B": "blu", "C": "amb"}.get(r.tier, "mut")
        cells = [ui.sym_link(r.symbol), (f'<b>{ui.esc(r.tier)}</b>', tier_c), ui.num(r.score, 0), (tm, tc), ui.num(r.close),
                 ui.num(r.pivot), (ui.pct(r.pct_from_pivot), tc), ui.num(r.rs_rating, 0),
                 ui.pct(fm.get("eps_q_growth_last"), 0), ui.pct(fm.get("sales_q_growth_last"), 0),
                 ui.pct(np.mean(growth), 0) if growth else "—", ui.pct(fm.get("roe_pct"), 0, False),
                 (ui.esc(A.base_label(r.base_type) or "—"), "mut"), ui.num(r.base_weeks, 0), ui.pct(r.base_depth_pct, 0, False)]
        for col, key, rid in RULE_COLS:
            g, c = ui.rule_glyph(ch.get(key) if key else A.review_n_factor(getattr(r, "llm_review", None)))
            cells.append((f'<span title="{ui.esc(rid)}">{g}</span>', c))
        rows.append(cells)
    body = ui.table(head, rows, center=set(range(15, 15 + len(RULE_COLS))), titles=titles) if rows else \
        ui.empty("Keine Treffer für diese Filter.")
    body += ('<div class="t-note" style="padding:8px 12px;border-top:1px solid #1F2733">Tier A = alle MUST-Regeln + ≥ 70 % der '
             'SHOULD-Regeln · B = alle MUST · C = genau eine MUST verfehlt, MUST-Daten fehlen oder Bottom-Gruppe (G-02). Kaufkandidat = Tier A/B UND '
             'Timing „Near Pivot“ UND Markt bestätigt (BUY-01). KAUFZONE T+n = Breakout vor n Tagen, Kurs noch bis '
             'Pivot + 5 % (E1). Spaltenköpfe zeigen den Regeltext.</div>')
    ui.html_panel("Rangliste · Qualität × Timing", f"{len(run)} Treffer · ● erfüllt · ✕ verfehlt · – keine Daten", body)


def _groups(run: pd.DataFrame) -> None:
    note = ('<div class="t-note" style="padding:8px 12px;border-top:1px solid #1F2733">G-05: Kauf nur, wenn mind. eine '
            'weitere starke Aktie derselben Gruppe bestätigt.</div>')
    if "group_name" not in run or run["group_name"].isna().all():
        ui.html_panel("Leader nach Gruppe", "Tier A/B", ui.empty(
            "Keine Gruppenzuordnung in diesem Lauf (data/sic.json fehlt oder der Lauf ist älter). "
            "Der nächste `canslim screen` lädt die SIC-Codes.") + note)
        return
    g = A.leaders_by_group(run)
    if not g:
        ui.html_panel("Leader nach Gruppe", "Tier A/B", ui.empty("Keine Tier-A/B-Aktie in diesem Lauf.") + note)
        return
    mx = max(n for _, n in g)
    ui.html_panel("Leader nach Gruppe", "Tier A/B",
                  ui.bar_rows([(name, n / mx, "#FFB020", str(n), "", "") for name, n in g], three=True) + note)


def _fails(run: pd.DataFrame) -> None:
    s = A.fail_reasons(run)
    if s.empty:
        ui.html_panel("Woran scheitern Kandidaten?", "MUST-Regeln", ui.empty("Keine verfehlten MUST-Regeln."))
        return
    mx = s.max()
    rows = [(k, v / mx, "#FF6B6F", str(v), "", "") for k, v in s.head(8).items()]
    ui.html_panel("Woran scheitern Kandidaten?", "MUST-Regeln", ui.bar_rows(rows, three=True))


def _diff(root: str, run: pd.DataFrame) -> None:
    prev = D.previous_run(root)
    if not prev:
        ui.html_panel("Veränderung zum letzten Lauf", "", ui.empty("Erst ein Lauf vorhanden."))
        return
    d = A.run_diff(prev[1], run)
    items = []
    if d["new"]:
        items.append(f'<li><span class="up">NEU</span>  {ui.esc(", ".join(d["new"][:8]))} in Tier A/B</li>')
    if d["out"]:
        items.append(f'<li><span class="dn">RAUS</span> {ui.esc(", ".join(d["out"][:8]))}</li>')
    for s, a, b in d["up"][:5]:
        items.append(f'<li><span class="amb">AUF</span>  {ui.esc(s)} {ui.esc(a)} → {ui.esc(b)}</li>')
    for s, a, b in d["down"][:5]:
        items.append(f'<li><span class="dn">AB</span>   {ui.esc(s)} {ui.esc(a)} → {ui.esc(b)}</li>')
    items.append(f'<li><span class="mut">GLEICH</span> {d["same"]} Titel in Tier A/B unverändert</li>')
    ui.html_panel("Veränderung zum letzten Lauf", ui.date_de(prev[0], True),
                  '<ul style="list-style:none;margin:0;padding:8px 12px;font-family:var(--mono);font-size:12px;'
                  f'display:flex;flex-direction:column;gap:6px">{"".join(items)}</ul>')

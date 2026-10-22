"""F4 Aktie (Mockup Aktie.dc.html): Chart mit Base/Pivot/Kaufzone/Stop, Kaufplan, Fundamentaldaten, Regel-Check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

from canslim.screen.technicals import weekly
from terminal import analytics as A
from terminal import data as D
from terminal import plotly_theme as T
from terminal import ui
from terminal.views import common

CHECK_TEXT = {"U-universe": "Universum: Preis, Volumen, Historie", "C-02+": "Q-EPS ≥ 25 %", "C-02bull": "Q-EPS ≥ 40 % (Bull)",
              "C-11_decel_warning": "Warnung: EPS-Verlangsamung um ~2/3 (C-11)", "L-01bull": "RS ≥ 85 im Bullenmarkt",
              "L-05_rs_line_high": "RS-Linie auf neuem Hoch", "N-02_near_high": "≤ 15 % unter dem 52-Wochen-Hoch",
              "B-handle_upper_half": "Handle in der oberen Hälfte der Base", "B-handle_depth": "Handle-Tiefe ≤ 12 %",
              "B-handle_above_10w": "Handle über der 10-Wochen-Linie", "B-05_tight": "Tightness: enge Wochenschlüsse",
              "B-06_dry_up": "Volume Dry-up am Base-Tief/Handle", "B-08_depth": "Base-Tiefe ≤ 35 % (nicht wide & loose)",
              "B-09_not_v": "keine V-Form (rechte Seite ≥ 3 Wochen)",
              "G-02": "Gruppe in den Top ~10 % (6-Monats-Performance)",
              "G-02_bottom": "Warnung: Gruppe in den schwächsten ~10 % (G-02)",
              "G-05": "Gruppenbestätigung: weitere Aktie der Gruppe mit RS ≥ 80"}
WARN_TRUE = {"C-11_decel_warning", "G-02_bottom"}   # Warnungen: True ist schlecht
# Über welchen Weg eine MUST-Regel erfüllt ist (F1/F2/F3, Regelwerk §4.2/§12.1)
PATH_TEXT = {"rising": "EPS jedes Jahr gestiegen", "one_down_year": "1 Minusjahr in 5, danach Rekord (A-04)",
             "turnaround": "Turnaround (A-09)", "ipo": "junge Firma: starke Quartale (A-10)",
             "roe": "ROE ≥ 17 %", "negative_equity": "negatives Eigenkapital (Rückkäufe), Gewinn",
             "pretax_margin": "starke Vorsteuermarge statt ROE"}
RANGES = {"3M": 3, "6M": 6, "1J": 12}


def render() -> None:
    tl, state, _ = common.page_top("aktie")
    root = D.root()
    symbols = _symbols(root)
    qp = st.query_params
    wanted = qp.get("symbol")
    if wanted and wanted not in symbols:
        symbols = [wanted] + symbols
    if not symbols:
        ui.html_panel("Aktie", "", ui.empty("Noch keine Symbole: kein Screen, keine Positionen, keine Trades."))
        return
    sym = st.selectbox("SYMBOL", symbols, index=symbols.index(wanted) if wanted in symbols else 0, key="a_sym")
    if sym != wanted:
        st.query_params["symbol"] = sym
    kind = "backtest" if D.is_demo() and qp.get("src") == "backtest" else "screen"
    b = D.bars(root, sym, kind)
    row = _run_row(root, sym)
    acct = common.account(root)
    trades = _symbol_trades(root, sym, qp.get("src"))
    if b is None or b.empty:
        _title(root, sym, None, row)
        ui.html_panel("Tageschart", "", ui.empty(f"Keine Kursdaten für {sym} in der Kursablage."))
        return
    _title(root, sym, b, row)
    left, right = st.columns([2.6, 1])
    with left:
        _chart(sym, b, row, trades, qp.get("trade"), acct)
    with right:
        _plan(b, row, acct, state)
        _claude(row)
    a, m, c = st.columns([1.8, 1, 1])
    with a:
        _quarters(root, sym, row)
    with m:
        _annual(root, sym, row)
    with c:
        _checks(row)


# --------------------------------------------------------------------------- Daten
def _symbols(root: str) -> list[str]:
    syms: list[str] = []
    lr = D.latest_run(root)
    if lr and len(lr[1]):
        syms += list(lr[1]["symbol"])
    acct = common.account(root)
    if acct:
        syms += [p["symbol"] for p in acct["positions"]]
    for src in D.available_sources(root):
        t = D.trades(root, src)
        if len(t):
            syms += list(t["symbol"])
    return list(dict.fromkeys(syms))


def _run_row(root: str, sym: str) -> dict | None:
    lr = D.latest_run(root)
    if not lr or lr[1].empty:
        return None
    hit = lr[1][lr[1]["symbol"] == sym]
    return hit.iloc[0].to_dict() if len(hit) else None


def _symbol_trades(root: str, sym: str, src: str | None) -> pd.DataFrame:
    sources = [src] if src else D.available_sources(root)
    frames = [D.trades(root, s) for s in sources if s]
    frames = [f[f["symbol"] == sym] for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------------------- Kopf
def _title(root: str, sym: str, b: pd.DataFrame | None, row: dict | None) -> None:
    comp = D.company(root, sym)
    exch = D.load_exchanges_safe(root).get(sym, "")
    parts = [f'<span style="font-size:26px;color:#FFB020;font-weight:600">{ui.esc(sym)}</span>',
             f'<span class="mut" style="font-size:13px">{ui.esc(comp.get("name") or "Name unbekannt")}'
             f'{" · " + ui.esc(exch) if exch else ""}</span>']
    if b is not None and len(b) >= 2:
        c, p = b["close"].iloc[-1], b["close"].iloc[-2]
        parts += [f'<span style="font-size:22px">{ui.num(c)}</span>',
                  f'<span class="{ui.cls(c - p)}" style="font-size:14px">{ui.num(c - p, 2, True)} ({ui.pct((c / p - 1) * 100, 2)})</span>']
    if row:
        tier = row.get("tier")
        tc = "good" if tier in ("A", "B") else ""
        parts.append(f'<span class="pill {tc}">TIER {ui.esc(tier)}</span>')
        zl = A.zone_label(row)
        timing = (zl[0] if zl else str(row.get("timing", "")).replace("_", " ").upper())
        d = row.get("pct_from_pivot")
        parts.append(f'<span class="pill {"good" if row.get("timing") == "near_pivot" else ""}">{ui.esc(timing)}'
                     f'{" · " + ui.pct(d) + " zum Pivot" if d is not None and pd.notna(d) else ""}</span>')
        parts.append(f'<span class="pill">RS {ui.num(row.get("rs_rating"), 0)}</span>')
    if b is not None and len(b) > 51:
        v = A._volume_pct(b).iloc[-1]
        parts.append(f'<span class="pill">VOL {ui.pct(v, 0)} VS. Ø 50T</span>')
    st.html(f'<div style="display:flex;flex-wrap:wrap;align-items:baseline;gap:10px 24px;padding:14px 16px;margin:0 -16px;'
            f'border-bottom:1px solid #1F2733;background:#0B0F14;font-family:var(--mono)">{"".join(parts)}</div>')


# --------------------------------------------------------------------------- Chart
def _chart(sym: str, b: pd.DataFrame, row: dict | None, trades: pd.DataFrame, trade_day: str | None, acct) -> None:
    with ui.panel("chart", "Tageschart · Base, Pivot, Kaufzone, Stop", ""):
        rng = st.segmented_control("ZEITRAUM", ["3M", "6M", "1J", "WOCHE"], default="6M", key="a_rng") or "6M"
        is_week = rng == "WOCHE"
        data = weekly(b[["open", "high", "low", "close", "volume"]]) if is_week else b
        months = 24 if is_week else RANGES[rng]
        start = data.index[-1] - pd.DateOffset(months=months)
        w = data.loc[start:]
        if is_week:
            ma_a, ma_b, names = data["close"].rolling(10).mean(), None, ("10-Wochen-Linie", None)
        else:
            ma_a, ma_b, names = b["close"].rolling(50).mean(), b["close"].rolling(200).mean(), ("50T", "200T")
        f = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.2, 0.18], vertical_spacing=0.03)
        f.update_layout(template="terminal", height=560, margin=dict(l=52, r=56, t=28, b=24),
                        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.05, x=0))
        pivot = row.get("pivot") if row else None
        pivot = float(pivot) if pivot is not None and pd.notna(pivot) else None
        if row and row.get("base_weeks") and pivot:
            b_start = b.index[-1] - pd.Timedelta(weeks=int(row["base_weeks"]) + 1)
            lbl = f"{(A.base_label(row.get('base_type')) or '').upper()} · {int(row['base_weeks'])} WO. · −{ui.num(row.get('base_depth_pct'), 0)} %"
            f.add_vrect(exclude_empty_subplots=False, x0=max(b_start, w.index[0]), x1=w.index[-1], fillcolor=T.ACCENT, opacity=0.06, layer="below",
                        line=dict(color="#5A4410", dash="dot", width=1), annotation_text=lbl,
                        annotation_position="top left", annotation_font=dict(color=T.ACCENT, size=11), row=1, col=1)
        f.add_candlestick(x=w.index, open=w["open"], high=w["high"], low=w["low"], close=w["close"], name=sym,
                          increasing=dict(line_color=T.UP, fillcolor=T.UP), decreasing=dict(line_color=T.DOWN, fillcolor=T.DOWN),
                          showlegend=False, row=1, col=1)
        f.add_scatter(x=w.index, y=ma_a.loc[start:], name=names[0], line=dict(color=T.INFO, width=1.4), row=1, col=1)
        if ma_b is not None:
            f.add_scatter(x=w.index, y=ma_b.loc[start:], name=names[1], line=dict(color=T.PURPLE, width=1.4), row=1, col=1)
        if pivot:
            plan = A.buy_plan(pivot, float(b["close"].iloc[-1]), acct["equity"] if acct else 100_000, D.params())
            zone_x0 = w.index[max(0, len(w) - 14)]
            f.add_shape(type="rect", x0=zone_x0, x1=w.index[-1], y0=pivot, y1=plan["zone"][1], fillcolor=T.UP,
                        opacity=0.14, line_width=0, row=1, col=1)
            for y, color, dash, label in ((pivot, T.ACCENT, None, "PIV"), (plan["stop"], T.DOWN, "dash", "STOP"),
                                          (plan["targets"][0], T.UP, "dash", "+20"), (plan["targets"][-1], T.UP, "dot", "+25")):
                f.add_hline(y=y, line=dict(color=color, dash=dash, width=1), annotation_text=label,
                            annotation_position="right", annotation_font=dict(color=color, size=10), row=1, col=1)
        if len(trades):
            for r in trades.itertuples():
                hl = trade_day and pd.Timestamp(trade_day) == pd.Timestamp(r.entry_date)
                size = 14 if hl else 10
                if r.entry_date >= w.index[0]:
                    f.add_scatter(x=[r.entry_date], y=[r.entry_price / A._raw_factor(b.loc[:r.entry_date].iloc[-1])],
                                  mode="markers", marker=dict(symbol="triangle-up", size=size, color=T.UP, line=dict(color="#07090C", width=1)),
                                  name="Einstieg", showlegend=False,
                                  hovertemplate=f"Einstieg {r.entry_date:%d.%m.%Y} · {r.entry_price:.2f}<extra></extra>", row=1, col=1)
                if pd.notna(r.exit_date) and r.exit_date >= w.index[0]:
                    f.add_scatter(x=[r.exit_date], y=[r.exit_price / A._raw_factor(b.loc[:r.exit_date].iloc[-1])],
                                  mode="markers", marker=dict(symbol="triangle-down", size=size, color=T.DOWN, line=dict(color="#07090C", width=1)),
                                  name="Ausstieg", showlegend=False,
                                  hovertemplate=f"Ausstieg {r.exit_date:%d.%m.%Y} · {r.exit_price:.2f} · {A.exit_label(r.reason_out)}<extra></extra>",
                                  row=1, col=1)
        colors = [T.UP_DIM if c >= o else T.DOWN_DIM for o, c in zip(w["open"], w["close"])]
        f.add_bar(x=w.index, y=w["volume"], marker_color=colors, name="Volumen", showlegend=False,
                  hovertemplate="%{x|%d.%m.%Y}: %{y:,.0f}<extra></extra>", row=2, col=1)
        avg = data["volume"].rolling(10 if is_week else 50).mean().loc[start:]
        f.add_scatter(x=w.index, y=avg, name="Ø 50T" if not is_week else "Ø 10W", line=dict(color=T.ACCENT, width=1),
                      showlegend=False, row=2, col=1)
        spy = D.bars(D.root(), "SPY", "backtest" if D.is_demo() and st.query_params.get("src") == "backtest" else "screen")
        if spy is not None:
            rsl = (b["close"] / spy["close"].reindex(b.index).ffill()).loc[start:]
            if is_week:
                rsl = rsl.resample("W-FRI").last()
            f.add_scatter(x=rsl.index, y=rsl, name="RS-Linie", line=dict(color=T.ACCENT, width=1.5), showlegend=False,
                          hovertemplate="%{x|%d.%m.%Y}: %{y:.4f}<extra>RS-Linie</extra>", row=3, col=1)
            full = (b["close"] / spy["close"].reindex(b.index).ffill())
            if len(full) > 120 and full.iloc[-1] >= full.rolling(252, min_periods=120).max().iloc[-1] * 0.999:
                f.add_scatter(x=[rsl.index[-1]], y=[rsl.iloc[-1]], mode="markers", marker=dict(color=T.ACCENT, size=8),
                              showlegend=False, hovertemplate="RS-Linie auf neuem Hoch<extra></extra>", row=3, col=1)
        f.update_yaxes(title_text="VOL", row=2, col=1)
        f.update_yaxes(title_text="RS", row=3, col=1)
        if not is_week:
            f.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)


# --------------------------------------------------------------------------- Seitenpanels
def _plan(b: pd.DataFrame, row: dict | None, acct, state) -> None:
    pivot = row.get("pivot") if row else None
    if pivot is None or pd.isna(pivot):
        ui.html_panel("Kaufplan", "Regeln BUY-02…07, LOSS-01", ui.empty("Kein Pivot: Aktie nicht im letzten Screen oder ohne Base."))
        return
    P = D.params()
    equity = acct["equity"] if acct else 100_000.0
    close = float(b["close"].iloc[-1])
    p = A.buy_plan(float(pivot), close, equity, P)
    vol = A._volume_pct(b).iloc[-1] if len(b) > 51 else np.nan
    min_vol = P.get("canslim_params", {}).get("entry", {}).get("breakout_volume_min_pct_above_avg", 40)
    ok_m = state == "confirmed_uptrend"
    ew = P.get("canslim_params", {}).get("exit_profit", {}).get("eight_week_rule", {})
    rows = [("Pivot", ui.num(p["pivot"]), ""), (f"Kaufzone bis +{ui.num(p['chase_pct'], 0)} %",
                                                f"{ui.num(p['zone'][0])} – {ui.num(p['zone'][1])}", ""),
            ("Volumen heute", f"{ui.pct(vol, 0)} (min. +{min_vol} %)", "up" if pd.notna(vol) and vol >= min_vol else "dn"),
            ("Markt", "Aufwärtstrend ✓" if ok_m else "keine Neukäufe ✕ (BUY-01)", "up" if ok_m else "dn"),
            ("Kaufzone (E1)", _zone_text(row, P), "up" if A.zone_label(row) else "mut"),
            ("Kauf zur nächsten Eröffnung", f"Limit {ui.num(p['zone'][1])}", ""),
            (f"Erstkauf ({ui.num(p['first_pct'], 0)} %, max. {p['n_max']} Pos.)",
             f"{p['tranche_qty']} Stk · {ui.usd(p['tranche_usd'])}", ""),
            ("Nachkauf " + " / ".join(f"+{ui.num(a, 0)} %" for a in p["add_pcts"]) + " ab +2 % / +3 %",
             " / ".join(ui.num(x, 2) for x in p["adds"]) + f" (max. {ui.num(p['zone'][1])})", ""),
            (f"Stop −{ui.num(p['stop_pct'], 0)} % (GTC)", ui.num(p["stop"]), "dn"),
            ("Risiko Erstkauf", f"{ui.usd(p['risk_usd'])} · {ui.pct(p['risk_pct'], 2, False)} Equity", "amb"),
            ("Ziel +20 / +25 %", " / ".join(ui.num(x, 1) for x in p["targets"]), "up"),
            (f"8-Wochen-Regel, falls ≥ +{ew.get('trigger_gain_pct', 20)} % in {ew.get('trigger_within_weeks', 3)} Wo.",
             f"≥ {ui.num(p['targets'][0], 1)}", "blu")]
    note = "" if acct else '<div class="t-note" style="padding:6px 12px 10px">Ohne Kontoverbindung mit $100.000 Equity gerechnet.</div>'
    ui.html_panel("Kaufplan", "Regeln BUY-02…07, LOSS-01 · nur Anzeige", ui.kv(rows) + note)


def _zone_text(row: dict | None, P: dict) -> str:
    days = P.get("implementation", {}).get("entry", {}).get("buy_zone_days", 1)
    ago = (row or {}).get("buy_zone_days_ago")
    if ago is not None and pd.notna(ago):
        return "Breakout heute" if int(ago) == 0 else f"Breakout vor {int(ago)} Tagen, noch kaufbar"
    return f"kein Breakout in den letzten {days} Tagen"


def _claude(row: dict | None) -> None:
    rv = (row or {}).get("llm_review")
    if not isinstance(rv, dict) or not rv:
        ui.html_panel("Claude-Review", "", ui.empty(
            "Kein Claude-Review für diese Aktie. Geprüft werden nur Tier A/B nahe am Pivot, wenn "
            "`implementation.llm.enabled` an ist und ANTHROPIC_API_KEY gesetzt ist."))
        return
    if "error" in rv or "skipped" in rv:
        ui.html_panel("Claude-Review", rv.get("report", ""), ui.empty(f"Kein Ergebnis: {rv.get('error') or rv.get('skipped')}"))
        return
    n, o = rv.get("n_new_factor") or {}, rv.get("one_time_items") or {}
    yes_no = {True: ("ja", "up"), False: ("nein", "amb"), None: ("unklar", "mut")}
    n_txt, n_c = yes_no[n.get("present")]
    o_txt, o_c = {True: ("ja", "amb"), False: ("nein", "up"), None: ("unklar", "mut")}[o.get("present")]
    rows = [("N-Faktor (N-01)", f"{n_txt}{' · ' + n['type'] if n.get('type') else ''}", n_c),
            ("Einmaleffekte (C-04)", o_txt, o_c)]
    if o.get("adjusted_eps_yoy_pct") is not None:
        rows.append(("EPS bereinigt ggü. Vorjahr", ui.pct(o["adjusted_eps_yoy_pct"], 0), ""))
    rows.append(("Wettbewerber", ", ".join(rv.get("competitors") or []) or "—", "mut"))
    body = ui.kv(rows)
    notes = [rv.get("summary_de") or "", f"Beleg N: {n.get('evidence')}" if n.get("evidence") else "",
             f"Einmaleffekte: {o.get('description')}" if o.get("present") and o.get("description") else ""]
    notes += [f"⚠ {f}" for f in rv.get("red_flags") or []]
    body += "".join(f'<div class="t-note" style="padding:4px 12px;white-space:normal">{ui.esc(t)}</div>' for t in notes if t)
    src = f"{rv.get('report', '')} · eingereicht {rv.get('filed', '—')}"
    if rv.get("url"):
        body += (f'<div class="t-note" style="padding:4px 12px 10px"><a href="{ui.esc(rv["url"])}" target="_blank">'
                 f'Quelle: {ui.esc(src)}</a> · nur Hinweis, ändert kein Tier</div>')
    ui.html_panel("Claude-Review", rv.get("report", ""), body)


def _quarters(root: str, sym: str, row: dict | None) -> None:
    with ui.panel("quarters", "C · Quartale: EPS- und Umsatzwachstum ggü. Vorjahresquartal", "EDGAR · bekannt ab Einreichung"):
        h = D.fundamentals_history(root, sym)
        if not h or (h["eps_growth"].empty and h["rev_growth"].empty):
            fm = (row or {}).get("fund_metrics") or {}
            if fm.get("eps_q_growth_last") is not None:
                st.html(ui.kv([("Q-EPS letztes Quartal", ui.pct(fm.get("eps_q_growth_last")), ui.cls(fm.get("eps_q_growth_last"))),
                               ("Q-EPS Vorquartal", ui.pct(fm.get("eps_q_growth_prev")), ui.cls(fm.get("eps_q_growth_prev"))),
                               ("Umsatz letztes Quartal", ui.pct(fm.get("sales_q_growth_last")), ui.cls(fm.get("sales_q_growth_last"))),
                               ("EPS-Beschleunigung (Quartale)", ui.num(fm.get("eps_accel_quarters"), 0), "")]))
            else:
                st.html(ui.empty("Keine SEC-Daten im Zwischenspeicher (data/edgar) für diese Aktie."))
            return
        e, r = h["eps_growth"], h["rev_growth"]
        idx = e.index.union(r.index)[-8:]
        labels = [f"Q{(d.month - 1) // 3 + 1} {d:%y}" for d in idx]
        f = T.fig(240, margin=dict(l=44, r=12, t=24, b=28), barmode="group", bargap=0.3)
        f.add_bar(x=labels, y=e.reindex(idx), name="EPS", marker_color=T.ACCENT,
                  text=[ui.pct(v, 0) for v in e.reindex(idx)], textposition="outside", hovertemplate="%{x}: %{y:.1f} %<extra>EPS</extra>")
        f.add_bar(x=labels, y=r.reindex(idx), name="Umsatz", marker_color=T.INFO, opacity=0.75,
                  hovertemplate="%{x}: %{y:.1f} %<extra>Umsatz</extra>")
        f.add_hline(y=25, line=dict(color=T.ACCENT, dash="dash", width=1), annotation_text="MIN. 25 %",
                    annotation_font=dict(color=T.ACCENT, size=10), annotation_position="top right")
        f.update_yaxes(ticksuffix=" %")
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)
        acc = A.consecutive_rises(e)
        note = f"Beschleunigung: {acc} Quartal(e) in Folge" if acc else "keine Beschleunigung im letzten Quartal"
        if h.get("derived_q4"):
            note += " · Q4 aus Jahreswert abgeleitet"
        st.html(f'<div class="t-note" style="padding:0 12px 10px">{ui.esc(note)}</div>')


def _annual(root: str, sym: str, row: dict | None) -> None:
    fm = (row or {}).get("fund_metrics") or {}
    h = D.fundamentals_history(root, sym)
    eps_y = h["eps_annual"] if h else pd.Series(dtype=float)
    years = " / ".join(f"{d:%y}" for d in eps_y.index[-3:]) if len(eps_y) else ""
    vals = " / ".join(ui.num(v) for v in eps_y.iloc[-3:]) if len(eps_y) else "—"
    growth = fm.get("eps_annual_growth") or []
    rows = [(f"EPS GJ {years}" if years else "EPS je Geschäftsjahr", vals, ""),
            ("Wachstum p.a.", " / ".join(ui.pct(g, 0) for g in growth) if growth else "—",
             "up" if growth and all(g is not None and g >= 25 for g in growth) else ""),
            ("ROE", ui.pct(fm.get("roe_pct"), 0, False), "up" if (fm.get("roe_pct") or 0) >= 17 else "dn" if fm.get("roe_pct") else ""),
            ("Letztes Quartal", fm.get("last_quarter_end") or "—", "mut"),
            ("Nettomarge, Cashflow/EPS, Schulden/EK", "noch nicht im Kern", "mut"),
            ("Aktien ausst. / Float", "noch nicht im Kern", "mut"),
            ("Inst. Eigner (13F)", "noch nicht angebunden", "mut"),
            ("Nächste Zahlen", "keine Termindaten", "mut")]
    ui.html_panel("A · Jahre & Qualität", "TTM", ui.kv(rows))


def _checks(row: dict | None) -> None:
    if not row or not row.get("checks"):
        ui.html_panel("Regel-Check", "", ui.empty("Aktie nicht im letzten Screen."))
        return
    texts = D.rule_texts()
    items = []
    for k, v in row["checks"].items():
        rid = k.split("_")[0].replace("+", "").replace("bull", "")
        text = CHECK_TEXT.get(k) or texts.get(k) or texts.get(rid) or k
        if k in WARN_TRUE:
            g, c = ("✕", "dn") if v else ("●", "up") if v is not None else ("–", "mut")
        else:
            g, c = ui.rule_glyph(v)
            c = {"r1": "up", "r0": "dn", "rn": "mut"}[c]
        fm = row.get("fund_metrics") if isinstance(row.get("fund_metrics"), dict) else {}
        path = {"A-01": fm.get("a01_path"), "A-05": fm.get("a05_path")}.get(k)
        if k == "C-02" and fm.get("eps_q_turnaround"):
            path = "turnaround"
        if v and path and path not in ("rising", "roe"):
            text = f"erfüllt über: {PATH_TEXT.get(path, path)}"
        items.append(f'<li style="display:grid;grid-template-columns:18px 76px minmax(0,1fr);gap:6px;padding:4px 12px">'
                     f'<span class="{c}">{g}</span><span class="mut">{ui.esc(k)}</span>'
                     f'<span style="white-space:normal" title="{ui.esc(texts.get(rid, ""))}">{ui.esc(text[:90])}</span></li>')
    tier = row.get("tier")
    ui.html_panel("Regel-Check", f"warum Tier {tier}",
                  f'<ul style="list-style:none;margin:0;padding:6px 0;font-family:var(--mono);font-size:12px">{"".join(items)}</ul>')

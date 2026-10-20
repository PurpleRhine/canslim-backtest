"""F5 Journal & Review (Mockup Journal.dc.html) – die wichtigste Ansicht."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from terminal import analytics as A
from terminal import data as D
from terminal import plotly_theme as T
from terminal import ui
from terminal.views import common

SOURCE_TEXT = {"paper": "Paper", "live": "Live", "backtest": "Backtest", "signal": "Signale"}
MARKET_SHORT = {"confirmed_uptrend": ("Aufwärts", "up"), "uptrend_under_pressure": ("Druck", "amb"),
                "correction": ("Korrektur", "dn")}


def render() -> None:
    common.page_top("journal")
    root = D.root()
    sources = D.available_sources(root)
    if not sources:
        ui.html_panel("Trade-Journal", "", ui.empty(
            "Noch keine Trades. Quellen: Alpaca-Fills (Paper/Live), data/signals.jsonl (Signalmodus) oder "
            "ein Backtest (canslim backtest). Im Signalmodus hält der Kern keine Positionen und erzeugt daher "
            "keine Verkaufssignale – geschlossene Trades entstehen erst im Paper- oder Live-Modus."))
        return
    c1, c2 = st.columns([3, 2])
    with c1:
        source = st.segmented_control("QUELLE", sources, default=sources[0], key="j_source",
                                      format_func=lambda s: SOURCE_TEXT.get(s, s)) or sources[0]
    with c2:
        period = st.segmented_control("ZEITRAUM", ["3M", "12M", "alles"], default="12M", key="j_period") or "12M"

    allt = D.trades(root, source)
    today = (allt["exit_date"].max() if source == "backtest" and len(allt) else pd.Timestamp.today()).normalize() \
        if len(allt) else pd.Timestamp.today().normalize()
    t = A.filter_period(allt, period, today)
    c = A.closed(t)
    if c.empty:
        ui.html_panel("Trade-Journal", f"{SOURCE_TEXT.get(source, source)} · {period}",
                      ui.empty("Noch keine geschlossenen Trades in diesem Zeitraum."))
        _trade_table(t, source)
        return

    _kpis(t)
    a, b, d = st.columns([1, 1.1, 1.1])
    with a:
        _quadrant(t)
    with b:
        _r_hist(t)
    with d:
        _mfe_scatter(t)
    a, b, d = st.columns([1, 1.4, 0.8])
    with a:
        _exit_reasons(t)
    with b:
        _by_feature(t)
    with d:
        _drift(t)
    _trade_table(t, source)


def _kpis(t: pd.DataFrame) -> None:
    k = A.journal_kpis(t)
    ratio_ok = pd.notna(k["ratio"]) and k["ratio"] >= 3
    ui.kpis([
        ("Trades", str(k["n"]), f"{k['wins']} Gewinner · {k['losses']} Verlierer", "mut", ""),
        ("Trefferquote", ui.pct(k["hit_rate"], 0, sign=False), "Buch: 3–4 von 10 reicht", "mut", ""),
        ("Ø Gewinn", ui.pct(k["avg_win"]), f"Median {ui.pct(k['median_win'])}", "mut", "up"),
        ("Ø Verlust", ui.pct(k["avg_loss"]), "Ziel 5–6 % · max. 8 %",
         "up" if pd.notna(k["avg_loss"]) and k["avg_loss"] >= -6 else "amb", "dn"),
        ("Gewinn / Verlust", f"{ui.num(k['ratio'], 1)} : 1", "Ziel ≥ 3 : 1 " + ("✓" if ratio_ok else "✕"),
         "up" if ratio_ok else "dn", ""),
        ("Erwartungswert", ui.pct(k["expectancy"]), f"pro Trade · {ui.num(k['expectancy_r'], 2, True)} R",
         ui.cls(k["expectancy"]), ui.cls(k["expectancy"])),
        ("Regelquote", ui.pct(k["rule_ok"] / k["n"] * 100, 0, sign=False), f"{k['rule_ok']} / {k['n']} regelkonform",
         "up" if k["rule_ok"] == k["n"] else "amb", ""),
        ("Ø Haltedauer", f"{ui.num(k['days'], 0)} T",
         f"Gewinner {ui.num(k['days_win'], 0)} T · Verlierer {ui.num(k['days_loss'], 0)} T", "mut", ""),
    ])


def _quadrant(t: pd.DataFrame) -> None:
    q = A.process_quadrant(t)
    body = f"""<div class="t-body"><div class="quad">
      <div></div><div class="mut" style="text-align:center">GEWINN</div><div class="mut" style="text-align:center">VERLUST</div>
      <div class="mut" style="display:flex;align-items:center">REGEL-<br>KONFORM</div>
      <div class="cell q-ok-win"><span class="n">{q['ok_win']}</span><span class="d">verdient · so weiter</span></div>
      <div class="cell q-ok-loss"><span class="n">{q['ok_loss']}</span><span class="d">Lehrgeld · System arbeitet</span></div>
      <div class="mut" style="display:flex;align-items:center">REGEL-<br>VERSTOSS</div>
      <div class="cell q-bad-win"><span class="n">{q['bad_win']}</span><span class="d">Glück · nicht wiederholen</span></div>
      <div class="cell q-bad-loss"><span class="n">{q['bad_loss']}</span><span class="d">vermeidbar · Ursache prüfen</span></div>
    </div><div class="t-note" style="padding-top:10px">Regelkonform = Einstieg ≤ 5 % über Pivot · Breakout-Vol ≥ +40 % ·
    Markt ≠ Correction · Tier A/B · Stop eingehalten (≤ 8 % + 0,5 % Slippage) · kein Verkauf während der
    8-Wochen-Haltefrist. Fehlende Einstiegsdaten zählen nicht als Verstoß (–).</div></div>"""
    ui.html_panel("Prozess × Ergebnis", "War der Trade sinnvoll?", body)


def _r_hist(t: pd.DataFrame) -> None:
    h = A.r_histogram(t)
    colors = {"loss": T.DOWN, "flat": "#55606E", "win": T.UP}
    with ui.panel("rhist", "Verteilung der Ergebnisse", "in R (1 R = 8 % Stop-Abstand)"):
        f = T.fig(230, margin=dict(l=36, r=12, t=18, b=28), showlegend=False, bargap=0.25)
        f.add_bar(x=[l for l, _, _ in h], y=[n for _, n, _ in h], marker_color=[colors[s] for _, _, s in h],
                  text=[n for _, n, _ in h], textposition="outside", hovertemplate="%{x}: %{y} Trades<extra></extra>")
        f.update_yaxes(visible=False)
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)
        st.html('<div class="t-note" style="padding:0 12px 10px">Gesund: Verluste eng bei −0,5 bis −1 R (Stops greifen), '
                'rechter Schwanz lang. Verluste unter −1 R = Stop nicht eingehalten oder Gap.</div>')


def _mfe_scatter(t: pd.DataFrame) -> None:
    c = A.closed(t).dropna(subset=["mfe"])
    with ui.panel("mfe", "Max. Buchgewinn (MFE) vs. Ergebnis", "Gewinne zurückgegeben?"):
        if c.empty:
            st.html(ui.empty("Keine Kursdaten für MFE vorhanden."))
            return
        f = T.fig(260, margin=dict(l=44, r=12, t=12, b=40), showlegend=False)
        xmax = max(20.0, float(c["mfe"].max()) * 1.1)
        ymin, ymax = min(-20.0, float(c["return_pct"].min()) * 1.1), max(20.0, float(c["return_pct"].max()) * 1.1)
        f.add_shape(type="rect", x0=15, x1=xmax, y0=ymin, y1=0, fillcolor=T.DOWN, opacity=0.08, line_width=0)
        f.add_annotation(x=xmax, y=ymin, xanchor="right", yanchor="bottom", showarrow=False,
                         text="≥ +15 % gelaufen, im Minus raus (LOSS-10)", font=dict(color="#FF9A9D", size=10))
        f.add_shape(type="line", x0=0, y0=0, x1=min(xmax, ymax), y1=min(xmax, ymax),
                    line=dict(color="#55606E", dash="dash"))
        for side, color in ((c["return_pct"] > 0, T.UP), (c["return_pct"] <= 0, T.DOWN)):
            s = c[side]
            f.add_scatter(x=s["mfe"], y=s["return_pct"], mode="markers", marker=dict(color=color, size=7, opacity=0.85),
                          customdata=np.stack([s["symbol"], s["entry_date"].dt.strftime("%d.%m.%Y")], axis=-1),
                          hovertemplate="%{customdata[0]} %{customdata[1]}<br>MFE %{x:.1f} % · Ergebnis %{y:.1f} %<extra></extra>")
        f.update_xaxes(title="MFE (max. Buchgewinn während des Trades) %", range=[0, xmax])
        f.update_yaxes(title="Ergebnis %", range=[ymin, ymax])
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)


def _exit_reasons(t: pd.DataFrame) -> None:
    s = A.exit_reason_stats(t)
    if s.empty:
        ui.html_panel("Exit-Gründe", "Anzahl · Ø Ergebnis", ui.empty("Keine geschlossenen Trades."))
        return
    mx = s["count"].max()
    color = lambda lbl, r: T.ACCENT if lbl == "Manuell" else T.INFO if "Breakeven" in lbl else (T.UP if r > 0 else T.DOWN)  # noqa: E731
    rows = [(r.label, r.count / mx, color(r.label, r.avg_return), str(r.count), ui.pct(r.avg_return), ui.cls(r.avg_return))
            for r in s.itertuples()]
    ui.html_panel("Exit-Gründe", "Anzahl · Ø Ergebnis", ui.bar_rows(rows))


def _by_feature(t: pd.DataFrame) -> None:
    g = A.group_stats(t)
    if g.empty:
        ui.html_panel("Was funktioniert?", "Ø R · Treffer", ui.empty("Zu wenige Trades."))
        return
    rows = [[(f'<span class="mut">{ui.esc(r.group)} ·</span> {ui.esc(r.value)}', ""), str(r.n), ui.pct(r.hit, 0, False),
             (ui.pct(r.avg_win), "up"), (ui.pct(r.avg_loss), "dn"), (f"{ui.num(r.avg_r, 2, True)} R", ui.cls(r.avg_r))]
            for r in g.itertuples()]
    ui.html_panel("Was funktioniert? · Ergebnis nach Merkmal beim Einstieg", "Ø R · Treffer",
                  ui.table(["MERKMAL", "TRADES", "TREFFER", "Ø GEWINN", "Ø VERLUST", "Ø R"], rows))


def _drift(t: pd.DataFrame) -> None:
    d = A.drift_summary(t)
    if not d or (d["stop_n"] == 0 and d["target_n"] == 0):
        ui.html_panel("Nach dem Verkauf", "Kurs +20 Handelstage",
                      ui.empty("Noch keine Ausstiege, die 20 Handelstage zurückliegen."))
        return
    body = ui.kv([("Stop-Exits: Aktie danach", f"Ø {ui.pct(d['stop_drift'])} ({d['stop_n']})", ui.cls(d["stop_drift"])),
                  ("Gewinnziel-Exits: danach", f"Ø {ui.pct(d['target_drift'])} ({d['target_n']})", ui.cls(d["target_drift"])),
                  ("… davon > +20 % weiter", f"{d['target_runners']} von {d['target_n']}", "amb"),
                  ("Zurückgekauft (B-22, ≤ 60 Tage)", str(d["rebought"]), "")])
    body += ('<div class="t-note" style="padding:10px 12px">Fallen Aktien nach dem Stop weiter, war der Stop richtig. '
             'Laufen Gewinnziel-Exits oft stark weiter, ist +20 % evtl. zu früh: Kandidat für den Backtest.</div>')
    ui.html_panel("Nach dem Verkauf", "Kurs +20 Handelstage", body)


def _trade_table(t: pd.DataFrame, source: str) -> None:
    if t.empty:
        return
    rows = []
    for r in t.sort_values("entry_date", ascending=False).itertuples():
        m, mc = MARKET_SHORT.get(r.market, ("—", "mut"))
        over_c = "dn" if pd.notna(r.over_pivot) and r.over_pivot > 5 else "mut"
        vol_c = "dn" if pd.notna(r.bo_vol) and r.bo_vol < 40 else "mut"
        is_open = pd.isna(r.exit_date)
        e_txt, e_cls = ui.check_mark(r.entry_ok)
        x_txt, x_cls = ui.check_mark(r.exit_ok)
        issues = "; ".join(r.issues) if isinstance(r.issues, list) and r.issues else ""
        rows.append([
            ui.sym_link(r.symbol, f"&trade={pd.Timestamp(r.entry_date):%Y-%m-%d}&src={source}"),
            (ui.esc(ui.date_de(r.entry_date)), "mut"), (ui.esc("offen" if is_open else ui.date_de(r.exit_date)), "mut"),
            str(r.days), r.tier if isinstance(r.tier, str) else "–", (ui.esc(A.base_label(r.base_type) or "–"), "mut"),
            (m, mc), (ui.pct(r.over_pivot), over_c), (ui.pct(r.bo_vol, 0), vol_c),
            (ui.pct(r.mae), "dn"), (ui.pct(r.mfe), "up"),
            (ui.pct(r.return_pct), ui.cls(r.return_pct)), (ui.num(r.r, 2, True), ui.cls(r.r)),
            (ui.esc("offen" if is_open else A.exit_label(r.reason_out)), "mut"),
            (ui.pct(r.drift20), ui.cls(r.drift20)),
            (f'<span title="{ui.esc(issues)}">{e_txt}</span>', e_cls), (x_txt, x_cls),
            ui.grade_badge(r.grade)])
    ui.html_panel("Trades", "Klick auf Symbol → Chart mit Ein- und Ausstieg",
                  ui.table(["SYMBOL", "EIN", "AUS", "TAGE", "TIER", "BASE", "MARKT", "ÜBER PIVOT", "BO-VOL", "MAE", "MFE",
                            "ERGEBNIS", "R", "EXIT-GRUND", "+20T DANACH", "EIN ✓", "AUS ✓", "NOTE"],
                           rows, left={13}, center={15, 16, 17}))

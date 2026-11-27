"""F6 System (Mockup System.dc.html): Backtest vs. Live vs. SPY, Kennzahlen, Monats-Heatmap, Läufe, Datenqualität."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from terminal import analytics as A
from terminal import data as D
from terminal import plotly_theme as T
from terminal import ui
from terminal.views import common

MONTHS = ["JAN", "FEB", "MÄR", "APR", "MAI", "JUN", "JUL", "AUG", "SEP", "OKT", "NOV", "DEZ"]


def render() -> None:
    common.page_top("system")
    root = D.root()
    stems = D.backtests_by_age(root)
    stem = None
    if len(stems) > 1:                       # mehrere Läufe (z. B. Varianten v2a/v2b/v2c): auswählen
        stem = st.selectbox("BACKTEST", stems, index=0, key="sys_bt")
    bt = D.load_backtest(root, stem) if stem else D.latest_backtest(root)
    acct = None if D.is_demo() else common.account(root)
    kind = "backtest" if D.is_demo() else "screen"
    spy = D.run_spy(root, (bt or {}).get("stem"))          # Sharadar-Lauf: SPY über den ganzen Zeitraum
    if spy is None:
        spy = D.index_bars(root, kind).get("SPY")
    tl = D.market(root, kind)
    left, right = st.columns([2.2, 1])
    with left:
        _curves(bt, acct, spy)
    with right:
        _stats(root, bt, acct, spy, tl)
    _heatmap(bt, tl)
    _compare(root, stems)
    _report(bt)
    a, b, c = st.columns([1.4, 1, 1])
    with a:
        _runs(root)
    with b:
        _quality(root)
    with c:
        _config(root)


LIGHTS = {"green": "🟢", "yellow": "🟡", "red": "🔴"}      # Ampel der Messlatte (Vorsprung, Sharpe, DD, Zeiträume, 3 J.)


def _compare(root: str, stems: list[str]) -> None:
    """Vergleich aller Backtest-Läufe (Varianten mit --set): Kennzahlen aus <name>.summary.json."""
    def f(x):                                # ältere Läufe: Zahlen teils als Text gespeichert ("14.9")
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    rows = []
    for s in stems:
        sm = D.backtest_summary(root, s)
        if not sm:
            continue
        st_, spy, tr, meta = sm.get("strategy", {}), sm.get("spy", {}), sm.get("trades", {}) or {}, sm.get("meta", {})
        st_, spy, tr = ({k: f(v) for k, v in d.items()} for d in (st_, spy, tr))
        changes = ", ".join(o.split(".")[-1] for o in meta.get("overrides", [])) or "–"
        bm = sm.get("benchmark") or {}                     # Messlatte (docs/FAHRPLAN.md); fehlt bei älteren Läufen
        per = bm.get("periods") or {}
        lights = "".join(LIGHTS.get(bm.get("lights", {}).get(k), "") for k in
                         ("excess", "sharpe", "drawdown", "periods", "rolling3y")) + (" ✅" if bm.get("passed") else "")
        rows.append([(ui.esc(s), ""), (f"{meta.get('start', '–')} – {meta.get('end', '–')}", "mut"),
                     (ui.pct(st_.get("cagr_pct")), ui.cls(st_.get("cagr_pct"))), ui.pct(spy.get("cagr_pct")),
                     (ui.pct(f(bm.get("excess_pa"))), ui.cls(f(bm.get("excess_pa")))),
                     ui.pct(f(per.get("bis 2021", {}).get("cagr"))), ui.pct(f(per.get("ab 2022", {}).get("cagr"))),
                     (ui.pct(st_.get("max_dd_pct")), "dn"), ui.num(tr.get("n"), 0), ui.pct(tr.get("hit_pct"), 0, False),
                     ui.num(tr.get("win_loss_ratio"), 1), ui.pct(f(sm.get("invested_avg_pct")), 0, False),
                     (ui.esc(str(meta.get("screen_days", "–"))), "mut"), (lights or "–", ""), (ui.esc(changes), "mut")])
    if not rows:
        return
    ui.html_panel("Backtest-Vergleich", "alle Läufe mit Bericht", ui.table(
        ["LAUF", "ZEITRAUM", "CAGR", "SPY", "VS. SPY", "BIS 2021", "AB 2022", "MAX DD", "TRADES", "TREFFER", "G/V",
         "Ø INVESTIERT", "SCREENS", "MESSLATTE", "ÄNDERUNGEN"],
        rows, left={0, 1, 12, 13, 14}))


def _report(bt) -> None:
    with ui.panel("report", "Backtest-Bericht", bt["stem"] if bt else ""):
        if not bt or not bt.get("report"):
            st.html(ui.empty("Kein Bericht zu diesem Backtest (entsteht mit `canslim backtest`)."))
            return
        with st.expander("Bericht anzeigen (Ergebnis, Regeln, Schwellen, verpasste Gewinner, Auffälligkeiten)"):
            st.markdown(bt["report"])
        if bt.get("diagnose_html"):
            with st.expander("Diagnose anzeigen (Grafiken mit Erklärungen: Auswahl, Ausstieg, Einstieg, Gewinner)"):
                st.download_button("Diagnose als HTML herunterladen (im Browser drucken → PDF)", bt["diagnose_html"],
                                   file_name=f"{bt['stem']}.diagnose.html", mime="text/html")
                components.html(bt["diagnose_html"], height=1400, scrolling=True)
        elif bt.get("diagnose"):
            with st.expander("Diagnose anzeigen (Watchlist halten, Kurs nach Verkauf, Einstiegs-Varianten, Gewinner)"):
                st.markdown(bt["diagnose"])
        else:
            st.caption(f"Diagnose fehlt – auf dem Server: canslim report {bt['stem']}")


def _curves(bt, acct, spy) -> None:
    with ui.panel("curves", "Backtest vs. Live vs. S&P 500", "log. Skala · ohne Claude"):
        if not bt or bt["equity"].empty:
            st.html(ui.empty("Noch kein Backtest (canslim backtest; Demo: canslim backtest --demo)."))
            return
        e = bt["equity"].astype(float)
        f = T.fig(320, margin=dict(l=52, r=12, t=28, b=28))
        f.add_scatter(x=e.index, y=e / e.iloc[0], name="Backtest", line=dict(color=T.ACCENT, width=1.8),
                      hovertemplate="%{x|%d.%m.%Y}: ×%{y:.2f}<extra>Backtest</extra>")
        if spy is not None:
            s = spy["close"].loc[e.index[0]:e.index[-1]]
            if len(s):
                f.add_scatter(x=s.index, y=s / s.iloc[0], name="SPY", line=dict(color=T.INFO, width=1.4),
                              hovertemplate="%{x|%d.%m.%Y}: ×%{y:.2f}<extra>SPY</extra>")
        live = acct["equity_series"] if acct else pd.Series(dtype=float)
        if len(live) > 1:
            anchor = e.loc[:live.index[0]]
            base = (anchor.iloc[-1] / e.iloc[0]) if len(anchor) else 1.0
            f.add_vrect(x0=live.index[0], x1=live.index[-1], fillcolor=T.UP, opacity=0.05, line_width=0,
                        annotation_text="LIVE", annotation_position="top left", annotation_font=dict(color=T.UP, size=11))
            f.add_scatter(x=live.index, y=live / live.iloc[0] * base, name=acct["source"], line=dict(color=T.UP, width=2.2),
                          hovertemplate="%{x|%d.%m.%Y}: ×%{y:.2f}<extra>Live</extra>")
        f.update_yaxes(type="log", tickprefix="×")
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)
        st.html(f'<div class="t-note" style="padding:0 12px 8px">Backtest: {ui.esc(bt["stem"])} · '
                f'{ui.date_de(e.index[0], True)} – {ui.date_de(e.index[-1], True)}</div>')


def _stats(root, bt, acct, spy, tl) -> None:
    if not bt or bt["equity"].empty:
        ui.html_panel("Backtest-Kennzahlen", "", ui.empty("Kein Backtest vorhanden."))
        return
    e = bt["equity"].astype(float)
    sb = A.perf_stats(e)
    sl = A.perf_stats(acct["equity_series"]) if acct and len(acct["equity_series"]) > 1 else {}
    ss = A.perf_stats(spy["close"].loc[e.index[0]:e.index[-1]]) if spy is not None else {}
    tb = A.journal_kpis(D.trades(root, "backtest", bt["stem"]))
    tlive = A.journal_kpis(D.trades(root, acct["trade_source"])) if acct else {"n": 0}
    years = max((e.index[-1] - e.index[0]).days / 365.25, 1e-9)
    corr_share = (tl.states.loc[e.index[0]:e.index[-1]] == "correction").mean() * 100 if tl is not None else np.nan

    def ratio(k):
        return f"{ui.num(k['ratio'], 1)} : 1" if k.get("n") and pd.notna(k.get("ratio")) else "—"
    rows = [("CAGR", ui.pct(sb.get("cagr")), ui.pct(sl.get("cagr")) if sl else "—", ui.pct(ss.get("cagr"))),
            ("Max. Drawdown", ui.pct(sb.get("max_dd")), ui.pct(sl.get("max_dd")) if sl else "—", ui.pct(ss.get("max_dd"))),
            ("Sharpe", ui.num(sb.get("sharpe"), 2), ui.num(sl.get("sharpe"), 2) if sl else "—", ui.num(ss.get("sharpe"), 2)),
            ("Trades / Jahr", ui.num(tb["n"] / years, 1) if tb["n"] else "0", str(tlive["n"]) if acct else "—", "—"),
            ("Trefferquote", ui.pct(tb.get("hit_rate"), 0, False) if tb["n"] else "—",
             ui.pct(tlive.get("hit_rate"), 0, False) if tlive["n"] else "—", "—"),
            ("Ø Gewinn / Ø Verlust", ratio(tb), ratio(tlive), "—"),
            ("Zeit in Correction", ui.pct(corr_share, 0, False), "—", "—")]
    body = ui.table(["KENNZAHL", "BACKTEST", "LIVE", "SPY"], [[(k, "mut"), b, l, (s, "mut")] for k, b, l, s in rows])
    body += ('<div class="t-note" style="padding:8px 12px;color:#FFB020;border-top:1px solid #1F2733">⚠ Universum ohne '
             'delistete Aktien → Backtest wahrscheinlich zu optimistisch (Survivorship Bias).</div>')
    ui.html_panel("Backtest-Kennzahlen", f"Parameter {D.git_info().get('commit') or '—'}", body)


def _heatmap(bt, tl) -> None:
    if not bt or bt["equity"].empty:
        ui.html_panel("Monatsrenditen Backtest", "", ui.empty("Kein Backtest vorhanden."))
        return
    m = A.monthly_returns(bt["equity"].astype(float), tl.states if tl is not None else None)
    rows_html = []
    for y, g in m.groupby("year"):
        cells = []
        by_m = {int(r.month): r for r in g.itertuples()}
        for mon in range(1, 13):
            r = by_m.get(mon)
            if r is None or pd.isna(r.ret):
                cells.append('<td class="hm" style="background:#0B0F14"></td>')
                continue
            a = min(1.0, abs(r.ret) / 8)
            bg = "#1A2029" if r.corr else (f"rgba(47,208,139,{0.12 + a * 0.55:.2f})" if r.ret >= 0 else
                                           f"rgba(255,107,111,{0.12 + a * 0.55:.2f})")
            fg = "#8B97A8" if r.corr else "#E3E8EF"
            cells.append(f'<td class="hm" style="background:{bg};color:{fg};border:1px solid #07090C">{ui.num(r.ret, 1)}</td>')
        tot = (np.prod(1 + g["ret"].fillna(0) / 100) - 1) * 100
        rows_html.append(f'<tr><td class="hm mut" style="text-align:left;padding-left:12px">{y}</td>{"".join(cells)}'
                         f'<td class="hm {ui.cls(tot)}" style="font-weight:600">{ui.pct(tot)}</td></tr>')
    head = "".join(f'<th class="hm mut">{m_}</th>' for m_ in MONTHS)
    body = (f'<div class="scroll"><table style="width:100%;border-collapse:collapse;min-width:760px;font-family:var(--mono);'
            f'font-size:11px"><thead><tr><th class="hm mut" style="text-align:left;padding-left:12px">JAHR</th>{head}'
            f'<th class="hm amb">JAHR</th></tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>')
    st.html('<style>.hm{text-align:center;padding:6px 2px;font-family:var(--mono);font-size:11px}</style>')
    ui.html_panel("Monatsrenditen Backtest", "% · grün positiv · rot negativ · grau = Markt in Korrektur", body)


def _runs(root: str) -> None:
    runs = D.systemd_runs()
    if runs:
        rows = []
        for r in runs[:10]:
            dur = (r["end"] - r["start"]).total_seconds() if r["end"] else None
            dtxt = f"{int(dur // 60)}:{int(dur % 60):02d}" if dur is not None else "—"
            sc = {"OK": "up", "FEHLER": "dn"}.get(r["status"], "amb")
            rows.append([(ui.dt_de(r["start"]), "mut"), r["job"], (r["status"], sc), dtxt, (ui.esc(r["msg"]), "mut l")])
        ui.html_panel("Läufe", "systemd-Timer · New-York-Zeit",
                      ui.table(["ZEIT (ET)", "JOB", "STATUS", "DAUER", "ERGEBNIS"], rows, left={4}))
        return
    rows = []
    for d, p in reversed(D.run_files(root)[-6:]):
        ts = pd.Timestamp(Path(p).stat().st_mtime, unit="s", tz="UTC").tz_convert("America/New_York")
        df, _ = D.load_run(str(p))
        rows.append([(ui.dt_de(ts), "mut"), "screen", ("OK", "up"), "—", (f"{len(df)} Aktien im Ergebnis", "mut l")])
    for day in reversed(D.journal(root)[-6:]):
        rows.append([(ui.date_de(pd.Timestamp(day["date"]), True), "mut"), "daily", ("OK", "up"), "—",
                     (f"{len(day.get('events', []))} Ereignisse", "mut l")])
    note = ('<div class="t-note" style="padding:8px 12px">systemd-Journal nicht lesbar (Benutzer `canslim` braucht die '
            'Gruppe systemd-journal) – Ersatzanzeige aus den Lauf-Dateien.</div>')
    ui.html_panel("Läufe", "aus Lauf-Dateien", (ui.table(["ZEIT (ET)", "JOB", "STATUS", "DAUER", "ERGEBNIS"], rows, left={4})
                                                 if rows else ui.empty("Noch keine Läufe.")) + note)


def _quality(root: str) -> None:
    lr = D.latest_run(root)
    rows = []
    bars_dir = Path(root) / "bars"
    files = list(bars_dir.glob("*.parquet")) if bars_dir.exists() and not D.is_demo() else []
    if files:
        last = {}
        for f in files[:8000]:
            try:
                last[f.stem] = pd.read_parquet(f, columns=["close"]).index[-1]
            except (OSError, ValueError, IndexError):
                continue
        newest = max(last.values()) if last else None
        fresh = sum(1 for d in last.values() if d == newest)
        rows.append(("Kurse aktuell (Alpaca)", f"{ui.num(fresh, 0)} / {ui.num(len(last), 0)}", "up" if fresh == len(last) else "amb"))
        rows.append(("Rohkurse für Preisfilter", "close_raw vorhanden" if "close_raw" in pd.read_parquet(files[0]).columns
                     else "fehlen (alter Stand)", ""))
    else:
        rows.append(("Kurse (Alpaca)", "synthetisch (Demo)" if D.is_demo() else "keine Kursablage", "amb"))
    rows.append(("Volumen-Feed", "SIP · Tagesvolumen inkl. Vor-/Nachbörse", "mut"))
    if lr and len(lr[1]):
        df = lr[1]
        fm = df["fund_metrics"].map(lambda x: x if isinstance(x, dict) else {})
        ch = df["checks"].map(lambda x: x if isinstance(x, dict) else {})
        has_eps = int(ch.map(lambda c: c.get("C-02") is not None).sum())
        rows.append(("Q-EPS vorhanden (im Screen)", f"{has_eps} / {len(df)}", "up" if has_eps == len(df) else "amb"))
        edgar = Path(root) / "edgar"
        if edgar.exists():
            n_facts = len(list(edgar.glob("facts_*.json*")))
            rows.append(("SEC-Dateien im Zwischenspeicher", ui.num(n_facts, 0), ""))
        ends = [m.get("last_quarter_end") for m in fm if m.get("last_quarter_end")]
        rows.append(("Älteste Fundamentaldaten", min(ends) if ends else "—", ""))
    else:
        rows.append(("Screening-Lauf", "keiner vorhanden", "amb"))
    ui.html_panel("Datenqualität", "letzter Screen", ui.kv(rows))


def _config(root: str) -> None:
    g = D.git_info()
    mode = D.trading_mode()
    cost, n = A.llm_cost_month(D.llm_usage_safe(root), pd.Timestamp.now(tz="America/New_York"))
    rows = [("Claude-API (Monat)", f"{ui.usd(cost, 2)} · {n} Anfragen" if n else "nicht genutzt", "" if n else "mut"),
            ("params.yaml", f"Commit {g.get('commit') or '—'}", ""),
            ("Letzte Parameteränderung", g.get("params_changed") or "—", ""),
            ("Handelsmodus", mode, "dn" if mode == "live" else "blu"),
            ("Datenordner", root, "mut")]
    for unit in ("canslim-screen", "canslim-daily"):
        n = D.next_run(unit)
        rows.append((f"Nächster Lauf {unit.split('-')[1]}", f"{ui.dt_de(n)} ET" if n else "—", ""))
    ui.html_panel("Kosten & Konfiguration", "", ui.kv(rows))

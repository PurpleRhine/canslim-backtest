"""F2 Markt (Mockup Markt.dc.html): Zustand, Distribution Days, Indexchart, Warnpanel, Marktbreite, Historie."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

from terminal import analytics as A
from terminal import data as D
from terminal import plotly_theme as T
from terminal import ui
from terminal.views import common

STATE_COLORS = {"confirmed_uptrend": "#1E5C43", "uptrend_under_pressure": "#7A5A12", "correction": "#6A2A2D"}
STATUS = {"OK": ("#2FD08B", "#1E5C43"), "BEOB": ("#FFB020", "#5A4410"), "WARN": ("#FF6B6F", "#6A2A2D"),
          "–": ("#8B97A8", "#1F2733")}


def render() -> None:
    tl, state, summary = common.page_top("markt")
    root = D.root()
    idx = D.direction_bars(root)            # M2: S&P 500 und Nasdaq, live mit Börsenvolumen (M1)
    if tl is None or not idx:
        ui.html_panel("Marktzustand (M)", "", ui.empty("Keine Indexdaten (SPY/QQQ). Erst `canslim screen` bzw. "
                                                        "`canslim market` laufen lassen (Demo: TERMINAL_DEMO=1)."))
        return
    P = D.params()
    mp = P.get("implementation", {}).get("market", {})
    dd_cfg = P.get("canslim_params", {}).get("M_market", {}).get("distribution_day", {})
    decline = abs(dd_cfg.get("index_change_pct_lt", -0.2))
    stall = mp.get("stall_max_gain_pct", 0.2)
    window = mp.get("distribution_window_days", 25)
    count_stall = dd_cfg.get("also_count_stall_days", True)
    ledgers = {s: A.day_ledger(b, decline, stall, window) for s, b in idx.items()}

    _tiles(tl, state, summary, idx, ledgers, window, count_stall, mp.get("distribution_sell_count", 5))
    st.html(f'<div class="t-note" style="padding:2px 0">Marktrichtung aus {ui.esc(", ".join(idx))} · Volumen: '
            f'{ui.esc(D.volume_source(root))} · Follow-Through Day ab +{ui.num(mp.get("ftd_min_gain_pct", 1.7), 2)} % '
            f'(Regelwerk §12.1)</div>')
    sym = st.segmented_control("INDEX", list(idx), default="QQQ" if "QQQ" in idx else list(idx)[0], key="m_idx") \
        or list(idx)[0]
    _index_chart(sym, idx[sym], tl, ledgers[sym], count_stall)
    a, b = st.columns(2)
    with a:
        _ledger(ledgers, idx, count_stall)
    with b:
        _warnings(root, idx, ledgers)
    a, b = st.columns(2)
    with a:
        _breadth(root, idx)
    with b:
        _history(tl, idx)


def _tiles(tl, state, summary, idx, ledgers, window, count_stall, sell_count) -> None:
    text, bg, c = ui.STATE_TEXT.get(state, ("UNBEKANNT", "st-na", "mut"))
    ftd = A.ftd_info(tl.events, tl.states.index[-1], tl.states.index)
    sub = {"confirmed_uptrend": "Neukäufe erlaubt", "uptrend_under_pressure": "keine Neukäufe (BUY-01) · Stops enger (LOSS-03)",
           "correction": "keine Neukäufe · warten auf Follow-Through Day"}.get(state, "")
    if ftd:
        sub += f" · letzter FTD {ui.date_de(ftd['date'], True)} ({ftd['index']}, Tag {ftd['rally_day']}, {ui.pct(ftd['pct'])})"
    tiles = [f'<div class="{bg}"><div style="font-size:11px;letter-spacing:.06em;opacity:.8">MARKTZUSTAND (M)</div>'
             f'<div style="font-size:20px;font-weight:600">{text}</div><div style="font-size:11px;opacity:.85;white-space:normal">{ui.esc(sub)}</div></div>']
    counts = summary.get("distribution_days", {})
    reset = ftd["date"] if ftd else None
    for s, led in ledgers.items():
        cells = A.dd_cells(led, idx[s].index, window, count_stall, reset)
        n = counts.get(s, sum(cells))
        live = A.counting_days(led, idx[s].index, window, count_stall, reset)
        exp = ui.date_de(live["expires"].min()) if live is not None and len(live) else "—"
        cl = "dn" if n >= sell_count else "amb" if n >= sell_count - 1 else "up"
        boxes = "".join(f'<div class="{"hit" if h else ""}"></div>' for h in cells)
        tiles.append(f'<div><div style="font-size:11px;color:#8B97A8;letter-spacing:.06em">DISTRIBUTION DAYS · {s}</div>'
                     f'<div style="display:flex;align-items:baseline;gap:8px"><span style="font-size:22px" class="{cl}">{n}</span>'
                     f'<span class="mut" style="font-size:12px">/ {sell_count} bis „Correction“</span></div>'
                     f'<div class="cells" aria-label="Letzte {window} Handelstage">{boxes}</div>'
                     f'<div style="font-size:11px;color:#8B97A8">ältester verfällt {exp}</div></div>')
    st.html(f'<section class="tiles">{"".join(tiles)}</section>')


def _index_chart(sym: str, b: pd.DataFrame, tl, led: pd.DataFrame, count_stall: bool) -> None:
    title = {"QQQ": "Nasdaq (QQQ-Kurs)", "SPY": "S&P 500 (SPY-Kurs)", "DIA": "Dow Jones (DIA-Proxy)"}.get(sym, sym)
    with ui.panel("idx", f"{title} · Tageschart mit Distribution Days & Follow-Through", "6 Monate"):
        ma50, ma200 = b["close"].rolling(50).mean(), b["close"].rolling(200).mean()
        start = b.index[-1] - pd.DateOffset(months=6)
        w = b.loc[start:]
        f = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24], vertical_spacing=0.03)
        f.update_layout(template="terminal", height=440, margin=dict(l=52, r=12, t=28, b=24),
                        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.06, x=0))
        for a_, z in A.correction_phases(tl.states.loc[start:]):
            f.add_vrect(exclude_empty_subplots=False, x0=a_, x1=z, fillcolor=T.CORR, opacity=0.5, line_width=0, layer="below",
                        annotation_text="MARKET IN CORRECTION", annotation_position="top left",
                        annotation_font=dict(color="#FF9A9D", size=10), row=1, col=1)
        f.add_candlestick(x=w.index, open=w["open"], high=w["high"], low=w["low"], close=w["close"], name=sym,
                          increasing=dict(line_color=T.UP, fillcolor=T.UP), decreasing=dict(line_color=T.DOWN, fillcolor=T.DOWN),
                          showlegend=False, row=1, col=1)
        f.add_scatter(x=w.index, y=ma50.loc[start:], name="50-Tage-Linie", line=dict(color=T.INFO, width=1.4), row=1, col=1)
        f.add_scatter(x=w.index, y=ma200.loc[start:], name="200-Tage-Linie", line=dict(color=T.PURPLE, width=1.4), row=1, col=1)
        dd = led[(led["date"] >= start) & (led["type"] == "Distribution")] if len(led) else led
        st_d = led[(led["date"] >= start) & (led["type"] == "Stall Day")] if len(led) and count_stall else led.iloc[0:0]
        for days, name, sym_, col in ((dd, "Distribution Day", "triangle-up", T.ACCENT), (st_d, "Stall Day", "triangle-up-open", T.ACCENT)):
            if len(days):
                f.add_scatter(x=days["date"], y=w.loc[days["date"], "low"] * 0.992, mode="markers", name=name,
                              marker=dict(symbol=sym_, color=col, size=9),
                              customdata=np.stack([days["pct"], days["vol_chg"]], axis=-1),
                              hovertemplate="%{x|%d.%m.%Y}: %{customdata[0]:.2f} % · Vol %{customdata[1]:+.0f} %<extra>" + name + "</extra>",
                              row=1, col=1)
        ftds = [e for e in tl.events if e.get("type") == "follow_through_day" and e.get("index") == sym
                and pd.Timestamp(e["date"]) >= start]
        if ftds:
            xs = [pd.Timestamp(e["date"]) for e in ftds]
            f.add_scatter(x=xs, y=[w.loc[x, "low"] * 0.985 for x in xs], mode="markers+text", name="Follow-Through Day",
                          text=["FTD"] * len(xs), textposition="bottom center", textfont=dict(color=T.UP),
                          marker=dict(symbol="triangle-up", color=T.UP, size=11), row=1, col=1)
        hit = set(dd["date"]) if len(dd) else set()
        colors = [T.ACCENT if d in hit else (T.UP_DIM if c >= o else T.DOWN_DIM) for d, o, c in zip(w.index, w["open"], w["close"])]
        f.add_bar(x=w.index, y=w["volume"], marker_color=colors, name="Volumen", showlegend=False,
                  hovertemplate="%{x|%d.%m.%Y}: %{y:,.0f}<extra>Volumen</extra>", row=2, col=1)
        f.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
        f.update_yaxes(title_text={"SPY": "VOL NYSE", "QQQ": "VOL NASDAQ"}.get(sym, "VOL")
                       if "Börse" in D.volume_source(D.root()) else "VOL", row=2, col=1)
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)


def _ledger(ledgers: dict, idx: dict, count_stall: bool) -> None:
    rows = []
    allrows = pd.concat([l.assign(index=s) for s, l in ledgers.items() if len(l)], ignore_index=True) \
        if any(len(l) for l in ledgers.values()) else pd.DataFrame()
    if allrows.empty:
        ui.html_panel("Distribution-Day-Protokoll", "Regel M-01", ui.empty("Keine Distribution Days im Datenzeitraum."))
        return
    if not count_stall:
        allrows = allrows[allrows["type"] == "Distribution"]
    ftds = [pd.Timestamp(e["date"]) for e in (D.market(D.root()).events if D.market(D.root()) else [])
            if e.get("type") == "follow_through_day"]
    reset = max(ftds) if ftds else None
    for r in allrows.sort_values("date", ascending=False).head(14).itertuples():
        rows.append([(ui.esc(ui.date_de(r.date, True)), "mut"), r.index,
                     (r.type, "amb" if r.type == "Distribution" else "mut"), (ui.pct(r.pct, 2), ui.cls(r.pct)),
                     ui.pct(r.vol_chg, 0),
                     (("durch FTD zurückgesetzt" if reset is not None and r.date <= reset else ui.esc(ui.date_de(r.expires, True))), "mut")])
    ui.html_panel("Distribution-Day-Protokoll", "Regel M-01: > 0,2 % Minus bei höherem Volumen",
                  ui.table(["DATUM", "INDEX", "TYP", "VERÄND.", "VOL VS. VORTAG", "VERFÄLLT"], rows))


def _warnings(root: str, idx: dict, ledgers: dict) -> None:
    items = []
    lr = D.latest_run(root)
    watch = list(lr[1].query("tier in ['A','B']")["symbol"]) if lr and len(lr[1]) else []
    acct = common.account(root)
    held = [p["symbol"] for p in acct["positions"]] if acct else []
    items.append(("–", "Leader in Late-Stage-Bases", "M-07", "Anteil der Watchlist mit 3rd/4th-stage-Breakout",
                  "keine Daten (Kern zählt keine Stages)"))
    rev = {s: A.top_reversals(b) for s, b in idx.items()}
    n_rev = sum(len(v) for v in rev.values())
    items.append(("WARN" if n_rev else "OK", "Top-Reversal im Index", "M-07", "neues Hoch intraday, Schluss am Tagestief",
                  ", ".join(f"{s} {ui.date_de(d)}" for s, v in rev.items() for d in v) or "keins (20 T)"))
    leaders = sorted(set(held + watch))
    climax = A.climax_runs(D.bars_many(root, leaders), leaders) if leaders else []
    items.append(("BEOB" if climax else "OK", "Climax-Runs bei Leadern", "SELL-04", "7 von 8 Tagen im Plus (Positionen + Watchlist)",
                  f"{len(climax)}" + (f" ({', '.join(climax[:3])})" if climax else "")))
    items.append(("–", "Rotation in defensive Sektoren", "M-09", "Rang XLU / XLP / GLD unter Sektor-ETFs",
                  "keine Daten (Sektor-ETFs werden nicht geladen)"))
    items.append(("–", "Fed-Zinserhöhungen in Folge", "M-10", "Warnung ab 3", "nicht angebunden (keine FRED-Quelle)"))
    stalls = {s: int(((l["type"] == "Stall Day") & (l["date"] >= idx[s].index[-25])).sum()) if len(l) else 0
              for s, l in ledgers.items()}
    n_st = sum(stalls.values())
    items.append(("WARN" if n_st >= 3 else "BEOB" if n_st else "OK", "Hohes Volumen ohne Fortschritt", "M-11",
                  "Stall Days im 25-Tage-Fenster", " · ".join(f"{s} {n}" for s, n in stalls.items())))
    ub = D.universe_breadth(root)
    nh, nl = ub["new_highs"], ub["new_lows"]
    state = "–" if pd.isna(nh) else ("WARN" if nl > nh else "OK")
    items.append((state, "Neue Hochs vs. neue Tiefs", "M-07", f"Universum ({ub['n']} Aktien), 10-Tage-Ø",
                  "keine Daten" if pd.isna(nh) else f"{ui.num(nh, 0)} / {ui.num(nl, 0)}"))
    trades = D.trades(root, acct["trade_source"]) if acct else None
    if trades is not None and len(trades):
        last5 = trades.sort_values("entry_date").tail(5)
        cur = [p for p in (acct["positions"] if acct else [])]
        price = {p["symbol"]: p["price"] for p in cur}
        def in_profit(r):
            if pd.notna(r.exit_date):
                return r.return_pct > 0
            return price.get(r.symbol, np.nan) > r.entry_price
        n_up = sum(bool(in_profit(r)) for r in last5.itertuples())
        items.append(("WARN" if n_up == 0 else "OK", "Letzte 5 eigene Käufe", "S.217", "Warnung, wenn keiner im Gewinn ist",
                      f"{n_up} von {len(last5)} im Plus"))
    else:
        items.append(("–", "Letzte 5 eigene Käufe", "S.217", "Warnung, wenn keiner im Gewinn ist", "noch keine Käufe"))
    lis = []
    for status, name, rid, hint, val in items:
        c, bc = STATUS[status]
        lis.append(f'<li style="display:grid;grid-template-columns:56px minmax(0,1fr) auto;gap:12px;padding:8px 12px;'
                   f'border-bottom:1px solid #151C25;align-items:center"><span style="font-weight:600;padding:2px 6px;'
                   f'text-align:center;border:1px solid {bc};color:{c}">{status}</span><span style="white-space:normal">'
                   f'<span style="color:#E3E8EF">{ui.esc(name)}</span><span class="mut"> · {rid}</span><br>'
                   f'<span class="mut" style="font-size:11px">{ui.esc(hint)}</span></span>'
                   f'<span style="text-align:right;white-space:normal;max-width:220px">{ui.esc(val)}</span></li>')
    ui.html_panel("Warnpanel – Sekundärsignale", "Nur Hinweis, keine harte Regel",
                  f'<ul style="list-style:none;margin:0;padding:0;font-family:var(--mono);font-size:12px">{"".join(lis)}</ul>')


def _breadth(root: str, idx: dict) -> None:
    with ui.panel("breadth", "Marktbreite – % des Universums über 50-Tage-Linie", "vs. Index"):
        ub = D.universe_breadth(root)
        s = ub["breadth"]
        if s is None or len(s) < 2:
            st.html(ui.empty("Keine Kursablage für das Universum (erst nach einem vollen Screen)."))
            return
        f = make_subplots(specs=[[{"secondary_y": True}]])
        f.update_layout(template="terminal", height=240, margin=dict(l=44, r=44, t=24, b=24),
                        legend=dict(orientation="h", y=1.1, x=0))
        f.add_scatter(x=s.index, y=s, name=f"% über 50T ({ub['n']} Aktien)", line=dict(color=T.ACCENT, width=1.8),
                      hovertemplate="%{x|%d.%m.%Y}: %{y:.0f} %<extra></extra>")
        ref = idx.get("QQQ") if "QQQ" in idx else next(iter(idx.values()))
        r = ref["close"].loc[s.index[0]:]
        f.add_scatter(x=r.index, y=r, name="QQQ" if "QQQ" in idx else "Index", line=dict(color=T.INFO, width=1.2),
                      opacity=0.8, secondary_y=True, hovertemplate="%{x|%d.%m.%Y}: %{y:.2f}<extra></extra>")
        f.update_yaxes(range=[0, 100], ticksuffix=" %", secondary_y=False)
        f.update_yaxes(showgrid=False, secondary_y=True)
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)


def _history(tl, idx: dict) -> None:
    states = tl.states.loc[tl.states.index[-1] - pd.DateOffset(months=12):]
    segs = A.state_segments(states)
    total = sum(n for _, n in segs) or 1
    bar = "".join(f'<div title="{ui.esc(s)}" style="flex:{n};background:{STATE_COLORS.get(s, "#1F2733")}"></div>' for s, n in segs)
    shares = A.state_shares(states)
    start, mid, end = states.index[0], states.index[len(states) // 2], states.index[-1]
    ev = [e for e in tl.events if pd.Timestamp(e["date"]) >= states.index[0]]
    corr = [e for e in ev if e["type"] == "market_in_correction"]
    ftds = [e for e in ev if e["type"] == "follow_through_day"]
    failed = 0
    for e in ftds:
        later = [c for c in corr if pd.Timestamp(e["date"]) < pd.Timestamp(c["date"])]
        if later and np.busday_count(pd.Timestamp(e["date"]).date(), pd.Timestamp(later[0]["date"]).date()) <= 6:
            failed += 1
    ref = idx.get("QQQ") if "QQQ" in idx else next(iter(idx.values()))
    drops = []
    for c in corr:
        d = pd.Timestamp(c["date"])
        after = ref["close"].loc[d:].iloc[:21]
        if len(after) > 1:
            drops.append((after.min() / after.iloc[0] - 1) * 100)
    body = (f'<div class="t-body" style="display:flex;flex-direction:column;gap:12px">'
            f'<div class="timeline" aria-label="Zeitleiste der Marktzustände">{bar}</div>'
            f'<div style="display:flex;justify-content:space-between" class="mut"><span>{start:%m/%y}</span>'
            f'<span>{mid:%m/%y}</span><span>{end:%m/%y}</span></div>'
            f'<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px">'
            f'<div><span class="up">■</span> Aufwärtstrend<br><span style="font-size:18px">{ui.pct(shares.get("confirmed_uptrend", 0), 0, False)}</span></div>'
            f'<div><span class="amb">■</span> unter Druck<br><span style="font-size:18px">{ui.pct(shares.get("uptrend_under_pressure", 0), 0, False)}</span></div>'
            f'<div><span class="dn">■</span> Korrektur<br><span style="font-size:18px">{ui.pct(shares.get("correction", 0), 0, False)}</span></div></div>'
            f'<div class="t-note">Signale {len(states)} Handelstage: {len(corr)}× Correction, {len(ftds)}× FTD '
            f'({failed} gescheitert innerhalb von 6 Tagen). Ø tiefster Stand des Index in den 20 Tagen nach einem '
            f'Correction-Signal: {ui.pct(np.mean(drops)) if drops else "—"}.</div></div>')
    ui.html_panel("Zustandshistorie (12 Monate)", "Wie viel Zeit in welchem Zustand", body)
    _ = total

"""F1 Cockpit (Mockup Main.dc.html)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots

from terminal import analytics as A
from terminal import data as D
from terminal import plotly_theme as T
from terminal import ui
from terminal.views import common

EVENT_LABELS = {"buy_order": ("KAUFORDER", "up"), "buy_filled": ("KAUF", "up"), "add_filled": ("NACHKAUF", "up"),
                "sell": ("VERKAUF", "dn"), "position_closed": ("GESCHLOSSEN", "dn"), "stop_set": ("STOP ↑", "blu"),
                "warning": ("WARNUNG", "amb"), "buy_expired": ("VERFALLEN", "mut"), "position_adopted": ("ÜBERNOMMEN", "mut"),
                "distribution_day": ("DIST. DAY", "amb"), "follow_through_day": ("FTD", "up"),
                "market_in_correction": ("KORREKTUR", "dn"), "screen": ("SCREEN", "mut"),
                "trim": ("TRIMMEN", "amb"), "trim_filled": ("GETRIMMT", "amb"), "kill_switch": ("KILL-SWITCH", "dn"), "kill_switch_resumed": ("KÄUFE FREI", "up"),
                "buys_blocked": ("KÄUFE GESPERRT", "dn"), "cash_quota_open": ("CASH-QUOTE", "amb"),
                "skipped_group_limit": ("GRUPPE VOLL", "mut"), "skipped_no_slot": ("KEIN PLATZ", "mut"),
                "skipped_no_cash": ("KEIN CASH", "mut"), "swap_buy_dropped": ("TAUSCH VERWORFEN", "mut"),
                "order_error": ("ORDER-FEHLER", "dn"), "market_volume_fallback": ("ETF-VOLUMEN", "amb")}


def render() -> None:
    root = D.root()
    acct = common.account(root)
    invested = None
    if acct:
        inv = sum(p["qty"] * p["price"] for p in acct["positions"] if pd.notna(p["price"]))
        invested = f"{ui.num(inv / acct['equity'] * 100, 1)} %" if acct["equity"] else None
    tl, state, summary = common.page_top("cockpit", invested)
    P = D.params()

    _kpis(root, acct, P)
    left, right = st.columns([2.4, 1])
    with left:
        _equity_chart(root, acct, tl)
    with right:
        _alerts(root, acct, tl)
    _positions(acct, P)
    left, right = st.columns([2.4, 1])
    with left:
        _watchlist(root)
    with right:
        _exposure(root, acct)
    _footer(root)


# --------------------------------------------------------------------------- KPIs
def _kpis(root: str, acct: dict | None, P: dict) -> None:
    if not acct:
        ui.html_panel("Konto", "", ui.empty("Alpaca nicht verbunden – Kennzahlen, Positionen und Equity-Kurve "
                                            "erscheinen, sobald ALPACA_API_KEY/SECRET in .env gesetzt sind "
                                            "(Demo: TERMINAL_DEMO=1)."))
        return
    eq_s = acct["equity_series"]
    today = eq_s.index[-1] if len(eq_s) else pd.Timestamp.today().normalize()
    day = acct["equity"] - acct["last_equity"]
    mtd = A.period_return(eq_s, today.replace(day=1) - pd.Timedelta(days=1))
    ytd = A.period_return(eq_s, pd.Timestamp(year=today.year, month=1, day=1) - pd.Timedelta(days=1))
    spy = D.index_bars(root, "backtest" if D.is_demo() else "screen").get("SPY")
    spy_ytd = A.period_return(spy["close"], pd.Timestamp(year=today.year, month=1, day=1) - pd.Timedelta(days=1)) \
        if spy is not None else np.nan
    dd = A.drawdown(eq_s.loc[today - pd.DateOffset(months=12):]) if len(eq_s) else pd.Series(dtype=float)
    risk = A.open_risk([{"symbol": p["symbol"], "price": p["price"], "qty": p["qty"]} for p in acct["positions"]],
                       {p["symbol"]: p["stop"] for p in acct["positions"] if p.get("stop")})
    n_max = A.max_positions(acct["equity"], P)
    trades = D.trades(root, acct["trade_source"])
    t12 = A.closed(A.filter_period(trades, "12M", today))
    k = A.journal_kpis(t12)
    risk_pct = risk["risk"] / acct["equity"] * 100 if acct["equity"] else np.nan
    unc = f" · ohne Stop: {', '.join(risk['uncovered'])}" if risk["uncovered"] else ""
    ui.kpis([
        ("Equity", ui.usd(acct["equity"]), acct["source"], "mut", ""),
        ("G/V heute", ui.usd(day, sign=True), ui.pct(day / acct["last_equity"] * 100 if acct["last_equity"] else np.nan, 2),
         ui.cls(day), ""),
        ("G/V MTD", ui.pct(mtd, 2), "seit Monatsanfang", ui.cls(mtd), ""),
        ("G/V YTD", ui.pct(ytd), f"SPY {ui.pct(spy_ytd)} · Alpha {ui.num(ytd - spy_ytd, 1, True)} pp", ui.cls(ytd), ""),
        ("Max. Drawdown", ui.pct(dd.min() if len(dd) else np.nan), f"aktuell {ui.pct(dd.iloc[-1] if len(dd) else np.nan)} vom Hoch",
         "dn", ""),
        ("Offenes Risiko", ui.pct(risk_pct, 1, False), f"{ui.usd(risk['risk'])} bis zu allen Stops{unc}", "amb", ""),
        ("Positionen", f"{len(acct['positions'])} / {n_max}", f"{max(0, n_max - len(acct['positions']))} Slot(s) frei", "mut", ""),
        ("Trefferquote 12M", ui.pct(k.get("hit_rate"), 0, False) if k["n"] else "—",
         f"Ø {ui.pct(k.get('avg_win'))} / Ø {ui.pct(k.get('avg_loss'))}" if k["n"] else "noch keine Trades", "mut", ""),
    ])


# --------------------------------------------------------------------------- Equity vs SPY
def _equity_chart(root: str, acct: dict | None, tl) -> None:
    with ui.panel("equity", "Equity vs. S&P 500 (indexiert = 100)", "12 Monate · täglich"):
        if not acct or len(acct["equity_series"]) < 2:
            st.html(ui.empty("Noch keine Equity-Historie (Alpaca-Portfolio-Historie bzw. Backtest)."))
            return
        eq = acct["equity_series"]
        eq = eq.loc[eq.index[-1] - pd.DateOffset(months=12):]
        spy = D.index_bars(root, "backtest" if D.is_demo() else "screen").get("SPY")
        f = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.04)
        f.update_layout(template="terminal", height=360, margin=dict(l=48, r=12, t=28, b=24),
                        legend=dict(orientation="h", y=1.07, x=0))
        tl_kind = D.market(root, "backtest" if D.is_demo() else "screen")
        for a, b in A.correction_phases(tl_kind.states.loc[eq.index[0]:] if tl_kind is not None else None):
            f.add_vrect(exclude_empty_subplots=False, x0=a, x1=b, fillcolor=T.CORR, opacity=0.55, line_width=0, layer="below", row="all", col=1)
        ie = A.indexed(eq)
        f.add_scatter(x=ie.index, y=ie, name=f"Strategie {ui.num(ie.iloc[-1], 1)}", line=dict(color=T.ACCENT, width=2),
                      hovertemplate="%{x|%d.%m.%Y}: %{y:.1f}<extra>Strategie</extra>", row=1, col=1)
        if spy is not None:
            s = A.indexed(spy["close"].loc[eq.index[0]:eq.index[-1]])
            f.add_scatter(x=s.index, y=s, name=f"SPY {ui.num(s.iloc[-1], 1) if len(s) else '—'}",
                          line=dict(color=T.INFO, width=1.5), hovertemplate="%{x|%d.%m.%Y}: %{y:.1f}<extra>SPY</extra>",
                          row=1, col=1)
        dd = A.drawdown(eq)
        f.add_scatter(x=dd.index, y=dd, name="Drawdown", fill="tozeroy", line=dict(color=T.DOWN, width=0.5),
                      fillcolor="rgba(255,107,111,.35)", hovertemplate="%{x|%d.%m.%Y}: %{y:.1f} %<extra>DD</extra>",
                      showlegend=False, row=2, col=1)
        f.update_yaxes(title_text="DD %", row=2, col=1)
        st.plotly_chart(f, config=T.CONFIG, width="stretch", theme=None)
        st.html('<div class="t-note" style="padding:0 12px 8px">Dunkelrot hinterlegt: Markt in Korrektur.</div>')


# --------------------------------------------------------------------------- Ereignisse
def _alerts(root: str, acct: dict | None, tl) -> None:
    events: list[tuple[pd.Timestamp, str, str]] = []
    if D.portfolio(root).get("halted"):
        ui.html_panel("Kill-Switch aktiv (C3)", "keine Käufe", ui.empty(
            "Das Konto liegt mehr als den eingestellten Prozentsatz unter seinem Höchststand. Verkaufsregeln laufen "
            "weiter, Käufe sind gesperrt. Freigeben auf dem Server: `canslim resume`."))
    for day in D.journal(root)[-15:]:
        for e in day.get("events", []):
            if e.get("type") in ("no_data",):
                continue
            msg = _event_text(e)
            events.append((pd.Timestamp(day["date"]), e.get("type"), msg))
    kind = "backtest" if D.is_demo() else "screen"
    tl = D.market(root, kind)
    if tl is not None:
        for e in tl.events:
            msg = {"distribution_day": f"{e.get('index')} {ui.pct(e.get('pct'), 2)} bei höherem Volumen",
                   "follow_through_day": f"{e.get('index')} Tag {e.get('rally_day')} · {ui.pct(e.get('pct'), 2)}",
                   "market_in_correction": f"{e.get('count')} Distribution Days im Fenster"}.get(e["type"], "")
            events.append((pd.Timestamp(e["date"]), e["type"], msg))
    if D.is_demo() and acct:
        for r in A.round_trips_from_backtest(D.latest_backtest(root)["trades"]).itertuples():
            events.append((r.entry_date, "buy_filled", f"{r.symbol} Einstieg {ui.num(r.entry_price)}"))
            if pd.notna(r.exit_date):
                events.append((r.exit_date, "sell", f"{r.symbol} {A.exit_label(r.reason_out)} · {ui.pct(r.return_pct)}"))
    lr = D.latest_run(root)
    if lr:
        d, df, _ = lr
        ab = int(df["tier"].isin(["A", "B"]).sum()) if len(df) else 0
        bc = int(df["buy_candidate"].sum()) if len(df) and "buy_candidate" in df else 0
        events.append((d, "screen", f"{bc} Kaufkandidaten · {ab} Watchlist · {len(df)} geprüft"))
    if not events:
        ui.html_panel("Ereignisse & Alarme", "letzte 10 Handelstage", ui.empty("Noch keine Ereignisse."))
        return
    last = max(e[0] for e in events)
    cut = last - pd.offsets.BDay(10)
    rows = sorted([e for e in events if e[0] >= cut], key=lambda e: e[0], reverse=True)[:12]
    items = "".join(
        f'<li style="display:grid;grid-template-columns:56px 96px minmax(0,1fr);gap:10px;padding:8px 12px;'
        f'border-bottom:1px solid #151C25;align-items:baseline"><span class="mut">{ui.date_de(d)}</span>'
        f'<span class="{EVENT_LABELS.get(t, (t, "mut"))[1]}" style="font-weight:600">{ui.esc(EVENT_LABELS.get(t, (t.upper(), ""))[0])}</span>'
        f'<span style="color:#C9D1DB;white-space:normal">{ui.esc(m)}</span></li>' for d, t, m in rows)
    ui.html_panel("Ereignisse & Alarme", "letzte 10 Handelstage",
                  f'<ul style="list-style:none;margin:0;padding:0;font-family:var(--mono);font-size:12px">{items}</ul>')


def _event_text(e: dict) -> str:
    s = e.get("symbol", "")
    t = e.get("type")
    if t == "buy_order":
        zone = f" · Kaufzone T+{e['days_since_breakout']}" if e.get("days_since_breakout") else ""
        return f"{s} {e.get('qty')} Stk · Limit {ui.num(e.get('limit'))} · {e.get('reason', '')}{zone}"
    if t == "market_volume_fallback":
        return e.get("note", "")
    if t == "sell":
        return f"{s} {A.exit_label(e.get('reason'))} · Schluss {ui.num(e.get('close'))}"
    if t == "stop_set":
        return f"{s} Stop {ui.num(e.get('stop'))}" + (f" (vorher {ui.num(e.get('previous'))})" if e.get("previous") else "")
    if t in ("buy_filled", "add_filled"):
        return f"{s} {e.get('qty')} Stk @ {ui.num(e.get('price'))}"
    if t == "warning":
        return f"{s} {e.get('signal')}"
    if t == "trim":
        return f"{s} {e.get('qty')} Stk · {ui.pct(e.get('weight_pct'), 1, False)} -> {e.get('target_pct')} % (B2)"
    if t == "kill_switch":
        return f"Konto {ui.usd(e.get('equity'))} · Höchststand {ui.usd(e.get('peak'))} · `canslim resume` zum Freigeben"
    if t == "cash_quota_open":
        return f"Cash {ui.pct(e.get('cash_pct'), 1, False)} – Rest mit Breakeven-Schutz (D2)"
    if t == "order_error":
        return f"{s} {e.get('error', '')}"
    if t.startswith("skipped"):
        return f"{s} {e.get('group') or ''}".strip()
    return s


# --------------------------------------------------------------------------- Positionen
def _positions(acct: dict | None, P: dict) -> None:
    if not acct:
        ui.html_panel("Offene Positionen", "", ui.empty("Alpaca nicht verbunden."))
        return
    pos = acct["positions"]
    n_max = A.max_positions(acct["equity"], P)
    if not pos:
        ui.html_panel("Offene Positionen", f"0 von max. {n_max}", ui.empty("Keine offenen Positionen."))
        return
    rows = []
    today = pd.Timestamp.today().normalize()
    for p in sorted(pos, key=lambda x: -x["qty"] * x["price"]):
        g = (p["price"] / p["avg"] - 1) * 100
        mx = (p["max_close"] / p["avg"] - 1) * 100 if p.get("max_close") else np.nan
        stop = p.get("stop")
        dist = (stop / p["price"] - 1) * 100 if stop else np.nan
        risk = max(0.0, (p["price"] - stop) * p["qty"]) if stop else np.nan
        days = int(np.busday_count(p["entry_date"].date(), today.date())) if p.get("entry_date") is not None else None
        hold = p.get("hold_until")
        ew, ewc = (f"bis {ui.date_de(hold)}", "blu") if hold is not None and pd.notna(hold) and hold > today else ("—", "mut")
        if stop and stop >= p["avg"] * 0.999:
            sig, sc = "Breakeven-Stop aktiv", "blu"
        elif ewc == "blu":
            sig, sc = "Halten (8W-Regel)", "blu"
        elif not stop:
            sig, sc = "kein Stop!", "dn"
        else:
            sig, sc = "—", "mut"
        rows.append([ui.sym_link(p["symbol"]), (ui.esc(ui.date_de(p.get("entry_date")) if p.get("entry_date") is not None else "—"), "mut"),
                     ui.num(p["avg"]), ui.num(p["price"]), (ui.pct(g), ui.cls(g)),
                     (ui.usd((p["price"] - p["avg"]) * p["qty"], sign=True), ui.cls(g)), (ui.pct(mx), "mut"),
                     ui.num(stop) if stop else "—", ui.pct(dist), (ui.usd(risk), "mut"), str(days) if days is not None else "—",
                     (ew, ewc), f"{p.get('adds', 0) + 1}/3",
                     ui.pct(p["qty"] * p["price"] / acct["equity"] * 100, 1, False), (ui.esc(sig), f"{sc} l")])
    ui.html_panel("Offene Positionen", f"{len(pos)} von max. {n_max} · Stops als GTC-Order bei Alpaca",
                  ui.table(["SYMBOL", "EINSTIEG", "Ø KOSTEN", "KURS", "G/V %", "G/V $", "MAX %", "STOP", "ABST. STOP",
                            "RISIKO $", "TAGE", "8W-REGEL", "TRANCHEN", "GEWICHT", "SIGNAL"], rows, left={14}))


# --------------------------------------------------------------------------- Watchlist, Exposure
def _watchlist(root: str) -> None:
    lr = D.latest_run(root)
    if not lr or lr[1].empty:
        ui.html_panel("Watchlist – nahe am Pivot", "Tier A/B · Near Pivot / Building",
                      ui.empty("Noch kein Screening-Lauf (canslim screen)."))
        return
    _, df, _ = lr
    w = df[df["tier"].isin(["A", "B"]) & df["timing"].isin(["near_pivot", "building"])]
    if w.empty:
        ui.html_panel("Watchlist – nahe am Pivot", "Tier A/B · Near Pivot / Building",
                      ui.empty("Keine Aktie in Tier A/B nahe am Pivot."))
        return
    chase = D.params().get("canslim_params", {}).get("entry", {}).get("max_chase_above_pivot_pct", 5)
    rows = []
    for r in w.itertuples():
        b = D.bars(root, r.symbol)
        price = float(b["close"].iloc[-1]) if b is not None and len(b) else r.close
        vol = A._volume_pct(b).iloc[-1] if b is not None and len(b) > 50 else r.vol_pct_vs_avg
        d = (price / r.pivot - 1) * 100 if r.pivot else np.nan
        tm, tc = A.zone_label(r) or (("NEAR PIVOT", "up") if r.timing == "near_pivot" else ("BUILDING", "amb"))
        eps = (r.fund_metrics or {}).get("eps_q_growth_last") if isinstance(r.fund_metrics, dict) else None
        rows.append([ui.sym_link(r.symbol), r.tier, (tm, tc), ui.num(price), ui.num(r.pivot), (ui.pct(d), "up" if d >= 0 else "amb"),
                     (ui.num(r.pivot * (1 + chase / 100)), "mut"), (ui.pct(vol, 0), "up" if pd.notna(vol) and vol >= 40 else "mut"),
                     ui.num(r.rs_rating, 0), (ui.pct(eps, 0), ui.cls(eps)), (ui.esc(A.base_label(r.base_type) or "—"), "mut"),
                     ui.num(r.base_weeks, 0), ui.pct(r.base_depth_pct, 0, False)])
    ui.html_panel("Watchlist – nahe am Pivot", "Tier A/B · Near Pivot / Building",
                  ui.table(["SYMBOL", "TIER", "TIMING", "KURS", "PIVOT", "ABST.", "KAUFZONE BIS", "VOL HEUTE", "RS", "EPS Q",
                            "BASE", "WO.", "TIEFE"], rows))


def _exposure(root: str, acct: dict | None) -> None:
    if not acct:
        ui.html_panel("Exposure nach Sektor", "% Equity", ui.empty("Alpaca nicht verbunden."))
        return
    eq = acct["equity"] or np.nan
    weights = [(p["symbol"], p["qty"] * p["price"] / eq * 100) for p in acct["positions"]]
    biggest = max(weights, key=lambda x: x[1]) if weights else None
    lr = D.latest_run(root)
    groups = A.symbol_groups(lr[1] if lr else None, D.load_sic_safe(root))
    expo = A.exposure_by_group(acct["positions"], acct["equity"], groups)
    if not acct["positions"]:
        body = ui.empty("Keine offenen Positionen.")
    elif not groups:
        body = ui.empty("Gruppenzuordnung fehlt: data/sic.json entsteht beim nächsten `canslim screen`.")
    else:
        mx = max(w for _, w, _ in expo) or 1
        body = ui.bar_rows([(name, w / mx, "#5DB4FF", ui.pct(w, 1, False), "", "") for name, w, _ in expo], three=True)
    same = max(expo, key=lambda x: x[2]) if expo else None
    rows = [("Cash", ui.pct(acct["cash"] / eq * 100, 1, False), ""),
            ("Größte Einzelposition", f"{biggest[0]} {ui.pct(biggest[1], 1, False)}" if biggest else "—", "")]
    if same and same[2] >= 2 and same[0] != "ohne Gruppe":
        rows.append(("Positionen in derselben Gruppe", f"{same[2]} ({same[0]})", "amb"))
    ui.html_panel("Exposure nach Sektor", "% Equity", body + ui.kv(rows))


def _footer(root: str) -> None:
    parts = []
    files = D.run_files(root)
    if files:
        d, p = files[-1]
        df, _ = D.load_run(str(p))
        ts = pd.Timestamp(Path(p).stat().st_mtime, unit="s", tz="UTC").tz_convert("America/New_York")
        parts.append(f"Letzter Screen: {ui.date_de(d)} · Datei {ts:%d.%m. %H:%M} ET · {len(df)} Aktien im Ergebnis")
    j = D.journal(root)
    if j:
        parts.append(f"Täglicher Check: zuletzt {ui.date_de(pd.Timestamp(j[-1]['date']))}")
    cost, n = A.llm_cost_month(D.llm_usage_safe(root), pd.Timestamp.now(tz="America/New_York"))
    parts.append(f"Claude-API Monat: {ui.usd(cost, 2)} · {n} Anfragen" if n else "Claude-API: in diesem Monat nicht genutzt")
    if D.is_demo():
        parts.append("Alle Werte: DEMO-DATEN")
    ui.footer(parts)

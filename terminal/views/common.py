"""Gemeinsame Bausteine der Ansichten: Kopfzeilen-Infos, Marktleiste, Marktzustand heute."""

from __future__ import annotations

import pandas as pd

from terminal import data as D
from terminal import ui

MODE_TEXT = {"demo": "MODUS DEMO", "signals_only": "MODUS SIGNALE", "paper": "MODUS PAPER", "live": "MODUS LIVE"}


def header_pills() -> list[tuple[str, str]]:
    root = D.root()
    pills = []
    if D.is_demo():
        pills.append(("DEMO-DATEN", "demo"))
    mode = D.trading_mode()
    pills.append((MODE_TEXT.get(mode, f"MODUS {mode.upper()}"), "bad" if mode == "live" else ""))
    stand = data_date(root)
    pills.append((f"STAND {ui.date_de(stand, year=True)}" if stand is not None else "KEINE KURSDATEN", ""))
    nxt = D.next_run("canslim-screen")
    if nxt:
        days = ["MO", "DI", "MI", "DO", "FR", "SA", "SO"]
        pills.append((f"NÄCHSTER SCREEN {days[nxt.weekday()]} {nxt:%H:%M} ET", ""))
    return pills


def data_date(root: str) -> pd.Timestamp | None:
    idx = D.index_bars(root)
    if idx:
        return max(b.index[-1] for b in idx.values())
    lr = D.latest_run(root)
    return lr[0] if lr else None


def market_today(root: str, kind: str = "screen"):
    """(Timeline, Zustand heute, Zusammenfassung) oder (None, None, {})."""
    tl = D.market(root, kind)
    if tl is None or tl.states.empty:
        return None, None, {}
    return tl, tl.states.iloc[-1], tl.summary()


def tape_items(root: str, invested: str | None = None) -> list[tuple[str, str, str, str]]:
    items = []
    for sym, b in D.index_bars(root).items():
        if len(b) >= 2:
            chg = (b["close"].iloc[-1] / b["close"].iloc[-2] - 1) * 100
            items.append((sym, ui.num(b["close"].iloc[-1]), ui.pct(chg, 2), ui.cls(chg)))
    tl, state, summary = market_today(root)
    if summary:
        dd = summary.get("distribution_days", {})
        mx = max(dd.values()) if dd else 0
        items.append(("DIST. DAYS 25T", " · ".join(f"{k} {v}" for k, v in dd.items()), f"max {mx}/5",
                      "dn" if mx >= 5 else "amb" if mx >= 4 else "mut"))
        ftd = [e for e in tl.events if e.get("type") == "follow_through_day"]
        if ftd:
            d = pd.Timestamp(ftd[-1]["date"])
            n = int((tl.states.index > d).sum())
            items.append(("SEIT FTD", f"{n} Tage", ui.date_de(d), "mut"))
        else:
            items.append(("SEIT FTD", "kein FTD", "im Datenzeitraum", "mut"))
    if invested:
        items.append(("INVESTIERT", invested, "", "mut"))
    return items


def page_top(active: str, invested: str | None = None) -> tuple:
    """Kopfzeile + Marktleiste; gibt (Timeline, Zustand, Zusammenfassung) zurück."""
    root = D.root()
    ui.header(active, header_pills())
    tl, state, summary = market_today(root)
    ui.tape(state, tape_items(root, invested))
    return tl, state, summary


# --------------------------------------------------------------------------- Konto (Alpaca oder Demo-Backtest)
def account(root: str) -> dict | None:
    """Einheitliche Konto-Sicht: Equity-Kurve, Positionen (mit Stop), Cash. Quelle: Alpaca (nur lesend);
    im Demo-Modus der letzte Backtest. None = keine Quelle (Leerzustand „Alpaca nicht verbunden“)."""
    import numpy as np

    from terminal import analytics as A

    if D.is_demo():
        bt = D.latest_backtest(root)
        if not bt or bt["equity"].empty:
            return None
        eq = bt["equity"].astype(float)
        positions = []
        for r in A.round_trips_from_backtest(bt["trades"]).itertuples():
            if pd.notna(r.exit_date):
                continue
            b = D.bars(root, r.symbol, "backtest")
            if b is None or b.empty:
                continue
            since = b.loc[r.entry_date:]
            price = float(b["close"].iloc[-1])
            max_close = float(since["close"].max()) if len(since) else price
            stop = r.entry_price if max_close >= r.entry_price * 1.15 else r.entry_price * 0.92
            positions.append({"symbol": r.symbol, "qty": float(r.shares), "avg": float(r.entry_price), "price": price,
                              "entry_date": r.entry_date, "stop": stop, "max_close": max_close, "adds": 0,
                              "hold_until": A.eight_week_hold_until(b, r.entry_date, r.entry_price)})
        invested = sum(p["qty"] * p["price"] for p in positions)
        return {"source": "Backtest (Demo)", "equity_series": eq, "equity": float(eq.iloc[-1]),
                "last_equity": float(eq.iloc[-2]) if len(eq) > 1 else float(eq.iloc[-1]),
                "cash": float(eq.iloc[-1]) - invested, "positions": positions, "trade_source": "backtest"}
    snap = D.alpaca_snapshot()
    if not snap:
        return None
    acct = snap["account"]
    pf = D.portfolio(root).get("positions", {})
    stops = D.open_stops(snap.get("open_orders"))
    positions = []
    for p in snap.get("positions") or []:
        sym = p["symbol"]
        st_ = pf.get(sym, {})
        entry = pd.Timestamp(st_["entry_date"]) if st_.get("entry_date") else None
        hold = pd.Timestamp(st_["eight_week_hold_until"]) if st_.get("eight_week_hold_until") else None
        positions.append({"symbol": sym, "qty": float(p["qty"]), "avg": float(p["avg_entry_price"]),
                          "price": float(p.get("current_price") or np.nan), "entry_date": entry,
                          "stop": stops.get(sym, st_.get("stop")), "max_close": st_.get("max_close"),
                          "adds": int(st_.get("adds", 0)), "hold_until": hold})
    eq = D.history_series(snap.get("history"))
    return {"source": "Paper-Konto" if snap["paper"] else "Live-Konto", "equity_series": eq,
            "equity": float(acct["equity"]), "last_equity": float(acct.get("last_equity") or acct["equity"]),
            "cash": float(acct["cash"]), "positions": positions, "trade_source": "paper" if snap["paper"] else "live"}

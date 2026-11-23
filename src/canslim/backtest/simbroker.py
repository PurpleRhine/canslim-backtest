"""Simulierter Broker für den Backtest – verhält sich wie Alpaca mit Orders nach Börsenschluss:

    * Market-Verkauf (DAY): zur nächsten Eröffnung, minus Slippage.
    * Limit-Kauf (DAY): Eröffnung <= Limit -> zur Eröffnung (+ Slippage, höchstens Limit); sonst Tief <= Limit
      -> zum Limit; sonst verfällt die Order am Abend.
    * Stop (GTC): Tief <= Stop -> zu min(Eröffnung, Stop) minus Slippage (Gap unter den Stop = schlechterer Kurs).
      Grund LOSS-BEAR_stop, wenn der Stop vom Bärenmarkt-Stop stammt (label_stop, C6).
    * Verkaufsorders und Stop zusammen nie mehr Stücke als die Position (wie Alpaca: Stücke werden reserviert).
    * Kein Kredit: ein Kauf wird auf das vorhandene Cash gekürzt.
So läuft im Backtest exakt dieselbe Positionsverwaltung (trading.manager.manage_day) wie live.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


class SimBroker:
    def __init__(self, cash: float, slippage_bps: float = 10.0):
        self._cash = float(cash)
        self.slip = slippage_bps / 10_000
        self.held: dict[str, dict] = {}           # Symbol -> {qty, avg_entry_price}
        self.last: dict[str, float] = {}          # letzter Schlusskurs (Bewertung)
        self.buys: list[dict] = []                # offene DAY-Kauforders
        self.sells: dict[str, dict] = {}          # Symbol -> {qty|None, reason} offene Market-Verkäufe
        self.stops: dict[str, dict] = {}          # Symbol -> {qty, price} GTC-Stops
        self.trades: list[dict] = []              # abgeschlossene (Teil-)Trades
        self._open: dict[str, dict] = {}          # Symbol -> {entry_date, first_fill, reason_in}

    # ------------------------------------------------------------------ Broker-Schnittstelle
    def equity(self) -> float:
        return self._cash + sum(h["qty"] * self.last.get(s, h["avg_entry_price"]) for s, h in self.held.items())

    def cash(self) -> float:
        return self._cash

    def positions(self) -> dict[str, dict]:
        return {s: {"qty": h["qty"], "avg_entry_price": h["avg_entry_price"], "unrealized_plpc": 0.0}
                for s, h in self.held.items()}

    def buy(self, symbol, qty, reason, limit_price=None):
        self.buys.append({"symbol": symbol, "qty": int(qty), "reason": reason, "limit": limit_price})
        return "sim"

    def sell(self, symbol, qty, reason):
        self.cancel_orders(symbol)
        self.sells[symbol] = {"qty": None if qty is None else int(qty), "reason": reason}
        return "sim"

    def set_stop(self, symbol, qty, stop_price, cancel_existing=True):
        if cancel_existing:
            self.cancel_orders(symbol)
        free = self.held.get(symbol, {}).get("qty", 0) - (self.sells.get(symbol, {}).get("qty") or 0)
        self.stops[symbol] = {"qty": min(int(qty), int(free)), "price": float(stop_price)}
        return "sim"

    def label_stop(self, symbol, reason):
        """Grund für den Ausstieg über den aktuellen Stop (C6 Bärenmarkt-Stop); gilt bis zum nächsten set_stop."""
        if symbol in self.stops:
            self.stops[symbol]["reason"] = reason

    def cancel_orders(self, symbol):
        self.sells.pop(symbol, None)
        self.stops.pop(symbol, None)

    # ------------------------------------------------------------------ Simulation
    def mark(self, closes: dict[str, float]) -> None:
        self.last.update({s: c for s, c in closes.items() if s in self.held and pd.notna(c)})

    def open_day(self, d: pd.Timestamp, bar) -> None:
        """Führt die Orders vom Vorabend am Tag d aus. bar(symbol) -> Zeile mit open/high/low/close oder None."""
        for sym, o in list(self.sells.items()):                       # 1. Market-Verkäufe zur Eröffnung
            b = bar(sym)
            if b is None or sym not in self.held:
                continue
            qty = self.held[sym]["qty"] if o["qty"] is None else min(o["qty"], self.held[sym]["qty"])
            self._fill_sell(sym, d, qty, float(b["open"]) * (1 - self.slip), o["reason"])
            del self.sells[sym]
        self.sells.clear()                                            # DAY-Orders ohne Kurs verfallen
        for o in self.buys:                                           # 2. Limit-Käufe
            b = bar(o["symbol"])
            if b is None:
                continue
            op, lo, lim = float(b["open"]), float(b["low"]), o["limit"]
            if lim is None or op <= lim:
                px = op * (1 + self.slip) if lim is None else min(op * (1 + self.slip), lim)
            elif lo <= lim:
                px = lim
            else:
                continue
            qty = min(o["qty"], math.floor(self._cash / px))
            if qty > 0:
                self._fill_buy(o["symbol"], d, qty, px, o["reason"])
        self.buys = []
        for sym, st in list(self.stops.items()):                      # 3. Stops im Tagesverlauf
            b = bar(sym)
            if b is None or sym not in self.held or float(b["low"]) > st["price"]:
                continue
            avg = self.held[sym]["avg_entry_price"]
            reason = st.get("reason") or ("LOSS-10_breakeven_stop" if st["price"] >= avg else "LOSS-01_stop_intraday")
            px = min(float(b["open"]), st["price"]) * (1 - self.slip)
            self._fill_sell(sym, d, min(st["qty"], self.held[sym]["qty"]), px, reason)
            if sym not in self.held:
                self.stops.pop(sym, None)

    def force_close(self, sym, d, px, reason) -> None:
        """Ganze Position ohne Order zum Kurs px schließen und offene Orders streichen (Delisting, C12b)."""
        if sym not in self.held:
            return
        self.cancel_orders(sym)
        self.buys = [o for o in self.buys if o["symbol"] != sym]
        self._fill_sell(sym, d, self.held[sym]["qty"], float(px), reason)

    def _fill_buy(self, sym, d, qty, px, reason) -> None:
        self._cash -= qty * px
        h = self.held.get(sym)
        if h:
            h["avg_entry_price"] = (h["avg_entry_price"] * h["qty"] + px * qty) / (h["qty"] + qty)
            h["qty"] += qty
        else:
            self.held[sym] = {"qty": qty, "avg_entry_price": px}
            self._open[sym] = {"symbol": sym, "entry_date": d, "first_fill": px, "reason_in": reason}
        self.last.setdefault(sym, px)

    def _fill_sell(self, sym, d, qty, px, reason) -> None:
        h = self.held[sym]
        qty = min(qty, h["qty"])
        if qty <= 0:
            return
        self._cash += qty * px
        self.trades.append({**self._open[sym], "exit_date": d, "avg_entry": h["avg_entry_price"], "exit_price": px,
                            "shares": qty, "reason_out": reason, "return_pct": (px / h["avg_entry_price"] - 1) * 100})
        h["qty"] -= qty
        if h["qty"] <= 0:
            del self.held[sym]
            self._open.pop(sym, None)
            self.last.pop(sym, None)
        elif sym in self.stops:                                       # Stop deckt nie mehr als die Position
            self.stops[sym]["qty"] = min(self.stops[sym]["qty"], h["qty"])

    def open_trades(self, d: pd.Timestamp) -> list[dict]:
        """Offene Positionen am Ende als Zeilen (nicht verkauft, zum letzten Kurs bewertet)."""
        out = []
        for sym, h in self.held.items():
            last = self.last.get(sym, np.nan)
            out.append({**self._open[sym], "exit_date": None, "avg_entry": h["avg_entry_price"], "exit_price": last,
                        "shares": h["qty"], "reason_out": "open", "return_pct": (last / h["avg_entry_price"] - 1) * 100})
        return out

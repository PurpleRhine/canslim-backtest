"""Broker-Schicht. Modus aus config: implementation.trading.mode = signals_only | paper | live.

- SignalsOnlyBroker: schreibt Signale nur in eine Datei (Standard, ungefährlich).
- AlpacaBroker:      echte Orders über alpaca-py (Paper oder Live, je nach ALPACA_PAPER).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from typing import Protocol

from canslim.config import data_dir

log = logging.getLogger(__name__)
DONE_STATUSES = {"canceled", "filled", "expired", "rejected", "replaced", "done_for_day"}


class Broker(Protocol):
    def equity(self) -> float: ...
    def cash(self) -> float: ...
    def positions(self) -> dict[str, dict]: ...
    def buy(self, symbol: str, qty: float, reason: str, limit_price: float | None = None) -> str: ...
    def sell(self, symbol: str, qty: float | None, reason: str) -> str: ...
    def set_stop(self, symbol: str, qty: float, stop_price: float, cancel_existing: bool = True) -> str: ...
    def cancel_orders(self, symbol: str) -> None: ...


class SignalsOnlyBroker:
    """Führt nichts aus und hält keine Positionen; jede Aktion landet in data/signals.jsonl."""

    def __init__(self, equity: float = 100_000.0):
        self._equity = equity
        self._log = data_dir() / "signals.jsonl"

    def _write(self, **kw) -> str:
        kw["ts"] = datetime.now().isoformat(timespec="seconds")
        with open(self._log, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw, default=str) + "\n")
        return "logged"

    def equity(self) -> float:
        return self._equity

    def cash(self) -> float:
        return self._equity

    def positions(self) -> dict[str, dict]:
        return {}

    def buy(self, symbol, qty, reason, limit_price=None):
        return self._write(action="BUY", symbol=symbol, qty=qty, reason=reason, limit=limit_price)

    def sell(self, symbol, qty, reason):
        return self._write(action="SELL", symbol=symbol, qty=qty, reason=reason)

    def set_stop(self, symbol, qty, stop_price, cancel_existing=True):
        return self._write(action="STOP", symbol=symbol, qty=qty, stop=stop_price)

    def cancel_orders(self, symbol):
        return None


class AlpacaBroker:
    """Erst im Paper-Konto ausprobieren! Lesezugriffe als Rohdaten: alpaca-py bricht sonst an
    unbekannten Enum-Werten ab (z. B. Börse TXSE)."""

    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        from alpaca.trading.client import TradingClient

        self.client = TradingClient(api_key, secret_key, paper=paper)
        self.raw = TradingClient(api_key, secret_key, paper=paper, raw_data=True)
        self.paper = paper

    def equity(self) -> float:
        return float(self.raw.get_account()["equity"])

    def cash(self) -> float:
        return float(self.raw.get_account()["cash"])

    def positions(self) -> dict[str, dict]:
        return {p["symbol"]: {"qty": float(p["qty"]), "avg_entry_price": float(p["avg_entry_price"]),
                              "unrealized_plpc": float(p["unrealized_plpc"])}
                for p in self.raw.get_all_positions()}

    def buy(self, symbol, qty, reason, limit_price=None):
        """DAY-Order, nach Börsenschluss eingestellt -> Ausführung zur nächsten Eröffnung.
        limit_price: Obergrenze (BUY-04: nicht mehr als 5 % über dem Pivot kaufen)."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        common = dict(symbol=symbol, qty=int(qty), side=OrderSide.BUY, time_in_force=TimeInForce.DAY)
        req = (LimitOrderRequest(limit_price=round(limit_price, 2), **common) if limit_price
               else MarketOrderRequest(**common))
        return str(self.raw.submit_order(req)["id"])

    def sell(self, symbol, qty, reason):
        """Market-Order (DAY), nach Börsenschluss eingestellt -> Ausführung zur nächsten Eröffnung.
        qty None = ganze Position; sonst Teilverkauf (B2 Trimmen)."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        self.cancel_orders(symbol)  # Stop-Order hält die Stücke sonst fest -> Verkauf würde abgelehnt
        if qty is None:
            return str(self.raw.close_position(symbol)["id"])
        o = self.raw.submit_order(MarketOrderRequest(symbol=symbol, qty=int(qty), side=OrderSide.SELL,
                                                     time_in_force=TimeInForce.DAY))
        return str(o["id"])

    def set_stop(self, symbol, qty, stop_price, cancel_existing=True):
        """GTC-Stop-Order (LOSS-01). cancel_existing: vorher offene Verkaufsorders des Symbols stornieren –
        nach einem Teilverkauf False, sonst würde die gerade eingestellte Verkaufsorder mit storniert.
        Alpaca reserviert die Stücke jeder offenen Verkaufsorder; Stop und Teilverkauf zusammen dürfen
        die Position nicht übersteigen."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import StopOrderRequest

        if cancel_existing:
            self.cancel_orders(symbol)
        o = self.raw.submit_order(StopOrderRequest(symbol=symbol, qty=int(qty), side=OrderSide.SELL,
                                                   time_in_force=TimeInForce.GTC, stop_price=round(stop_price, 2)))
        return str(o["id"])

    def cancel_orders(self, symbol, wait_s: float = 10.0):
        """Storniert offene Verkaufsorders des Symbols und wartet, bis Alpaca die Stornierung bestätigt:
        sie läuft asynchron (pending_cancel), und solange hält die alte Order die Stücke fest."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        ids = []
        for o in self.raw.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])):
            if o.get("side") == "sell":
                self.raw.cancel_order_by_id(o["id"])
                ids.append(o["id"])
        deadline = time.time() + wait_s
        while ids and time.time() < deadline:
            time.sleep(0.25)
            ids = [i for i in ids if self.raw.get_order_by_id(i).get("status") not in DONE_STATUSES]
        if ids:
            log.warning("%s: Stornierung von %d Order(s) noch nicht bestätigt", symbol, len(ids))

"""Broker-Schicht. Modus aus config: implementation.trading.mode = signals_only | paper | live.

- SignalsOnlyBroker: schreibt Signale nur in eine Datei (Standard, ungefährlich).
- AlpacaBroker:      echte Orders über alpaca-py (Paper oder Live, je nach ALPACA_PAPER).
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Protocol

from canslim.config import data_dir


class Broker(Protocol):
    def equity(self) -> float: ...
    def positions(self) -> dict[str, dict]: ...
    def buy(self, symbol: str, qty: float, reason: str) -> str: ...
    def sell(self, symbol: str, qty: float | None, reason: str) -> str: ...
    def set_stop(self, symbol: str, qty: float, stop_price: float) -> str: ...


class SignalsOnlyBroker:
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

    def positions(self) -> dict[str, dict]:
        return {}

    def buy(self, symbol, qty, reason):
        return self._write(action="BUY", symbol=symbol, qty=qty, reason=reason)

    def sell(self, symbol, qty, reason):
        return self._write(action="SELL", symbol=symbol, qty=qty, reason=reason)

    def set_stop(self, symbol, qty, stop_price):
        return self._write(action="STOP", symbol=symbol, qty=qty, stop=stop_price)


class AlpacaBroker:
    """Ungetestet bis Keys gesetzt sind. Erst im Paper-Konto ausprobieren!"""

    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        from alpaca.trading.client import TradingClient

        self.client = TradingClient(api_key, secret_key, paper=paper)
        self.paper = paper

    def equity(self) -> float:
        return float(self.client.get_account().equity)

    def positions(self) -> dict[str, dict]:
        return {p.symbol: {"qty": float(p.qty), "avg_entry_price": float(p.avg_entry_price),
                           "unrealized_plpc": float(p.unrealized_plpc)} for p in self.client.get_all_positions()}

    def buy(self, symbol, qty, reason):
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        o = self.client.submit_order(MarketOrderRequest(symbol=symbol, qty=int(qty), side=OrderSide.BUY,
                                                        time_in_force=TimeInForce.DAY, client_order_id=None))
        return str(o.id)

    def sell(self, symbol, qty, reason):
        if qty is None:
            return str(self.client.close_position(symbol).id)
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        o = self.client.submit_order(MarketOrderRequest(symbol=symbol, qty=int(qty), side=OrderSide.SELL,
                                                        time_in_force=TimeInForce.DAY))
        return str(o.id)

    def set_stop(self, symbol, qty, stop_price):
        """GTC-Stop-Order (LOSS-01). Vorhandene Stops für das Symbol werden vorher storniert."""
        from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
        from alpaca.trading.requests import GetOrdersRequest, StopOrderRequest

        for o in self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])):
            if o.side == OrderSide.SELL and o.stop_price is not None:
                self.client.cancel_order_by_id(o.id)
        o = self.client.submit_order(StopOrderRequest(symbol=symbol, qty=int(qty), side=OrderSide.SELL,
                                                      time_in_force=TimeInForce.GTC, stop_price=round(stop_price, 2)))
        return str(o.id)

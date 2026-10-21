"""Alpaca nur lesend (SPEC §1.3).

Ausschließlich diese fünf Abfragen: get_account, get_all_positions, get_orders, get_portfolio_history,
get_activities. Keine Order-Funktionen, kein Import der Handelsmodule des Kerns. Alle Antworten als Rohdaten
(dicts/lists): alpaca-py bricht sonst an unbekannten Enum-Werten ab (z. B. Börse TXSE).
Fehlen die Keys oder ist Alpaca nicht erreichbar, liefert connect() None und das Terminal zeigt
„Alpaca nicht verbunden“.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env() -> dict[str, str | None]:
    try:
        from dotenv import dotenv_values
        values = dotenv_values(PROJECT_ROOT / ".env")
    except ImportError:
        values = {}
    get = lambda k: os.environ.get(k) or values.get(k) or None  # noqa: E731
    return {"key": get("ALPACA_API_KEY"), "secret": get("ALPACA_SECRET_KEY"),
            "paper": (get("ALPACA_PAPER") or "true").lower() != "false"}


class ReadOnlyAlpaca:
    """Dünner Lese-Wrapper um den Alpaca-TradingClient (raw_data=True)."""

    def __init__(self, client, paper: bool):
        self._client = client
        self.paper = paper

    def get_account(self) -> dict:
        return self._client.get_account()

    def get_all_positions(self) -> list[dict]:
        return self._client.get_all_positions()

    def get_orders(self, status: str = "open", limit: int = 200) -> list[dict]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        st = {"open": QueryOrderStatus.OPEN, "closed": QueryOrderStatus.CLOSED, "all": QueryOrderStatus.ALL}[status]
        return self._client.get_orders(GetOrdersRequest(status=st, limit=limit))

    def get_portfolio_history(self, period: str = "1A", timeframe: str = "1D") -> dict:
        from alpaca.trading.requests import GetPortfolioHistoryRequest

        return self._client.get_portfolio_history(GetPortfolioHistoryRequest(period=period, timeframe=timeframe))

    def get_activities(self, activity_type: str = "FILL", page_size: int = 100, max_pages: int = 20) -> list[dict]:
        """Konto-Aktivitäten (Fills). alpaca-py hat dafür keine Methode -> reiner GET auf die REST-API."""
        out: list[dict] = []
        params: dict = {"page_size": page_size, "direction": "desc"}
        for _ in range(max_pages):
            page = self._client.get(f"/account/activities/{activity_type}", params)
            if not page:
                break
            out.extend(page)
            if len(page) < page_size:
                break
            params["page_token"] = page[-1]["id"]
        return out


def connect() -> ReadOnlyAlpaca | None:
    if os.environ.get("TERMINAL_OFFLINE") == "1":      # Tests/Offline-Betrieb: Alpaca bewusst nicht ansprechen
        return None
    env = _env()
    if not env["key"] or not env["secret"]:
        return None
    try:
        from alpaca.trading.client import TradingClient

        client = TradingClient(env["key"], env["secret"], paper=env["paper"], raw_data=True)
        return ReadOnlyAlpaca(client, env["paper"])
    except Exception as e:  # noqa: BLE001 – Terminal darf an Alpaca nicht scheitern
        log.warning("Alpaca nicht verbunden: %s", e)
        return None

"""Nur-Lese-Garantie des Terminals (docs/terminal/SPEC.md §1)."""

import ast
import re
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1] / "terminal"
CACHE_FILE = "cache.py"          # einziger Ort mit Schreibzugriff (data/terminal_cache/)

FORBIDDEN = ["submit_order", "close_position", "cancel_order", "replace_order", "MarketOrderRequest",
             "StopOrderRequest", "LimitOrderRequest", "canslim.trading.broker", "save_bars", "save_run"]

# SPEC §1.4 plus die dort dokumentierten Ausnahmen: modul -> erlaubte Namen (None = ganzes Modul)
ALLOWED_CANSLIM = {
    "canslim.config": {"P", "load_params", "data_dir"},
    "canslim.data": {"store"},
    "canslim.data.store": None,
    "canslim.screen.technicals": None,
    "canslim.market.direction": {"compute_market_timeline"},
    "canslim.data.edgar": {"facts_to_frame", "quarterly_series", "annual_series"},
    "canslim.screen.fundamentals": {"yoy_growth"},
    "canslim.data.prices": {"SyntheticPriceProvider"},       # nur Demo-Modus, vorübergehend
}
STORE_ALLOWED = re.compile(r"^(load_\w+|latest_run|runs_dir)$")
BROKER_METHODS = {"get_account", "get_all_positions", "get_orders", "get_portfolio_history", "get_activities"}
CLIENT_CALLS = {"get_account", "get_all_positions", "get_orders", "get_portfolio_history", "get"}


def _py_files():
    files = sorted(TERMINAL.rglob("*.py"))
    assert files, "terminal/ enthält keine Python-Dateien"
    return files


def test_no_forbidden_strings():
    for f in _py_files():
        text = f.read_text(encoding="utf-8")
        for word in FORBIDDEN:
            assert word not in text, f"{f.name}: verbotene Zeichenkette {word!r}"
        if f.name != CACHE_FILE:
            assert ".to_parquet(" not in text, f"{f.name}: .to_parquet( nur in {CACHE_FILE}"
            assert not re.search(r"open\([^)]*['\"][wax]\+?b?['\"]", text), f"{f.name}: Schreib-open() außerhalb Cache"
            assert ".write_text(" not in text and ".write_bytes(" not in text, f"{f.name}: Schreibzugriff"


def test_cache_writes_only_into_terminal_cache():
    text = (TERMINAL / CACHE_FILE).read_text(encoding="utf-8")
    assert '"terminal_cache"' in text and "_safe(" in text


def test_canslim_imports_are_on_the_allowlist():
    for f in _py_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert not a.name.startswith("canslim") or ALLOWED_CANSLIM.get(a.name, 0) is None, \
                        f"{f.name}: import {a.name}"
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("canslim"):
                assert node.module in ALLOWED_CANSLIM, f"{f.name}: from {node.module} import …"
                allowed = ALLOWED_CANSLIM[node.module]
                for a in node.names:
                    assert allowed is None or a.name in allowed, f"{f.name}: from {node.module} import {a.name}"
                if node.module == "canslim.data.prices":
                    assert f.name == "data.py", "SyntheticPriceProvider nur in data.py (Demo-Modus)"


def test_store_is_only_used_for_reading():
    for f in _py_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "store":
                assert STORE_ALLOWED.match(node.attr), f"{f.name}: store.{node.attr}"


def test_readonly_broker_exposes_and_calls_only_reads():
    tree = ast.parse((TERMINAL / "readonly_broker.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ReadOnlyAlpaca")
    public = {n.name for n in cls.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
    assert public == BROKER_METHODS
    for node in ast.walk(cls):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "_client"):
            assert node.func.attr in CLIENT_CALLS, f"Alpaca-Aufruf {node.func.attr}"
    get_calls = [n for n in ast.walk(cls) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "get"]
    for c in get_calls:   # der generische REST-Aufruf nur für Activities
        assert isinstance(c.args[0], ast.JoinedStr) and "/account/activities/" in ast.unparse(c.args[0])


def test_no_canslim_trading_and_no_claude_imports():
    for f in _py_files():
        text = f.read_text(encoding="utf-8")
        assert "canslim.trading" not in text, f"{f.name}: canslim.trading"
        assert "import anthropic" not in text and "claude_review" not in text, f"{f.name}: Claude-API"

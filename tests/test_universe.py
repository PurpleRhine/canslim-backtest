import numpy as np
import pandas as pd

from canslim.screen.technicals import add_indicators
from canslim.screen.universe import universe_filter


def _ind(price: float) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=260)
    c = np.full(len(idx), price)
    return add_indicators(pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=idx))


def test_nyse_min_price_20_nasdaq_15():
    ind = _ind(17.0)
    assert universe_filter(ind, "NASDAQ")["pass"]
    assert not universe_filter(ind, "NYSE")["pass"]
    assert universe_filter(ind)["pass"]          # Börse unbekannt -> Nasdaq-Regel


def test_fund_names_are_excluded_but_companies_kept():
    from canslim.data.prices import looks_like_fund

    for name in ["SPDR S&P 500 ETF Trust", "ProShares UltraPro QQQ", "Direxion Daily Semiconductor Bull 3X Shares",
                 "iShares Russell 2000 ETF", "iPath Series B S&P 500 VIX Short-Term Futures ETN",
                 "Adams Diversified Equity Fund"]:
        assert looks_like_fund(name), name
    for name in ["NVIDIA Corporation", "Ultra Clean Holdings, Inc.", "Northern Trust Corporation",
                 "Invesco Ltd.", "Arista Networks, Inc.", "Realty Income Corporation"]:
        assert not looks_like_fund(name), name


def test_filter_assets_skips_unknown_exchanges_and_funds():
    from canslim.data.prices import filter_assets

    assets = [
        {"symbol": "NVDA", "exchange": "NASDAQ", "tradable": True, "name": "NVIDIA Corporation"},
        {"symbol": "IBM", "exchange": "NYSE", "tradable": True, "name": "IBM"},
        {"symbol": "TXCO", "exchange": "TXSE", "tradable": True, "name": "Texas Co"},
        {"symbol": "SPY", "exchange": "ARCA", "tradable": True, "name": "SPDR S&P 500 ETF Trust"},
        {"symbol": "TQQQ", "exchange": "NASDAQ", "tradable": True, "name": "ProShares UltraPro QQQ"},
        {"symbol": "BRK.B", "exchange": "NYSE", "tradable": True, "name": "Berkshire Hathaway"},
        {"symbol": "OLD", "exchange": "NYSE", "tradable": False, "name": "Old Corp"},
    ]
    assert filter_assets(assets) == {"NVDA": "NASDAQ", "IBM": "NYSE"}

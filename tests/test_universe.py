import numpy as np
import pandas as pd

from canslim.screen.technicals import add_indicators
from canslim.screen.universe import universe_filter


def _ind(price: float) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=260)
    c = np.full(len(idx), price)
    return add_indicators(pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=idx))


def test_min_price_15_for_all_exchanges():
    for exchange in ("NASDAQ", "NYSE", None):
        assert universe_filter(_ind(17.0), exchange)["pass"]
        assert not universe_filter(_ind(14.0), exchange)["pass"]


def test_price_filter_uses_traded_not_split_adjusted_price():
    # Split-bereinigt $1.50, damals tatsächlich $30 (z. B. vor einem 20:1-Split) -> im Universum
    idx = pd.bdate_range("2016-01-01", periods=260)
    adj = np.full(len(idx), 1.5)
    df = pd.DataFrame({"open": adj, "high": adj, "low": adj, "close": adj, "volume": 20e6,
                       "close_raw": 30.0, "volume_raw": 1e6}, index=idx)
    ind = add_indicators(df)
    assert universe_filter(ind)["pass"]
    assert not universe_filter(add_indicators(df.drop(columns=["close_raw", "volume_raw"])))["pass"]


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


def test_bar_request_includes_the_screen_day():
    from datetime import date, datetime

    from canslim.data.prices import _bars_end

    # Screen am 20.10. um 17:30 New York (21:30 UTC): der Tagesbalken vom 20.10. muss dabei sein
    end = _bars_end(date(2026, 10, 20), now=datetime(2026, 10, 20, 21, 30))
    assert end > datetime(2026, 10, 20, 20, 0)          # nach US-Börsenschluss (20:00 UTC)
    # Abfrage für einen vergangenen Tag: bis Mitternacht danach
    assert _bars_end(date(2026, 10, 1), now=datetime(2026, 10, 20, 21, 30)) == datetime(2026, 10, 2)


def test_bars_from_raw_alpaca_response():
    from canslim.data.prices import bars_from_raw

    raw = {"NVDA": [{"t": "2026-10-19T04:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100, "n": 3, "vw": 1.2},
                    {"t": "2026-10-20T04:00:00Z", "o": 1.5, "h": 2.5, "l": 1, "c": 2, "v": 200, "n": 4, "vw": 1.8}],
           "EMPTY": []}
    out = bars_from_raw(raw)
    assert list(out) == ["NVDA"]
    df = out["NVDA"]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert list(df.index) == [pd.Timestamp("2026-10-19"), pd.Timestamp("2026-10-20")]
    assert df["close"].tolist() == [1.5, 2.0]


def test_market_today_uses_new_york_date():
    from datetime import date, datetime, timezone

    from canslim.config import market_today

    # 20:40 New York (Sommerzeit) = 00:40 UTC am Folgetag -> Handelstag ist noch der 20.10.
    assert market_today(datetime(2026, 10, 21, 0, 40, tzinfo=timezone.utc)) == date(2026, 10, 20)
    # Winterzeit: 20:40 New York = 01:40 UTC
    assert market_today(datetime(2026, 12, 3, 1, 40, tzinfo=timezone.utc)) == date(2026, 12, 2)

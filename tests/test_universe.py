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

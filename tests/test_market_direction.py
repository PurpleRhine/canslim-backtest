import numpy as np
import pandas as pd

from canslim.market.direction import MarketParams, MarketState, compute_market_timeline, daily_features


def _bars(closes, volumes):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = np.array(closes, dtype=float)
    return pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c,
                         "volume": np.array(volumes, dtype=float)}, index=idx)


def test_distribution_day_needs_decline_over_0_2pct_and_higher_volume():
    b = _bars([100, 99.9, 99.5, 99.0], [100, 200, 300, 250])
    f = daily_features(b, MarketParams())
    # -0.1 % -> kein DD; -0.4 % bei mehr Volumen -> DD; -0.5 % bei weniger Volumen -> kein DD
    assert list(f["distribution"]) == [False, False, True, False]


def test_five_distribution_days_trigger_correction():
    closes, vols = [100.0], [1000]
    for _ in range(5):              # 5x: +0,5 % leicht, dann -1 % auf höherem Volumen
        closes += [closes[-1] * 1.005, closes[-1] * 1.005 * 0.99]
        vols += [1000, 1500]
    tl = compute_market_timeline({"SPY": _bars(closes, vols)}, MarketParams(count_stall_days=False),
                                 initial_state=MarketState.CONFIRMED_UPTREND)
    assert tl.states.iloc[1] == MarketState.CONFIRMED_UPTREND.value
    assert tl.states.iloc[-1] == MarketState.CORRECTION.value


def test_default_start_state_is_correction_until_ftd():
    # M-24: ohne FTD kein Bullenmarkt – auch ein steigender Markt ohne FTD bleibt in Correction
    closes = [100 + 0.1 * i for i in range(30)]
    tl = compute_market_timeline({"SPY": _bars(closes, [1000] * 30)}, MarketParams(count_stall_days=False))
    assert set(tl.states) == {MarketState.CORRECTION.value}


def test_follow_through_day_from_day_4():
    # Abwärtsphase -> Correction, dann Rally: Tag 1 up, Tag 2-3 klein, Tag 4 +2 % auf mehr Volumen
    closes = [100, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90]
    vols = [1000, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400]
    closes += [90.5, 90.7, 90.9, 92.8]
    vols += [1000, 900, 800, 2000]
    tl = compute_market_timeline({"SPY": _bars(closes, vols)}, MarketParams(count_stall_days=False),
                                 initial_state=MarketState.CORRECTION)
    assert tl.states.iloc[-1] == MarketState.CONFIRMED_UPTREND.value
    ftd = [e for e in tl.events if e["type"] == "follow_through_day"]
    assert ftd and ftd[0]["rally_day"] >= 4


def test_no_ftd_before_day_4():
    closes = [100, 98, 96, 94, 92, 90, 92.5]   # +2.8 % am Rally-Tag 1
    vols = [1000, 1500, 1600, 1700, 1800, 1900, 3000]
    tl = compute_market_timeline({"SPY": _bars(closes, vols)}, MarketParams(count_stall_days=False),
                                 initial_state=MarketState.CORRECTION)
    assert tl.states.iloc[-1] == MarketState.CORRECTION.value

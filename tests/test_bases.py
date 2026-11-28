"""Base-Erkennung (screen/bases.py): Cup with Handle vs. ungültiges Handle."""

import numpy as np
import pandas as pd

from canslim.screen.bases import detect_base
from canslim.screen.technicals import weekly


def _weekly_from_path(points):
    """points: [(Wochen, Zielkurs), ...] -> tägliche Kurse linear dazwischen -> Wochenbalken."""
    closes, last = [], 50.0
    for weeks, target in points:
        closes += list(np.linspace(last, target, weeks * 5, endpoint=False))
        last = target
    closes += [last] * 10
    c = np.asarray(closes)
    idx = pd.bdate_range("2024-01-01", periods=len(c))
    df = pd.DataFrame({"open": c, "high": c * 1.002, "low": c * 0.998, "close": c, "volume": 1e6}, index=idx)
    return weekly(df)


def test_proper_handle_gives_pivot_at_handle_high():
    # +100 % Vorlauf, Cup 100 -> 75 -> 98, Handle -8 % in der oberen Hälfte
    w = _weekly_from_path([(30, 100), (8, 75), (8, 98), (3, 90.5), (1, 93)])
    b = detect_base(w)
    assert b.base_type == "cup_with_handle"
    assert b.pivot < 100 and abs(b.pivot - 98) < 2


def test_handle_collapsing_into_lower_half_is_not_a_handle():
    # rechte Seite bis 98, dann Absturz auf 80 (untere Hälfte der Base 75-100) -> kein Handle
    w = _weekly_from_path([(30, 100), (8, 75), (8, 98), (4, 80), (1, 81)])
    b = detect_base(w)
    assert b.base_type == "cup_no_handle"
    assert abs(b.pivot - 100) < 1                     # Pivot = Base-Hoch, nicht das Hoch des "Handles"
    assert any("Handle ungültig" in r for r in b.reasons)
    assert "B-handle_upper_half" not in b.checks


def test_base_window_gives_identical_base_on_long_history():
    import numpy as np
    import pandas as pd

    from canslim.data.prices import SyntheticPriceProvider
    from canslim.screen import bases as B
    from canslim.screen.screener import base_window
    from canslim.screen.technicals import weekly

    bars = SyntheticPriceProvider(n_symbols=12, days=2600).get_bars()
    cols = ["open", "high", "low", "close", "volume"]
    for sym in [s for s in bars if s.startswith("SYN")]:
        for end in bars[sym].index[[-1, -137, -900]]:
            daily = bars[sym].loc[:end]
            full, short = B.detect_base(weekly(daily[cols])), B.detect_base(weekly(base_window(daily)[cols]))
            assert (full.found, full.base_type, full.pivot, full.weeks, full.depth_pct, full.prior_uptrend_pct) == \
                (short.found, short.base_type, short.pivot, short.weeks, short.depth_pct, short.prior_uptrend_pct)
            assert {k: v for k, v in full.checks.items()} == {k: v for k, v in short.checks.items()}
            assert np.isclose(full.tight_weeks or 0, short.tight_weeks or 0) and full.dry_up == short.dry_up


def test_buy_zone_signal_catches_breakouts_of_the_last_days():
    import pandas as pd

    from canslim.screen.bases import breakout_signal, buy_zone_signal
    from canslim.screen.technicals import add_indicators

    def ind(tail_closes, tail_vols):
        closes = [97.0] * 200 + tail_closes
        vols = [1e6] * 200 + tail_vols
        idx = pd.bdate_range("2024-01-01", periods=len(closes))
        return add_indicators(pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes,
                                            "volume": vols}, index=idx))

    today = ind([102.0], [3e6])
    assert buy_zone_signal(today, 100.0) == 0 and breakout_signal(today, 100.0)
    three = ind([102.0, 103.0, 101.5, 104.0], [3e6, 1e6, 1e6, 1e6])         # Breakout vor 3 Tagen, noch in der Zone
    assert buy_zone_signal(three, 100.0) == 3 and not breakout_signal(three, 100.0)
    assert buy_zone_signal(three, 100.0, days=1) is None                     # nur Breakout-Tag wie früher
    old = ind([102.0] + [103.0] * 5, [3e6] + [1e6] * 5)                      # 5 Tage her -> außerhalb von 5 Tagen
    assert buy_zone_signal(old, 100.0) is None
    weak = ind([102.0, 103.0], [1.2e6, 1e6])                                 # Breakout-Volumen nur +20 %
    assert buy_zone_signal(weak, 100.0) is None
    failed = ind([102.0, 99.0, 102.0], [3e6, 1e6, 1e6])                      # zwischendurch unter dem Pivot
    assert buy_zone_signal(failed, 100.0) is None
    extended = ind([102.0, 106.0], [3e6, 1e6])                               # heute > Pivot + 5 %
    assert buy_zone_signal(extended, 100.0) is None


def test_fast_base_detection_equals_the_pandas_version():
    """detect_base_done (numpy, Backtest) liefert bitgleich dasselbe wie die ursprüngliche pandas-Fassung –
    für jede Woche vieler synthetischer Aktien, mit float32- und float64-Kursen."""
    from canslim.data.prices import SyntheticPriceProvider
    from canslim.screen import bases as B
    from canslim.screen.technicals import add_indicators, weekly

    bars = SyntheticPriceProvider(n_symbols=10, days=700).get_bars()
    n = 0
    for b in bars.values():
        for dt in ("float32", "float64"):
            wf = weekly(add_indicators(b.astype(dt))[["open", "high", "low", "close", "volume"]])
            for k in range(5, len(wf) + 1, 2):
                assert B.detect_base_done(wf.iloc[:k]) == B._detect_base_done_pandas(wf.iloc[:k]), (dt, k)
                n += 1
    assert n > 1000


def test_weekly_upto_equals_weekly_and_universe_mask_equals_filter():
    """Backtest-Abkürzungen: Wochen bis zum Stichtag aus vorberechneten Wochen = weekly() je Stichtag
    (OHLCV bitgleich, Durchschnitte bis auf Rundung), Universum je Tag = universe_filter je Tag."""
    import numpy as np

    from canslim.data.prices import SyntheticPriceProvider
    from canslim.screen.technicals import WEEK_COLS, add_indicators, weekly, weekly_upto
    from canslim.screen.universe import universe_filter, universe_mask

    for b in list(SyntheticPriceProvider(n_symbols=4, days=500).get_bars().values()):
        for dt in ("float32", "float64"):
            ind = add_indicators(b.astype(dt))
            wf = weekly(ind[WEEK_COLS])
            mask = universe_mask(ind)
            for i in range(30, len(ind), 7):
                a, f = weekly(ind.iloc[: i + 1][WEEK_COLS]), weekly_upto(wf, ind.iloc[: i + 1])
                price_cols = [c for c in WEEK_COLS if c != "volume"]
                assert a[price_cols].equals(f[price_cols])          # OHLC bitgleich
                # Wochenvolumen ist eine Summe: in float32 hängt das letzte Bit von der Summationsreihenfolge der
                # pandas-Version ab (CI: 4246358.0 vs. 4246358.5) – dort nur relative Genauigkeit von float32
                rtol = 1e-6 if dt == "float32" else 1e-9
                assert np.allclose(a["volume"].to_numpy(float), f["volume"].to_numpy(float), rtol=rtol, atol=0)
                assert np.allclose(a.to_numpy(float), f.to_numpy(float), rtol=rtol, atol=0, equal_nan=True)
                assert mask[i] == universe_filter(ind.iloc[: i + 1])["pass"]

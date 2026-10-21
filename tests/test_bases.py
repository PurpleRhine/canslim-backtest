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

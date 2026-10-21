"""Zusätzliche Verkaufsregeln (Regelwerk §7.3–7.5): WEAK-06, SELL-04, SELL-05, BRK-04 und Warnungen."""

import numpy as np
import pandas as pd

from canslim.screen.technicals import add_indicators, weekly
from canslim.trading.manager import Portfolio, manage_day
from canslim.trading.risk import Position, evaluate_exit, ma200_turns_down, railroad_tracks

DAYS = pd.bdate_range("2024-01-01", periods=500)


def _frame(close, rng_pct=0.5, volume=1e6):
    """Tageskerzen ohne Gaps: Eröffnung = Vortagesschluss, Range +-rng_pct % um den Schluss."""
    c = np.asarray(close, dtype=float)
    r = np.broadcast_to(np.asarray(rng_pct, dtype=float), c.shape) / 100
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + r), "low": np.minimum(o, c) * (1 - r),
                       "close": c, "volume": np.broadcast_to(volume, c.shape).astype(float)}, index=DAYS[:len(c)])
    return add_indicators(df)


def _held(ind, entry_idx=0, entry_price=None):
    """Position nach abgelaufener 8-Wochen-Regel (sonst würde PROFIT-01 bei +20 % zuerst greifen)."""
    d = ind.index[entry_idx]
    p = Position("X", d, entry_price or float(ind["close"].iloc[entry_idx]), 10)
    p.eight_week_hold_until = d + pd.Timedelta(weeks=8)
    return p


def _exit(p, ind, rs=None):
    return evaluate_exit(p, ind, weekly(ind[["open", "high", "low", "close", "volume"]]), "confirmed_uptrend", rs)


def test_rs_below_70_sells_except_during_eight_week_hold():
    ind = _frame(np.linspace(100, 110, 60))
    assert _exit(_held(ind), ind, rs=65)[0] == "WEAK-06_rs_below_70"
    assert _exit(_held(ind), ind, rs=75)[0] is None
    assert _exit(_held(ind), ind, rs=None)[0] is None
    p = _held(ind)
    p.eight_week_hold_until = ind.index[-1] + pd.Timedelta(days=5)   # 8-Wochen-Regel läuft noch
    assert _exit(p, ind, rs=65)[0] is None


def _climax(n_quiet=140, wild_week=False):
    quiet = np.linspace(100, 160, n_quiet)
    run = quiet[-1] * np.cumprod([1.03, 1.025, 1.03, 0.995, 1.03, 1.035, 1.03, 1.03, 1.04, 1.035])
    rng = np.r_[np.full(n_quiet, 0.5), np.full(10, 1.0)]
    if wild_week:
        rng[100:105] = 15.0                     # früher im Lauf eine Woche mit noch größerer Range
    return _frame(np.r_[quiet, run], rng_pct=rng)


def test_climax_run_after_long_advance():
    ind = _climax()
    assert _exit(_held(ind), ind)[0] == "SELL-04_climax_run"          # 9 von 10 Tagen up + größte Wochen-Range
    wild = _climax(wild_week=True)
    assert _exit(_held(wild), wild)[0] is None                          # Wochen-Range kein Rekord seit Kauf
    short = _climax(n_quiet=60)                                        # erst ~14 Wochen gehalten: kein langer Lauf
    assert _exit(_held(short), short)[0] is None


def _weeks(w1_range=5.0, w2_range=4.5, vol=3e6, w2_gain=0.5):
    idx = pd.date_range("2025-01-03", periods=14, freq="W-FRI")
    close = list(np.linspace(100, 126, 12))
    c1 = close[-1] * 1.04
    close += [c1, c1 * (1 + w2_gain / 100)]
    rng = [2.0] * 12 + [w1_range, w2_range]
    volume = [1e6] * 12 + [vol, vol]
    c = np.array(close)
    return pd.DataFrame({"open": c - 0.5, "high": c + np.array(rng) / 2, "low": c - np.array(rng) / 2,
                         "close": c, "volume": volume}, index=idx)


def test_railroad_tracks_on_weekly_bars():
    assert railroad_tracks(_weeks())
    assert not railroad_tracks(_weeks(w2_gain=5))          # 2. Woche mit klarem Fortschritt
    assert not railroad_tracks(_weeks(vol=1.2e6))          # Volumen nicht "sehr hoch"
    assert not railroad_tracks(_weeks(w2_range=2.5))       # Ranges nicht ähnlich groß
    assert not railroad_tracks(_weeks().iloc[-10:])        # zu wenig Historie


def test_200_day_line_turning_down_after_long_rise():
    close = np.r_[np.linspace(50, 120, 330), np.linspace(120, 75, 140)]
    ind = _frame(close)
    assert not ma200_turns_down(ind.iloc[:340])            # 200-Tage-Linie steigt noch
    assert ma200_turns_down(ind)
    assert _exit(_held(ind, 0, 50.0), ind)[0] == "BRK-04_200d_turns_down"
    fresh = _held(ind, len(ind) - 30, float(ind["close"].iloc[-30]))   # erst 6 Wochen gehalten
    fresh.stop, fresh.eight_week_hold_until = 1.0, None                # Stop und 8-Wochen-Regel außen vor
    assert _exit(fresh, ind)[0] != "BRK-04_200d_turns_down"


def test_warnings_far_above_200_day_line_and_decline_from_peak():
    close = np.r_[np.linspace(40, 100, 250), np.linspace(100, 87, 10)]
    ind = _frame(close)
    p = _held(ind, 240, 90.0)
    p.eight_week_hold_until = ind.index[-1] + pd.Timedelta(days=5)   # BRK-Signale ruhen, nur Warnungen
    reason, warnings = _exit(p, ind)
    assert reason is None and "WEAK-05_decline_from_peak" in warnings
    steep = _frame(np.geomspace(10, 100, 260))
    _, warnings = _exit(_held(steep, 250), steep)
    assert "SELL-10_far_above_200d" in warnings


def test_manage_day_passes_rs_to_exit_rules():
    class Broker:
        held = {"X": {"qty": 10, "avg_entry_price": 100.0}}
        orders = []

        def positions(self):
            return dict(self.held)

        def equity(self):
            return 100_000.0

        def cash(self):
            return 99_000.0

        def sell(self, symbol, qty, reason):
            self.orders.append((symbol, reason))

        def set_stop(self, *a):
            pass

        def buy(self, *a, **k):
            pass

    ind = _frame(np.linspace(100, 110, 60))
    pf = Portfolio({"X": _held(ind, 0, 100.0)})
    b = Broker()
    events = manage_day(pf, b, "confirmed_uptrend", {"X": ind}, None, ind.index[-1], {"X": 60.0})
    assert b.orders == [("X", "WEAK-06_rs_below_70")]
    assert any(e["type"] == "sell" and e["reason"] == "WEAK-06_rs_below_70" for e in events)

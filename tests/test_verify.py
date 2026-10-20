import pandas as pd

from canslim.data.verify import aggregate_minutes, compare


def _minute(ts_ny, o, h, l, c, v):
    t = pd.Timestamp(ts_ny, tz="America/New_York").tz_convert("UTC").isoformat()
    return {"t": t, "o": o, "h": h, "l": l, "c": c, "v": v}


def test_regular_session_vs_extended_hours():
    m = pd.DataFrame([
        _minute("2026-10-20 08:00", 99, 99, 95, 96, 1000),       # Vorbörse: tieferes Tief
        _minute("2026-10-20 09:30", 100, 101, 99.5, 100.5, 5000),
        _minute("2026-10-20 15:59", 100.5, 102, 100, 101, 7000),
        _minute("2026-10-20 16:00", 101, 101, 101, 101, 3000),     # Schlussauktion gehört zur Sitzung
        _minute("2026-10-20 18:00", 101, 104, 101, 103, 2000),    # Nachbörse: höheres Hoch
    ])
    agg = aggregate_minutes(m)
    rth, ext = agg["rth"].iloc[0], agg["ext"].iloc[0]
    assert (rth["open"], rth["high"], rth["low"], rth["close"], rth["volume"]) == (100, 102, 99.5, 101, 15000)
    assert (ext["high"], ext["low"], ext["close"], ext["volume"]) == (104, 95, 103, 18000)
    daily = pd.DataFrame({"open": [100], "high": [102], "low": [99.5], "close": [101], "volume": [18000]},
                         index=[pd.Timestamp("2026-10-20")])
    cmp = compare(daily, agg).iloc[0]
    assert cmp["high_vs_rth_%"] == 0 and cmp["high_vs_ext_%"] < 0         # Preise = reguläre Sitzung
    assert cmp["volume_vs_ext_%"] == 0                                     # Volumen = ganzer Tag
    assert (cmp["pre_share_%"], cmp["post_share_%"]) == (5.56, 11.11)

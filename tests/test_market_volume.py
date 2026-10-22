"""M1/M2: Marktrichtung mit Börsenvolumen und nur S&P 500 + Nasdaq; Parameter-Überschreibung für Varianten."""

import numpy as np
import pandas as pd
import pytest

from canslim.config import P, set_override
from canslim.market.direction import direction_indexes, exchange_volume

IDX = pd.bdate_range("2024-01-01", periods=10)


def _bars(vol, raw=None):
    df = pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": vol}, index=IDX)
    if raw is not None:
        df["volume_raw"] = raw
    return df


def test_exchange_volume_sums_raw_volume_per_exchange():
    bars = {"A": _bars(1.0, raw=100.0), "B": _bars(1.0, raw=50.0), "C": _bars(7.0), "SPY": _bars(999.0)}
    v = exchange_volume(bars, {"A": "NYSE", "B": "NYSE", "C": "NASDAQ", "SPY": "ARCA"}, exclude={"SPY"})
    assert (v["NYSE"] == 150.0).all() and (v["NASDAQ"] == 7.0).all() and set(v) == {"NYSE", "NASDAQ"}
    assert v["NYSE"].attrs["stocks"] == 2


def test_direction_indexes_use_exchange_volume_and_skip_dow(monkeypatch):
    monkeypatch.setitem(P("implementation", "market"), "min_exchange_stocks", 2)
    rng = np.arange(1, 11, dtype=float)
    bars = {"SPY": _bars(5.0), "QQQ": _bars(6.0), "DIA": _bars(7.0),
            "N1": _bars(1.0, raw=rng), "N2": _bars(1.0, raw=rng), "Q1": _bars(1.0, raw=rng * 10)}
    ex = {"N1": "NYSE", "N2": "NYSE", "Q1": "NASDAQ"}
    out = direction_indexes(bars, ex)
    assert set(out) == {"SPY", "QQQ"}                                       # M2: kein Dow
    assert list(out["SPY"]["volume"]) == list(rng * 2)                      # M1: NYSE-Summe statt SPY-Volumen
    assert (out["QQQ"]["volume"] == 6.0).all()                              # nur 1 Nasdaq-Aktie < Mindestzahl -> ETF
    assert (bars["SPY"]["volume"] == 5.0).all()                             # Original unverändert
    monkeypatch.setitem(P("implementation", "market"), "volume_source", "etf")
    assert (direction_indexes(bars, ex)["SPY"]["volume"] == 5.0).all()
    assert (direction_indexes(bars, None)["SPY"]["volume"] == 5.0).all()    # ohne Börsenzuordnung: ETF


def test_set_override_changes_parameter_for_this_process_only(monkeypatch):
    m = P("implementation", "market")
    monkeypatch.setitem(m, "ftd_min_gain_pct", m["ftd_min_gain_pct"])     # nach dem Test zurücksetzen
    set_override("implementation.market.ftd_min_gain_pct=1.25")
    assert P("implementation", "market", "ftd_min_gain_pct") == 1.25
    with pytest.raises(KeyError):
        set_override("implementation.market.gibts_nicht=1")
    with pytest.raises(ValueError):
        set_override("ohne_gleichheitszeichen")

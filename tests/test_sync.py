"""Inkrementelles Laden der Kurse (data/sync.py)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from canslim.data import store
from canslim.data.sync import sync_bars

DAYS = pd.bdate_range("2024-01-01", "2026-10-20")


class FakeProvider:
    """Liefert für jedes Symbol dieselbe Kursreihe; merkt sich die angefragten Zeiträume."""

    def __init__(self):
        self.calls: list[tuple[list[str], pd.Timestamp]] = []
        self.factor = {}                       # Symbol -> Faktor für bereinigte Historie (Split)

    def get_bars(self, symbols, start, end):
        self.calls.append((list(symbols), pd.Timestamp(start)))
        idx = DAYS[(DAYS >= pd.Timestamp(start)) & (DAYS <= pd.Timestamp(end))]
        out = {}
        for s in symbols:
            c = np.linspace(10, 50, len(DAYS))[DAYS.get_indexer(idx)] * self.factor.get(s, 1.0)
            out[s] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6,
                                   "close_raw": c, "volume_raw": 1e6}, index=idx)
        return out


@pytest.fixture()
def tmp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "data_dir", lambda: tmp_path)


def test_second_run_only_fetches_new_days(tmp_store):
    prov = FakeProvider()
    first = sync_bars(prov, ["AAA", "BBB"], date(2024, 3, 1), date(2026, 10, 16))
    assert prov.calls[-1][1] == pd.Timestamp("2024-03-01")
    second = sync_bars(prov, ["AAA", "BBB"], date(2024, 3, 6), date(2026, 10, 20))
    assert len(prov.calls) == 2                                  # nur ein inkrementeller Abruf
    assert prov.calls[-1][1] >= pd.Timestamp("2026-10-01")       # ab kurz vor dem letzten Stand
    assert second["AAA"].index[-1] == pd.Timestamp("2026-10-20")
    assert second["AAA"].index[0] >= pd.Timestamp("2024-03-06")
    full = FakeProvider().get_bars(["AAA"], date(2024, 3, 6), date(2026, 10, 20))["AAA"]
    pd.testing.assert_frame_equal(second["AAA"], full, check_freq=False)
    assert first["AAA"].index[-1] == pd.Timestamp("2026-10-16")


def test_changed_adjusted_history_triggers_full_reload(tmp_store):
    prov = FakeProvider()
    sync_bars(prov, ["AAA", "BBB"], date(2024, 3, 1), date(2026, 10, 16))
    prov.factor["AAA"] = 0.5                                     # Split: ganze Historie halbiert
    res = sync_bars(prov, ["AAA", "BBB"], date(2024, 3, 1), date(2026, 10, 20))
    assert prov.calls[-1] == (["AAA"], pd.Timestamp("2024-03-01"))   # nur AAA komplett neu
    assert res["AAA"]["close"].iloc[0] == pytest.approx(res["BBB"]["close"].iloc[0] * 0.5)
    assert store.load_bars("AAA")["close"].iloc[0] == pytest.approx(res["AAA"]["close"].iloc[0])


def test_stored_bars_without_raw_columns_are_reloaded(tmp_store):
    prov = FakeProvider()
    old = prov.get_bars(["AAA"], date(2024, 3, 1), date(2026, 10, 16))["AAA"].drop(columns=["close_raw", "volume_raw"])
    store.save_bars("AAA", old)
    sync_bars(prov, ["AAA"], date(2024, 3, 1), date(2026, 10, 20))
    assert prov.calls[-1] == (["AAA"], pd.Timestamp("2024-03-01"))


def test_full_reload_keeps_longer_stored_history(tmp_store):
    prov = FakeProvider()
    sync_bars(prov, ["AAA"], date(2024, 1, 2), date(2026, 10, 16))           # lange Historie (Backtest)
    prov.factor["AAA"] = 0.5                                                 # Split
    res = sync_bars(prov, ["AAA"], date(2025, 6, 2), date(2026, 10, 20))     # täglicher Lauf: kürzeres Fenster
    assert prov.calls[-1] == (["AAA"], pd.Timestamp("2024-01-02"))          # ab Beginn der Ablage neu
    assert store.load_bars("AAA").index[0] == pd.Timestamp("2024-01-02")
    assert res["AAA"].index[0] >= pd.Timestamp("2025-06-02")                # Rückgabe weiter nur das Fenster

"""Industriegruppen (Regelwerk §8): SIC-Zuordnung, Gruppenrang (G-02), Gruppenbestätigung (G-05)."""

import numpy as np
import pandas as pd

from canslim.screen.groups import group_checks, group_table, resolve_groups
from canslim.screen.ranking import MUST_RULES, rank
from canslim.screen.screener import screen_universe
from canslim.screen.technicals import add_indicators

IDX = pd.bdate_range("2024-01-01", periods=300)


def _ind(start: float, end: float, volume: float = 1e6) -> pd.DataFrame:
    c = np.linspace(start, end, len(IDX))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": volume}, index=IDX)
    return add_indicators(df)


def test_small_sic_groups_roll_up():
    sic = {"A": {"sic": "3674"}, "B": {"sic": "3674"}, "C": {"sic": "3674"},
           "D": {"sic": "3672"}, "E": {"sic": "3672"}, "F": {"sic": "3679"},
           "G": {"sic": "1311"}, "H": {"sic": None}, "I": {"sic": "0000"}}
    g = resolve_groups(sic, list(sic), min_members=3)
    assert g["A"] == g["B"] == g["C"] == "3674"
    assert g["D"] == g["E"] == g["F"] == "367x"          # 2 + 1 Mitglied -> 3-stellig zusammengefasst
    assert "G" not in g and "H" not in g and "I" not in g  # Einzelfirma bzw. ohne Code: keine Gruppe


def test_group_rank_by_median_6m_performance_and_universe_members_only():
    # 12 Gruppen à 3 Aktien; Gruppe k steigt um k*10 % -> Gruppe 11 ist die stärkste
    ind, sic = {}, {}
    for k in range(12):
        for j in range(3):
            sym = f"G{k}S{j}"
            ind[sym] = _ind(20, 20 * (1 + k / 10 + j / 100))
            sic[sym] = {"sic": f"{1000 + k * 10:04d}", "name": f"Gruppe {k}"}
    ind["PENNY"] = _ind(2, 3)                             # fällt durch den Universumsfilter
    sic["PENNY"] = {"sic": "1110", "name": "Gruppe 11"}
    gt = group_table(IDX[-1], ind, sic)
    t = gt.table
    assert len(t) == 12 and t.index[0] == "1110" and t.loc["1110", "rank"] == 1
    assert "PENNY" not in gt.members and t.loc["1110", "members"] == 3
    assert t["top"].sum() == 2 and t.loc["1100", "top"]        # ceil(12 * 20/197) = 2 Top-Gruppen
    assert t["bottom"].sum() == 1 and t.loc["1000", "bottom"]  # floor(12 * 20/197) = 1 Bottom-Gruppe
    assert t.loc["1110", "name"] == "Gruppe 11"


def test_group_table_uses_only_data_up_to_as_of():
    ind = {f"S{j}": _ind(20, 40) for j in range(3)}
    sic = {s: {"sic": "3674"} for s in ind}
    full = group_table(IDX[200], ind, sic)
    cut = group_table(IDX[200], {s: d.loc[:IDX[200]] for s, d in ind.items()}, sic)
    pd.testing.assert_frame_equal(full.table, cut.table)


def test_group_confirmation_needs_another_strong_member():
    ind = {s: _ind(20, 40) for s in ("A", "B", "C")}
    gt = group_table(IDX[-1], ind, {s: {"sic": "3674"} for s in ind})
    checks, info = group_checks("A", gt, pd.Series({"A": 95, "B": 85, "C": 40}))
    assert checks["G-05"] is True and info["group_confirmed_by"] == "B"
    checks, _ = group_checks("A", gt, pd.Series({"A": 95, "B": 60, "C": 40}))
    assert checks["G-05"] is False                        # nur die Aktie selbst ist stark ("Lone Ranger")
    checks, info = group_checks("X", gt, pd.Series({"X": 95}))
    assert checks == {"G-02": None, "G-02_bottom": None, "G-05": None} and info == {}
    assert group_checks("A", None, pd.Series({"A": 95}))[0]["G-05"] is None


def test_bottom_group_caps_tier_and_missing_group_caps_like_other_must():
    must = {k: True for k in MUST_RULES}
    assert rank({**must, "C-03": True}).tier == "A"
    r = rank({**must, "C-03": True, "G-02_bottom": True})
    assert r.tier == "C" and "G-02_bottom" in r.warnings  # G-02: nie etwas aus den Bottom-Gruppen
    r = rank({**must, "G-05": None})
    assert r.tier == "C" and r.must_missing == ["G-05"]
    assert rank({**must, "G-05": False}).must_failed == ["G-05"]


def test_screen_reports_group_columns():
    ind = {s: _ind(20, 40) for s in ("A", "B", "C")}
    gt = group_table(IDX[-1], ind, {s: {"sic": "3674", "name": "Semis"} for s in ind})
    rs = pd.DataFrame({"A": 95.0, "B": 90.0, "C": 85.0}, index=IDX)
    res = screen_universe(IDX[-1], ind, rs, "confirmed_uptrend", allow_missing_must=True, groups=gt)
    row = res.set_index("symbol").loc["A"]
    assert row["group"] == "3674" and row["group_name"] == "Semis" and row["group_rank"] == 1
    assert row["checks"]["G-05"] is True


def test_load_sic_map_fetches_missing_once_and_keeps_cache(tmp_path, monkeypatch):
    from canslim.pipeline.runs import load_sic_map

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    calls = []

    class Client:
        def sic(self, cik):
            calls.append(cik)
            if cik == 3:
                raise ConnectionError("SEC nicht erreichbar")
            return "3674", "Semiconductors"

    class Fund:
        client = Client()

        def cik(self, sym):
            return {"AAA": 1, "BBB": 2, "CCC": 3}.get(sym)

    out = load_sic_map(["AAA", "BBB", "CCC", "ZZZ"], Fund())
    assert set(out) == {"AAA", "BBB"} and out["AAA"]["sic"] == "3674"
    assert calls == [1, 2, 3]                          # ZZZ hat keine CIK -> keine Anfrage
    out = load_sic_map(["AAA", "BBB"], Fund())          # zweiter Lauf: aus data/sic.json
    assert calls == [1, 2, 3] and set(out) == {"AAA", "BBB"}
    assert set(load_sic_map(["AAA", "CCC"])) == {"AAA"}  # ohne SEC-Zugang nur der gespeicherte Stand

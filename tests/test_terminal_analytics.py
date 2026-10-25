"""Journal-Berechnungen des Terminals (terminal/analytics.py, SPEC §3 und §5)."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from terminal import analytics as A

PARAMS = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "params.yaml").read_text(encoding="utf-8"))


def _fills(rows):
    return pd.DataFrame(rows, columns=["symbol", "side", "qty", "price", "time", "order_id"])


def _bars(closes, start="2026-01-05", raw_factor=1.0, spread=0.01):
    idx = pd.bdate_range(start, periods=len(closes))
    c = np.asarray(closes, dtype=float)
    df = pd.DataFrame({"open": c, "high": c * (1 + spread), "low": c * (1 - spread), "close": c,
                       "volume": 1e6}, index=idx)
    df["close_raw"] = df["close"] * raw_factor
    df["volume_raw"] = df["volume"] / raw_factor
    return df


# --------------------------------------------------------------------------- Round-Trips
def test_round_trip_fifo_with_pyramid_and_partial_sells():
    f = _fills([
        ("AAA", "buy", 10, 100.0, "2026-03-02 09:31", "b1"),
        ("AAA", "buy", 5, 110.0, "2026-03-05 09:31", "b2"),     # Nachkauf
        ("AAA", "sell", 8, 120.0, "2026-03-20 09:31", "s1"),    # Teilverkauf
        ("AAA", "sell", 7, 90.0, "2026-04-01 10:00", "s2"),     # Rest
        ("AAA", "buy", 3, 95.0, "2026-04-10 09:31", "b3"),      # neuer, offener Trade
    ])
    t = A.round_trips_from_fills(f)
    assert len(t) == 2
    first, second = t.iloc[0], t.iloc[1]
    assert first["entry_price"] == pytest.approx(1550 / 15)
    assert first["exit_price"] == pytest.approx((8 * 120 + 7 * 90) / 15)
    # FIFO: 8 x (120-100) + 2 x (90-100) + 5 x (90-110) = 160 - 20 - 100 = 40
    assert first["pnl"] == pytest.approx(40.0)
    assert first["return_pct"] == pytest.approx(((8 * 120 + 7 * 90) / 15) / (1550 / 15) * 100 - 100)
    assert first["entry_date"] == pd.Timestamp("2026-03-02") and first["exit_date"] == pd.Timestamp("2026-04-01")
    assert first["exit_order_ids"] == ["s1", "s2"]
    assert pd.isna(second["exit_date"]) and second["shares"] == 3


def test_alpaca_fill_times_become_new_york_trading_days():
    acts = [{"symbol": "AAA", "side": "buy", "qty": "10", "price": "50", "order_id": "x",
             "transaction_time": "2026-10-20T13:30:05Z"},          # 09:30 New York
            {"symbol": "AAA", "side": "sell", "qty": "10", "price": "55", "order_id": "y",
             "transaction_time": "2026-10-23T00:30:00Z"}]           # 20:30 New York am 22.10.
    t = A.round_trips_from_fills(A.fills_from_activities(acts))
    assert t.iloc[0]["entry_date"] == pd.Timestamp("2026-10-20")
    assert t.iloc[0]["exit_date"] == pd.Timestamp("2026-10-22")


def test_exit_reason_from_stop_order_and_journal():
    f = _fills([("AAA", "buy", 10, 100.0, "2026-03-02 09:31", "b1"), ("AAA", "sell", 10, 92.0, "2026-03-09 11:00", "s1"),
                ("BBB", "buy", 10, 50.0, "2026-03-02 09:31", "b2"), ("BBB", "sell", 10, 61.0, "2026-03-20 09:30", "s2")])
    t = A.round_trips_from_fills(f)
    orders = [{"id": "s1", "type": "stop"}, {"id": "s2", "type": "market"}]
    journal = [{"date": "2026-03-19", "events": [{"type": "sell", "symbol": "BBB", "reason": "PROFIT-01_target"}]}]
    t = A.exit_reasons_from_orders(t, orders, journal)
    assert dict(zip(t["symbol"], t["reason_out"])) == {"AAA": "LOSS-01_stop", "BBB": "PROFIT-01_target"}


def test_signals_fill_at_next_open_and_respect_the_limit():
    b = _bars([100, 101, 103, 104, 110, 108, 107])
    b["open"] = [100, 100.5, 102, 103.5, 109, 108.5, 107]
    sig = [{"action": "BUY", "symbol": "AAA", "qty": 10, "limit": 105, "ts": "2026-01-06T01:00:00"},   # NY 05.01.
           {"action": "SELL", "symbol": "AAA", "qty": None, "reason": "PROFIT-01_target", "ts": "2026-01-09T01:00:00"},
           {"action": "BUY", "symbol": "BBB", "qty": 5, "limit": 100, "ts": "2026-01-06T01:00:00"}]
    bars = {"AAA": b, "BBB": _bars([120, 121, 122])}       # BBB öffnet über dem Limit -> kein Fill
    t = A.round_trips_from_signals(sig, bars)
    assert list(t["symbol"]) == ["AAA"]
    r = t.iloc[0]
    assert r["entry_date"] == pd.Timestamp("2026-01-06") and r["entry_price"] == 100.5
    assert r["exit_date"] == pd.Timestamp("2026-01-09") and r["exit_price"] == 109
    assert r["reason_out"] == "PROFIT-01_target"


# --------------------------------------------------------------------------- MFE/MAE, Drift, R
def test_mfe_mae_on_traded_prices_after_split():
    # Kerzen nach einem späteren 2:1-Split halbiert, gehandelt wurde zum doppelten Kurs
    b = _bars([50, 52, 60, 47, 55], raw_factor=2.0, spread=0.0)
    mfe, mae = A.mfe_mae(b, b.index[0], b.index[-1], 100.0)
    assert mfe == pytest.approx(20.0) and mae == pytest.approx(-6.0)
    mfe_open, _ = A.mfe_mae(b, b.index[0], pd.NaT, 100.0)      # offener Trade bis heute
    assert mfe_open == pytest.approx(20.0)


def test_post_exit_drift_needs_20_trading_days():
    b = _bars([100] * 5 + list(np.linspace(100, 90, 20)), spread=0.0)
    exit_day = b.index[4]
    assert A.post_exit_drift(b, exit_day, 100.0) == pytest.approx(-10.0)
    assert math.isnan(A.post_exit_drift(b.iloc[:20], exit_day, 100.0))


def test_r_multiple_uses_8_percent_stop():
    assert A.r_multiple(-8.0) == pytest.approx(-1.0)
    assert A.r_multiple(16.0) == pytest.approx(2.0)
    assert A.r_multiple(10.0, stop_pct=5) == pytest.approx(2.0)
    assert math.isnan(A.r_multiple(np.nan))


def test_eight_week_rule_window():
    fast = _bars([100, 105, 112, 121, 119] + [118] * 50, spread=0.0)
    hold = A.eight_week_hold_until(fast, fast.index[0], 100.0)
    assert hold == fast.index[0] + pd.Timedelta(weeks=8)
    slow = _bars(list(np.linspace(100, 121, 40)), spread=0.0)
    assert A.eight_week_hold_until(slow, slow.index[0], 100.0) is None


# --------------------------------------------------------------------------- Prozess-Note
def _grade(ret=10.0, over=2.0, vol=60.0, market="confirmed_uptrend", tier="A", reason="PROFIT-01_target",
           exit_date=pd.Timestamp("2026-03-01"), hold=None):
    return A.process_grade(ret, over, vol, market, tier, reason, exit_date, hold)


def test_process_grade_a_b_c_d():
    assert _grade().grade == "A"
    assert _grade(ret=-6.0, reason="LOSS-01_stop").grade == "B"
    c = _grade(over=6.5)
    assert c.grade == "C" and c.entry_ok is False and c.entry_issues == ["> 5 % über Pivot"]
    d = _grade(ret=-9.5, vol=20.0, reason="manual")
    assert d.grade == "D" and d.entry_ok is False and d.exit_ok is False


def test_process_grade_slippage_tolerance_and_market():
    assert _grade(ret=-8.4, reason="LOSS-01_stop").exit_ok is True       # 8 % + 0,5 % Toleranz
    assert _grade(ret=-8.6, reason="LOSS-01_stop").exit_ok is False
    assert _grade(market="correction").entry_issues == ["Markt in Correction"]
    assert _grade(tier="C").entry_ok is False


def test_process_grade_eight_week_rule():
    hold = pd.Timestamp("2026-04-01")
    early = _grade(reason="PROFIT-01_target", exit_date=pd.Timestamp("2026-03-15"), hold=hold)
    assert early.exit_ok is False and "Verkauf in 8-Wochen-Frist" in early.exit_issues
    assert _grade(reason="LOSS-10_breakeven", exit_date=pd.Timestamp("2026-03-15"), hold=hold).exit_ok is True
    assert _grade(exit_date=pd.Timestamp("2026-04-02"), hold=hold).exit_ok is True


def test_missing_entry_data_is_not_a_violation():
    p = A.process_grade(5.0, None, None, None, None, "PROFIT-01_target", pd.Timestamp("2026-03-01"), None)
    assert p.entry_ok is None and p.grade == "A"
    open_trade = A.process_grade(np.nan, 1.0, 60.0, "confirmed_uptrend", "A", None, pd.NaT, None)
    assert open_trade.grade == "–" and open_trade.exit_ok is None


# --------------------------------------------------------------------------- Journal gesamt
def test_enrich_and_kpis_with_snapshot_from_screen_run():
    b = _bars([97] * 60 + [102] + list(np.linspace(103, 124, 20)), spread=0.0)
    b.iloc[60, b.columns.get_loc("volume")] = 3e6                     # Breakout-Tag +200 % Volumen
    entry_day, exit_day = b.index[61], b.index[-1]
    trades = pd.DataFrame([{"symbol": "AAA", "source": "paper", "entry_date": entry_day, "exit_date": exit_day,
                            "entry_price": 103.0, "exit_price": 124.0, "shares": 10, "return_pct": (124 / 103 - 1) * 100,
                            "pnl": 210.0, "reason_in": "breakout", "reason_out": "PROFIT-01_target"},
                           {"symbol": "AAA", "source": "paper", "entry_date": b.index[5], "exit_date": b.index[9],
                            "entry_price": 100.0, "exit_price": 92.5, "shares": 10, "return_pct": -7.5,
                            "pnl": -75.0, "reason_in": "breakout", "reason_out": "LOSS-01_stop"}])
    run = pd.DataFrame([{"symbol": "AAA", "tier": "A", "timing": "near_pivot", "pivot": 100.0,
                         "base_type": "cup_with_handle", "checks": {}}])
    states = pd.Series("confirmed_uptrend", index=b.index)
    e = A.enrich_trades(trades, {"AAA": b}, [(b.index[59], run)], states, PARAMS)
    win = e.iloc[0]
    assert win["tier"] == "A" and win["over_pivot"] == pytest.approx(3.0)
    assert win["bo_vol"] == pytest.approx(200.0) and win["market"] == "confirmed_uptrend"
    assert win["grade"] == "A" and win["r"] == pytest.approx(win["return_pct"] / 8)
    loss = e.iloc[1]
    assert pd.isna(loss["tier"]) and loss["grade"] == "B"          # vor dem Screen: Einstieg nicht prüfbar
    k = A.journal_kpis(e)
    assert k["n"] == 2 and k["hit_rate"] == 50 and k["rule_ok"] == 2
    assert A.process_quadrant(e) == {"ok_win": 1, "ok_loss": 1, "bad_win": 0, "bad_loss": 0}


def test_kpis_count_numpy_false_as_violation():
    t = pd.DataFrame({"exit_date": [pd.Timestamp("2026-01-02")] * 2, "return_pct": [5.0, -3.0],
                      "entry_ok": np.array([True, False]), "exit_ok": np.array([True, True]),
                      "r": [0.6, -0.4], "days": [5, 3]})
    assert A.journal_kpis(t)["rule_ok"] == 1


def test_r_histogram_and_exit_labels():
    t = pd.DataFrame({"exit_date": [pd.Timestamp("2026-01-02")] * 4, "r": [-1.2, -0.95, 0.1, 2.4],
                      "return_pct": [-9.6, -7.6, 0.8, 19.2],
                      "reason_out": ["manual", "LOSS-01_stop", "LOSS-10_breakeven", "PROFIT-01_target"]})
    h = dict((lbl, n) for lbl, n, _ in A.r_histogram(t))
    assert h["< −1R"] == 1 and h["−1R"] == 1 and h["0"] == 1 and h["+2R"] == 1
    stats = A.exit_reason_stats(t).set_index("label")
    assert stats.loc["LOSS-01 Stop", "count"] == 1 and "Manuell" in stats.index


# --------------------------------------------------------------------------- Portfolio, Markt, Screener
def test_max_positions_matches_core_and_buy_plan():
    from canslim.trading.risk import max_positions as core_max

    eqs = (2_000, 10_000, 100_000, 500_000, 2_000_000)
    assert [A._book_max_positions(e, PARAMS) for e in eqs] == [2, 3, 5, 6, 7]       # Buchtabelle PF-01
    assert [A.max_positions(e, PARAMS) for e in eqs] == [core_max(e) for e in eqs] == [2, 3, 5, 5, 5]   # Deckel A2
    plan = A.buy_plan(100.0, 102.0, 100_000, PARAMS)
    assert plan["zone"] == (100.0, pytest.approx(105.0)) and plan["stop"] == pytest.approx(102 * 0.92)
    assert plan["tranche_qty"] == int(100_000 * 0.20 // 105)                         # A1 wie im Kern


def test_open_risk():
    pos = [{"symbol": "AAA", "price": 110.0, "qty": 10}, {"symbol": "BBB", "price": 50.0, "qty": 20}]
    r = A.open_risk(pos, {"AAA": 100.0})
    assert r["risk"] == pytest.approx(100.0) and r["uncovered"] == ["BBB"]


def test_day_ledger_and_cells():
    closes = [100, 100.5, 100.0, 100.1, 99.0]
    vols = [1e6, 1.1e6, 1.2e6, 1.3e6, 1.0e6]
    idx = pd.bdate_range("2026-01-05", periods=5)
    b = pd.DataFrame({"close": closes, "volume": vols}, index=idx)
    led = A.day_ledger(b)
    assert list(led["type"]) == ["Distribution", "Stall Day"]          # -0,50 % bei mehr Volumen; +0,10 % = Stall
    assert led.iloc[0]["vol_chg"] == pytest.approx(1.2 / 1.1 * 100 - 100)
    assert led.iloc[0]["expires"] == idx[2] + pd.offsets.BDay(25)
    assert A.dd_cells(led, idx, window=5) == [False, False, True, True, False]
    # Follow-Through Day am 3. Tag setzt den Zähler zurück (wie im Kern)
    assert A.dd_cells(led, idx, window=5, reset_after=idx[2]) == [False, False, False, True, False]


def test_funnel_and_diff():
    run = pd.DataFrame([
        {"symbol": "A1", "tier": "A", "base_type": "flat_base", "buy_candidate": True, "must_failed": [],
         "must_missing": [], "checks": {"C-02": True, "A-01": True, "A-05": True, "B-02": True}},
        {"symbol": "B1", "tier": "C", "base_type": None, "buy_candidate": False, "must_failed": ["B-02"],
         "must_missing": [], "checks": {"C-02": True, "A-01": True, "A-05": True, "B-02": False}},
        {"symbol": "C1", "tier": "-", "base_type": None, "buy_candidate": False, "must_failed": ["C-02", "A-01"],
         "must_missing": ["A-05"], "checks": {"C-02": False}},
    ])
    f = {step: n for step, n, _ in A.funnel(run, 6000)}
    assert f["0 UNIVERSUM"] == 6000 and f["1 LIQUIDITÄT"] is None
    assert (f["2 RS ≥ 80"], f["3 C + A"], f["4 BASE"], f["5 TIER A/B"], f["6 KAUFKANDIDAT"]) == (3, 2, 1, 1, 1)
    fails = A.fail_reasons(run)
    assert fails["B-02"] == 1 and fails["Daten fehlen"] == 1
    prev = run.assign(tier=["B", "B", "-"])
    d = A.run_diff(prev, run)
    assert d["up"] == [("A1", "B", "A")] and d["out"] == ["B1"]


def test_leaders_and_exposure_by_group():
    run = pd.DataFrame({"symbol": ["NVDA", "AMD", "MSFT", "JPM", "XOM"], "tier": ["A", "B", "A", "C", "B"],
                        "group_name": ["Semis", "Semis", "Software", "Banks", None]})
    assert A.leaders_by_group(run) == [("Semis", 2), ("Software", 1)]
    assert A.leaders_by_group(run.drop(columns="group_name")) == []
    groups = A.symbol_groups(run, {"XOM": {"sic": "1311", "name": "Crude Petroleum"}, "NVDA": {"sic": "3674", "name": "x"},
                                   "ZZ": {"sic": None}})
    assert groups["NVDA"] == "Semis" and groups["XOM"] == "Crude Petroleum" and "ZZ" not in groups
    pos = [{"symbol": "NVDA", "qty": 10, "price": 100.0}, {"symbol": "AMD", "qty": 5, "price": 100.0},
           {"symbol": "QQQQ", "qty": 1, "price": 100.0}]
    expo = A.exposure_by_group(pos, 10_000.0, groups)
    assert expo[0] == ("Semis", 15.0, 2) and expo[1] == ("ohne Gruppe", 1.0, 1)
    assert A.exposure_by_group([], 10_000.0, groups) == []


def test_llm_review_and_cost_helpers():
    assert A.review_n_factor({"n_new_factor": {"present": True}}) is True
    assert A.review_n_factor({"n_new_factor": {"present": None}}) is None
    assert A.review_n_factor({"error": "refusal"}) is None and A.review_n_factor({}) is None
    usage = [{"date": "2026-10-05", "cost_usd": 0.12, "requests": 6}, {"date": "2026-10-19", "cost_usd": 0.08, "requests": 4},
             {"date": "2026-09-30", "cost_usd": 5.0, "requests": 9}, {"date": "2026-10-20", "cost_usd": None, "requests": 2}]
    cost, n = A.llm_cost_month(usage, pd.Timestamp("2026-10-21"))
    assert cost == pytest.approx(0.20) and n == 12
    assert A.llm_cost_month([], pd.Timestamp("2026-10-21")) == (None, 0)


# --------------------------------------------------------------------------- F7 Watchlist-Historie
def _screens():
    d1, d2 = pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-11")
    rows = [  # (Tag, Aktie, Tier, Timing, RS, Gruppenrang)
        (d1, "BBB", "B", "near_pivot", 99, 1), (d1, "AAA", "A", "building", 85, 5), (d1, "CCC", "A", "near_pivot", 95, 9),
        (d1, "ZZZ", "C", "near_pivot", 99, 1),                # Tier C: nicht auf der Watchlist
        (d1, "YYY", "A", "no_base", 99, 1),                   # keine Basis: nicht auf der Watchlist
        (d2, "AAA", "A", "near_pivot", 86, 5), (d2, "DDD", "B", "building", 90, 2)]
    return pd.DataFrame([{"date": d, "symbol": s, "tier": t, "timing": tm, "rs_rating": rs, "group_rank": g}
                         for d, s, t, tm, rs, g in rows])


def test_watchlist_rank_follows_the_fund_buy_order():
    w = A.watchlist_ranked(_screens())
    d1 = w[w["date"] == "2024-01-08"].set_index("symbol")
    assert list(d1.sort_values("rank").index) == ["CCC", "AAA", "BBB"]   # Tier A vor B, dann RS
    assert set(d1["list_size"]) == {3} and "ZZZ" not in w["symbol"].values and "YYY" not in w["symbol"].values


def test_week_takes_first_screen_per_stock_and_reranks():
    w = A.watchlist_ranked(_screens())
    wk = A.watchlist_period(w, "2024-01-08", "2024-01-14")
    assert list(wk["symbol"]) == ["CCC", "AAA", "BBB", "DDD"]
    assert wk.set_index("symbol").loc["AAA", "screens"] == 2 and wk["rank"].tolist() == [1, 2, 3, 4]
    assert A.watchlist_period(w, "2024-01-11", "2024-01-11")["symbol"].tolist() == ["AAA", "DDD"]


def test_forward_returns_buy_next_open_and_compare_with_spy():
    idx = pd.bdate_range("2024-01-01", periods=200)
    closes = pd.DataFrame({"AAA": np.linspace(100, 199, 200), "SPY": np.full(200, 50.0)}, index=idx)
    opens = closes - 1
    w = pd.DataFrame({"date": [idx[4]], "symbol": ["AAA"]})
    out = A.add_forward_returns(w, opens, closes).iloc[0]
    entry = opens["AAA"].iloc[5]                                          # Eröffnung am Tag nach dem Screen
    assert out["entry_date"] == idx[5]
    assert out["ret_1M"] == pytest.approx((closes["AAA"].iloc[26] / entry - 1) * 100)
    assert out["max_6M"] == pytest.approx((closes["AAA"].iloc[131] / entry - 1) * 100)
    assert out["spy_6M"] == pytest.approx((50 / 49 - 1) * 100) and out["vs_spy_6M"] == pytest.approx(
        out["ret_6M"] - out["spy_6M"])
    assert np.isnan(out["ret_1J"]) and np.isnan(out["ret_5J"])            # 1 Jahr noch nicht vorbei: leer
    assert out["ret_heute"] == pytest.approx((closes["AAA"].iloc[-1] / entry - 1) * 100)
    late = A.add_forward_returns(pd.DataFrame({"date": [idx[150]], "symbol": ["AAA"]}), opens, closes).iloc[0]
    assert np.isnan(late["ret_6M"]) and late["ret_1M"] == late["ret_1M"]   # 6 M noch nicht vorbei, 1 M schon
    assert np.isnan(late["max_6M"]) and late["ret_heute"] == late["ret_heute"]


def test_long_horizons_and_until_today_with_trading_halt():
    idx = pd.bdate_range("2015-01-01", periods=1400)
    a = np.linspace(10, 80, 1400)
    a[1300:] = np.nan                                                     # Handel eingestellt: letzter Kurs zählt
    closes = pd.DataFrame({"AAA": a, "SPY": np.linspace(100, 200, 1400)}, index=idx)
    out = A.add_forward_returns(pd.DataFrame({"date": [idx[9]], "symbol": ["AAA"]}), closes, closes).iloc[0]
    e = a[10]
    assert out["ret_1J"] == pytest.approx((a[262] / e - 1) * 100) and out["ret_3J"] == pytest.approx((a[766] / e - 1) * 100)
    assert out["ret_5J"] == pytest.approx((a[1270] / e - 1) * 100)
    assert out["ret_heute"] == pytest.approx((a[1299] / e - 1) * 100)
    assert out["max_6M"] == pytest.approx((a[136] / e - 1) * 100)           # Höchstkurs nur über 6 Monate


def test_rank_quality_and_buckets():
    rows = pd.DataFrame({"rank": range(1, 9), "symbol": list("ABCDEFGH"),
                         "ret_6M": [30, 20, 10, 5, 0, -5, -10, np.nan], "spy_6M": 5.0,
                         "max_6M": [60, 30, 20, 10, 5, 0, 0, np.nan]})
    rows["vs_spy_6M"] = rows["ret_6M"] - rows["spy_6M"]
    q = A.rank_quality(rows, top=5)
    assert q["n"] == 7 and q["top_mean"] == 13 and q["rest_mean"] == -7.5 and q["corr"] == pytest.approx(1.0)
    assert (q["best_symbol"], q["best_rank"]) == ("A", 1)
    b = {x["label"]: x for x in A.rank_buckets(rows)}
    assert b["Rang 1"]["mean"] == 30 and b["Rang 1"]["big"] == 100 and b["Rang 6–8"]["n"] == 2


def test_iso_weeks_and_bought_flag():
    wk = A.iso_weeks(pd.to_datetime(["2024-01-08", "2024-01-11", "2024-12-30", "2025-01-02"]))
    assert wk[["year", "week", "screens"]].values.tolist() == [[2024, 2, 2], [2025, 1, 2]]   # ISO: 30.12.24 = KW 1/2025
    assert wk["start"].iloc[1] == pd.Timestamp("2024-12-30")
    w = pd.DataFrame({"symbol": ["AAA", "AAA", "BBB"], "date": pd.to_datetime(["2024-01-08", "2024-03-01", "2024-01-08"])})
    t = pd.DataFrame({"symbol": ["AAA"], "entry_date": pd.to_datetime(["2024-01-09"])})
    assert A.mark_bought(w, t)["bought"].tolist() == [True, False, False]


def test_top_vs_rest_and_buckets_cover_all_horizons():
    rows = pd.DataFrame({"rank": [1, 2, 6], "ret_6M": [10.0, 20.0, -5.0], "ret_1J": [30.0, np.nan, 0.0],
                         "ret_3J": [np.nan] * 3, "ret_5J": [np.nan] * 3, "ret_heute": [50.0, 10.0, -20.0],
                         "spy_6M": 4.0, "spy_1J": 8.0, "spy_3J": np.nan, "spy_5J": np.nan, "spy_heute": 30.0,
                         "max_6M": [12.0, 25.0, 1.0]})
    rows["vs_spy_6M"] = rows["ret_6M"] - rows["spy_6M"]
    g = dict(A.top_vs_rest(rows, top=5))
    assert g["Top 5"]["6M"] == (15.0, 2) and g["Top 5"]["1J"] == (30.0, 1)          # fehlender Wert zählt nicht
    assert np.isnan(g["Top 5"]["3J"][0]) and g["Top 5"]["3J"][1] == 0                # Zeitraum noch nicht vorbei
    assert g["Rest (ab Rang 6)"]["heute"] == (-20.0, 1) and g["SPY (gleiche Kauftage)"]["heute"] == (30.0, 3)
    b = {x["label"]: x for x in A.rank_buckets(rows)}
    assert b["Rang 1"]["means"]["heute"] == (50.0, 1) and b["Rang 6–8"]["means"]["1J"] == (0.0, 1)


def test_spy_until_today():
    idx = pd.bdate_range("2024-01-01", periods=50)
    closes = pd.DataFrame({"AAA": np.linspace(10, 20, 50), "SPY": np.linspace(100, 150, 50)}, index=idx)
    out = A.add_forward_returns(pd.DataFrame({"date": [idx[0]], "symbol": ["AAA"]}), closes, closes).iloc[0]
    assert out["spy_heute"] == pytest.approx((150 / closes["SPY"].iloc[1] - 1) * 100)


def test_watchlist_order_uses_no_future_prices():
    """Kein Lookahead: Der Rang kommt nur aus dem Screen des Tages (Tier, RS, Gruppenrang). Spätere Kurse
    ändern die Rendite-Spalten, aber nie die Reihenfolge – weder am Tag noch in der Woche."""
    scr = _screens()
    idx = pd.bdate_range("2024-01-01", periods=400)
    rng = np.random.default_rng(1)
    syms = ["AAA", "BBB", "CCC", "DDD", "SPY"]
    base = pd.DataFrame({s: 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 400))) for s in syms}, index=idx)
    future = base.copy()
    later = future.index > pd.Timestamp("2024-01-11")
    future.loc[later, "CCC"] *= 0.1                                      # Rang 1 bricht danach ein …
    future.loc[later, "DDD"] *= 10                                       # … der letzte Rang verzehnfacht sich
    orders = []
    for closes in (base, future):
        w = A.add_forward_returns(A.watchlist_ranked(scr), closes, closes)
        orders.append((w[["date", "symbol", "rank"]].values.tolist(),
                       A.watchlist_period(w, "2024-01-08", "2024-01-14")["symbol"].tolist()))
    assert orders[0] == orders[1]
    w = A.add_forward_returns(A.watchlist_ranked(scr), future, future)
    wk = A.watchlist_period(w, "2024-01-08", "2024-01-14")
    assert wk["symbol"].tolist()[0] == "CCC" and wk.set_index("symbol").loc["CCC", "ret_6M"] < -80

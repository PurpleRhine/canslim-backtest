"""Build the figures of the case study (docs/case_study/figures/) from the published run results.

Usage: pip install -e ".[casestudy]"; python tools/case_study.py /path/to/results

The results directory contains one report per backtest run in `runs/`. For runs on Alpaca and SEC EDGAR data the
script also reads trades and the forward returns of screened stocks. For runs on Sharadar data it reads only
aggregated figures (CAGR, drawdown, Sharpe ratio, annual returns), as the Sharadar licence requires.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "case_study" / "figures"
TOP10 = ["v17_di_do_bear8", "v18_di_do_b_bear15", "v20_di_do_b_pos6", "v21_di_do_b_slip20", "v20_mo_do_b_pos6",
         "v21_mo_do_a_basis", "v19b_di_do_b_winbear12", "v19b_di_do_c_winbear20", "v19b_mo_do_b_winbear12",
         "v21_di_fr_a_basis"]
RHYTHMS = ["mo_do", "di_fr", "di_do", "mo_mi"]
BEST = "v19b_di_do_b_winbear12"          # best variant of the research phase (Alpaca + EDGAR)
BEST_LONG = "v17_di_do_bear8"            # best of the 10 variants over 1999-2026 (Sharadar)
SHARADAR = "Data: Sharadar via Nasdaq Data Link"
C = {"alpaca": "#4C78A8", "sh_short": "#F58518", "sh_long": "#E45756", "book": "#54A24B", "spy": "#333333",
     "grey": "#999999"}

# Research path on Alpaca + EDGAR data, 2017-2026: one row per step, each adds one change to the step before
RESEARCH_PATH = [
    ("backtest_v1", "Book rules\n(all defaults)"),
    ("v3a_watchlist", "Buy from the watchlist,\nbook protections off"),
    ("v3b_alle_maerkte", "+ buy in every\nmarket state"),
    ("v4L_lang", "+ 20 % stop, no profit\ntarget, ride winners"),
    ("v6_ohne_nachkauf", "+ no pyramiding\n(new baseline)"),
    (BEST, "+ ranking and bear-\nmarket stop (best run)"),
]
# The same baseline on the four screening rhythms (noise band of the research phase)
BASELINE_RHYTHMS = ["v9_basis", "v10_basis_tf", "v11_basis_di_do", "v11_basis_mo_mi"]
PHASES = [("1999", 1999, 1999, "dot-com boom (from March)"), ("2000–02", 2000, 2002, "dot-com bust"),
          ("2003–07", 2003, 2007, "bull market"), ("2008", 2008, 2008, "financial crisis"),
          ("2009–19", 2009, 2019, "long bull market"), ("2020–21", 2020, 2021, "COVID crash and rebound"),
          ("2022", 2022, 2022, "bear market"), ("2023–26", 2023, 2026, "bull market (to November)")]


def stats(runs: Path, name: str) -> dict | None:
    f = runs / f"{name}.stats.json"
    return json.loads(f.read_text()) if f.exists() else None


def summary(runs: Path, name: str) -> dict:
    return json.loads((runs / f"{name}.summary.json").read_text())


def cagr(runs: Path, name: str) -> float | None:
    s = stats(runs, name)
    return float(s["cagr_pct"]) if s else None


def long_name(runs: Path, variant: str) -> str | None:
    hits = sorted(runs.glob(f"sh_l_[0-9][0-9]_{variant}.stats.json"))
    return hits[0].name[: -len(".stats.json")] if hits else None


def long_variants(runs: Path) -> list[str]:
    return sorted(p.name[: -len(".stats.json")] for p in runs.glob("sh_l_[0-9][0-9]_*.stats.json"))


def spy_cagr(runs: Path, name: str) -> float:
    return float(summary(runs, name)["spy"]["cagr_pct"])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _num(s: str) -> float:
    return float(s.replace("−", "-").replace("+", "").replace("%", "").replace(",", ".").strip())


def annual_returns(runs: Path, name: str) -> pd.DataFrame:
    """Annual returns of a run and of SPY in %, read from the table in the run report (first year from the start)."""
    rows = {}
    for line in (runs / f"{name}.report.md").read_text().splitlines():
        m = re.match(r"\|\s*(\d{4})\s*\|\s*([^|]+)\|\s*([^|]+)\|", line)
        if m:
            try:
                rows[int(m.group(1))] = (_num(m.group(2)), _num(m.group(3)))
            except ValueError:
                continue
    return pd.DataFrame.from_dict(rows, orient="index", columns=["strategy", "spy"]).sort_index()


def phase_return(years: pd.Series, a: int, b: int) -> float:
    """Compounded return in % over the calendar years a..b."""
    return (np.prod(1 + years.loc[a:b] / 100) - 1) * 100


def fig_research_path(runs: Path) -> list[dict]:
    rows = [{"run": n, "label": lab, "cagr": cagr(runs, n), "dd": float(summary(runs, n)["strategy"]["max_dd_pct"]),
             "spy": spy_cagr(runs, n), "invested": summary(runs, n).get("invested_avg_pct")} for n, lab in RESEARCH_PATH]
    noise = [cagr(runs, n) for n in BASELINE_RHYTHMS]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(rows))
    ax.bar(x, [r["cagr"] for r in rows], color=C["alpaca"], width=0.6)
    for i, r in enumerate(rows):
        ax.text(i, r["cagr"] + 0.4, f"{r['cagr']:.1f} %", ha="center", fontsize=8)
    ax.axhline(rows[0]["spy"], color=C["spy"], ls="--", lw=1)
    ax.text(-0.4, rows[0]["spy"] + 0.4, f"S&P 500: {rows[0]['spy']:.1f} %", ha="left", fontsize=8)
    i = [n for n, _ in RESEARCH_PATH].index("v6_ohne_nachkauf")
    ax.errorbar(i + 0.38, mean(noise), yerr=[[mean(noise) - min(noise)], [max(noise) - mean(noise)]], fmt="o",
                color=C["sh_long"], capsize=4, ms=4)
    ax.text(i + 0.38, max(noise) + 0.6, "same rules on\n4 screening weekdays", fontsize=7, color=C["sh_long"],
            ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8)
    ax.set_ylabel("CAGR 2017–2025/26 (%)")
    ax.set_title("Research phase on Alpaca + SEC EDGAR data: from the book rules to the best variant")
    ax.text(0, -0.2, "Alpaca prices from 2016 (only stocks listed today) and SEC EDGAR fundamentals", fontsize=7,
            transform=ax.transAxes, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "research_path.png", dpi=150)
    plt.close(fig)
    return rows + [{"run": "baseline, 4 weekdays", "min": min(noise), "max": max(noise), "mean": mean(noise)}]


def fig_overfitting(runs: Path) -> dict:
    rows = []
    for v in TOP10:
        ln = long_name(runs, v)
        rows.append((v, cagr(runs, v), cagr(runs, f"sh_k2_{v}"), cagr(runs, ln) if ln else None))
    book_short = mean([cagr(runs, f"sh_k_buch2_{r}") for r in RHYTHMS])
    book_long = mean([cagr(runs, f"sh_l_buch2_{r}") for r in RHYTHMS])
    spy_s, spy_l = spy_cagr(runs, f"sh_k2_{TOP10[0]}"), spy_cagr(runs, long_name(runs, TOP10[0]))

    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = range(len(rows))
    w = 0.27
    ax.bar([i - w for i in x], [r[1] for r in rows], w, label="Research data 2017–2025 (Alpaca + SEC EDGAR)",
           color=C["alpaca"])
    ax.bar(list(x), [r[2] for r in rows], w, label="Survivorship-free data 2017–2025", color=C["sh_short"])
    ax.bar([i + w for i in x], [r[3] or 0 for r in rows], w, label="Survivorship-free data 1999–2026",
           color=C["sh_long"])
    ax.axhline(spy_s, color=C["spy"], ls="--", lw=1)
    ax.text(-0.45, spy_s + 0.4, f"S&P 500 2017–25: {spy_s:.1f} %", ha="left", fontsize=8)
    ax.axhline(spy_l, color=C["spy"], ls=":", lw=1)
    ax.text(-0.45, spy_l + 0.4, f"S&P 500 1999–2026: {spy_l:.1f} %", ha="left", fontsize=8)
    for i, r in enumerate(rows):
        if r[3] is None:
            ax.text(i + w, 0.3, "n/a", ha="center", fontsize=7, rotation=90)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(list(x))
    ax.set_xticklabels([r[0] for r in rows], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Annualised return (CAGR, %)")
    ax.set_title("The 10 best rule variants: optimised on 2017–2025, re-tested on clean data and a full cycle")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    fig.text(0.99, 0.01, f"Survivorship-free results: {SHARADAR}", ha="right", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "overfitting.png", dpi=150)
    plt.close(fig)
    return {"variants_alpaca": mean([r[1] for r in rows]), "variants_short": mean([r[2] for r in rows]),
            "variants_long": mean([r[3] for r in rows]), "book_short": book_short, "book_long": book_long,
            "spy_short": spy_s, "spy_long": spy_l,
            "table": [{"variant": r[0], "alpaca": r[1], "sharadar_2017_2025": r[2], "sharadar_1999_2026": r[3]}
                      for r in rows]}


def fig_years_same_period(runs: Path) -> list[dict]:
    """Best research variant year by year on both data sources (same rules, same period)."""
    a = annual_returns(runs, BEST)
    s = annual_returns(runs, f"sh_k2_{BEST}")
    years = [y for y in a.index if y in s.index]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(years))
    w = 0.27
    ax.bar(x - w, a.loc[years, "strategy"], w, color=C["alpaca"], label="Alpaca + SEC EDGAR")
    ax.bar(x, s.loc[years, "strategy"], w, color=C["sh_short"], label="Sharadar (survivorship-free)")
    ax.bar(x + w, a.loc[years, "spy"], w, color=C["spy"], label="S&P 500")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    labels = {years[0]: f"{years[0]}\n(from March)", years[-1]: f"{years[-1]}\n(to October)"}
    ax.set_xticklabels([labels.get(y, str(y)) for y in years], fontsize=8)
    ax.set_ylabel("Annual return (%)")
    ax.set_title(f"Same rules, same period, two data sources: the best research variant ({BEST})")
    ax.legend(fontsize=8)
    fig.text(0.99, 0.01, f"Sharadar results: {SHARADAR}", ha="right", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "years_alpaca_vs_sharadar.png", dpi=150)
    plt.close(fig)
    return [{"year": int(y), "alpaca": float(a.loc[y, "strategy"]), "sharadar": float(s.loc[y, "strategy"]),
             "spy": float(a.loc[y, "spy"])} for y in years]


def fig_ladder(runs: Path) -> None:
    steps = [("Original\n(Alpaca, EDGAR)", BEST), ("1: Sharadar\nprices", "sh_d1_v19b_di_do_b"),
             ("2: + market\ntiming data", "sh_d2_v19b_di_do_b"),
             ("3: + fundamentals\n(SF1 vs EDGAR)", "sh_d3_v19b_di_do_b"),
             ("4: + full listed\nuniverse", "sh_d4_v19b_di_do_b"), ("5: + delisted\nstocks", f"sh_k_{BEST}")]
    vals = [cagr(runs, n) for _, n in steps]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [C["alpaca"]] + [C["grey"]] * 2 + [C["sh_long"]] + [C["grey"]] * 2
    ax.bar(range(len(vals)), vals, color=colors)
    for i, v in enumerate(vals):
        d = "" if i == 0 else f"\n({v - vals[i - 1]:+.1f})"
        ax.text(i, v + 0.3, f"{v:.1f} %{d}", ha="center", fontsize=8)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([s for s, _ in steps], fontsize=8)
    ax.set_ylabel("CAGR 2017–2025 (%)")
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title("Diagnosis ladder: change one data component at a time")
    fig.text(0.99, 0.01, f"Steps 1–5: {SHARADAR}", ha="right", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "diagnosis_ladder.png", dpi=150)
    plt.close(fig)


def long_run_table(runs: Path) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Annual returns 1999-2026 of the 10 variants and of the book rules (4 rhythms), and of SPY."""
    variants = long_variants(runs)
    book = [f"sh_l_buch2_{r}" for r in RHYTHMS if (runs / f"sh_l_buch2_{r}.report.md").exists()]
    cols = {n: annual_returns(runs, n)["strategy"] for n in variants + book}
    spy = annual_returns(runs, variants[0])["spy"]
    return pd.DataFrame(cols), spy, variants, book


def fig_equity_long(runs: Path) -> dict:
    yr, spy, variants, book = long_run_table(runs)
    best = long_name(runs, BEST_LONG)
    start = 100_000.0

    def value(r: pd.Series) -> pd.Series:
        v = start * np.cumprod(1 + r / 100)
        return pd.concat([pd.Series({yr.index[0] - 1: start}), v])   # value at the start of the first year

    curves = {"S&P 500": value(spy), f"Best variant ({BEST_LONG})": value(yr[best]),
              f"{len(variants)} variants, mean": pd.concat([value(yr[n]) for n in variants], axis=1).mean(axis=1),
              "Book rules, mean of 4 weekdays": pd.concat([value(yr[n]) for n in book], axis=1).mean(axis=1)}
    colors = [C["spy"], C["sh_long"], C["sh_short"], C["book"]]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for (lab, c), col in zip(curves.items(), colors):
        ax.plot(c.index + 1, c.values, label=lab, color=col, lw=2 if lab == "S&P 500" else 1.6)
    for a, b in [(2000, 2002), (2008, 2008), (2022, 2022)]:
        ax.axvspan(a, b + 1, color="#dddddd", alpha=0.6, lw=0)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([50_000, 100_000, 200_000, 400_000, 800_000])
    ax.set_ylabel("Portfolio value (USD, log scale)")
    ax.set_title("Portfolio value 1999–2026, starting with USD 100,000 (year-end values; grey: bear markets)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(yr.index[0], yr.index[-1] + 1)
    fig.text(0.99, 0.01, SHARADAR, ha="right", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "portfolio_value_1999_2026.png", dpi=150)
    plt.close(fig)
    return {k: float(v.iloc[-1]) for k, v in curves.items()}


def fig_phases(runs: Path) -> list[dict]:
    yr, spy, variants, book = long_run_table(runs)
    rows = []
    for lab, a, b, desc in PHASES:
        v = [phase_return(yr[n], a, b) for n in variants]
        rows.append({"phase": lab, "description": desc, "variants_mean": mean(v), "variants_min": min(v),
                     "variants_max": max(v), "variants_beating_spy": sum(x > phase_return(spy, a, b) for x in v),
                     "n_variants": len(v), "best_variant": phase_return(yr[long_name(runs, BEST_LONG)], a, b),
                     "book_mean": mean([phase_return(yr[n], a, b) for n in book]), "spy": phase_return(spy, a, b)})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(df))
    w = 0.27
    ax.bar(x - w, df.variants_mean, w, color=C["sh_long"], label=f"{len(variants)} variants, mean (bar) and range")
    ax.errorbar(x - w, df.variants_mean, yerr=[df.variants_mean - df.variants_min, df.variants_max - df.variants_mean],
                fmt="none", color="black", capsize=3, lw=0.8)
    ax.bar(x, df.book_mean, w, color=C["book"], label="Book rules, mean of 4 weekdays")
    ax.bar(x + w, df.spy, w, color=C["spy"], label="S&P 500")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}\n{d}" for p, d in zip(df.phase, df.description)], fontsize=7)
    ax.set_ylabel("Total return in the phase (%)")
    ax.set_title("Returns by market phase, 1999–2026 (survivorship-free data)")
    ax.legend(fontsize=8, loc="upper left")
    fig.text(0.99, 0.01, SHARADAR, ha="right", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "market_phases.png", dpi=150)
    plt.close(fig)
    return rows


def watchlist_stages(runs: Path) -> pd.DataFrame:
    f = pd.read_parquet(runs / f"{BEST}.forward.analysis.parquet")
    f["ex63"] = f.ret_63 - f.spy_ret_63
    mf = f.must_failed.apply(lambda s: json.loads(s) if isinstance(s, str) else list(s))
    ca = mf.apply(lambda x: not any(r.startswith(("C-", "A-")) for r in x))
    ab = f.tier.isin(["A", "B"])
    stages = {
        "RS rating ≥ 80": f.rs_rating >= 80,
        "+ earnings tests\n(C, A)": (f.rs_rating >= 80) & ca,
        "Tier A/B\n(all rules + base)": ab,
        "Watchlist\n(near pivot/building)": ab & f.timing.isin(["near_pivot", "building"]),
        "Buy candidate\n(market confirmed)": f.buy_candidate,
        "Breakout day": f.breakout_today & ab,
    }
    rows = []
    for k, m in stages.items():
        g = f[m].dropna(subset=["ex63"])
        rows.append({"stage": k, "n": len(g), "mean": g.ex63.mean(), "median": g.ex63.median(),
                     "hit": 100 * (g.ex63 > 0).mean(), "big": 100 * (g.ret_126 >= 50).mean()})
    return pd.DataFrame(rows)


def fig_watchlist(runs: Path) -> pd.DataFrame:
    st = watchlist_stages(runs)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.bar(range(len(st)), st["mean"], color=C["alpaca"], label="mean")
    a1.plot(range(len(st)), st["median"], "o", color=C["sh_long"], label="median")
    a1.axhline(0, color="black", lw=0.6)
    a1.set_title("Excess return vs S&P 500, 63 trading days after the screen")
    a1.set_ylabel("percentage points")
    a2.bar(range(len(st)), st["hit"], color=C["book"])
    a2.axhline(50, color="black", lw=0.6, ls="--")
    a2.set_ylim(35, 55)
    a2.set_title("Share of stocks beating the S&P 500 (63 days)")
    a2.set_ylabel("%")
    for a in (a1, a2):
        a.set_xticks(range(len(st)))
        a.set_xticklabels([f"{s}\n(n={n:,})" for s, n in zip(st.stage, st.n)], fontsize=7, rotation=30, ha="right")
    a1.legend(fontsize=8)
    fig.suptitle("Does the CAN SLIM funnel pick better stocks? (2017–2025, Alpaca data, survivors only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "watchlist_funnel.png", dpi=150)
    plt.close(fig)
    return st


def fig_concentration(runs: Path) -> dict:
    t = pd.read_parquet(runs / f"{BEST}.trades.parquet")
    pnl = ((t.exit_price - t.avg_entry) * t.shares).sort_values(ascending=False).reset_index(drop=True)
    cum = pnl.cumsum() / pnl.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(range(1, len(cum) + 1), cum, color=C["alpaca"])
    ax.axhline(100, color="black", lw=0.6, ls="--")
    ax.axvline(10, color=C["sh_long"], lw=0.8, ls=":")
    ax.set_xlabel("Trades, sorted from best to worst")
    ax.set_ylabel("Cumulative share of total profit (%)")
    ax.set_title(f"Profit concentration: the 10 best of {len(pnl)} trades = {cum.iloc[9]:.0f} % of the total profit")
    fig.tight_layout()
    fig.savefig(OUT / "profit_concentration.png", dpi=150)
    plt.close(fig)
    return {"trades": len(pnl), "top10_share": cum.iloc[9], "hit": (t.return_pct > 0).mean() * 100}


def fig_market(runs: Path) -> dict:
    short = summary(runs, BEST)["market"]
    long_ = summary(runs, long_name(runs, BEST))["market"]
    keys = [("confirmed_uptrend", "Confirmed\nuptrend"), ("uptrend_under_pressure", "Uptrend under\npressure"),
            ("correction", "Correction")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.38
    ax.bar([i - w / 2 for i in range(3)], [short[k]["spy_ann_pct"] for k, _ in keys], w, color=C["alpaca"],
           label="2017–2025 (Alpaca)")
    ax.bar([i + w / 2 for i in range(3)], [long_[k]["spy_ann_pct"] for k, _ in keys], w, color=C["sh_long"],
           label="1999–2026 (Sharadar)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab for _, lab in keys])
    ax.set_ylabel("S&P 500 return p.a. in this state (%)")
    ax.set_title("Market direction signal (M): strong in 2017–2025, no edge over 27 years")
    ax.legend(fontsize=8)
    fig.text(0.99, 0.01, f"1999–2026: {SHARADAR}", ha="right", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "market_signal.png", dpi=150)
    plt.close(fig)
    return {"2017_2025": short, "1999_2026": long_}


def long_run_summary(runs: Path) -> list[dict]:
    rows = []
    _, _, variants, book = long_run_table(runs)
    for n in variants + book:
        s = summary(runs, n)
        rows.append({"run": n, "cagr": s["strategy"]["cagr_pct"], "max_dd": s["strategy"]["max_dd_pct"],
                     "sharpe": s["strategy"]["sharpe"], "invested": s.get("invested_avg_pct"),
                     "periods": {k: {"cagr": v["cagr"], "spy_cagr": v["spy_cagr"]}
                                 for k, v in s["benchmark"]["periods"].items()}})
    s = summary(runs, variants[0])
    rows.append({"run": "SPY", "cagr": s["spy"]["cagr_pct"], "max_dd": s["spy"]["max_dd_pct"],
                 "sharpe": s["spy"]["sharpe"]})
    return rows


def main(results: str) -> None:
    runs = Path(results) / "runs"
    OUT.mkdir(parents=True, exist_ok=True)
    summary_out = {"research_path": fig_research_path(runs), "overfitting": fig_overfitting(runs),
                   "years_same_period": fig_years_same_period(runs)}
    fig_ladder(runs)
    summary_out["long_runs"] = long_run_summary(runs)
    summary_out["portfolio_value_end"] = fig_equity_long(runs)
    summary_out["phases"] = fig_phases(runs)
    summary_out["watchlist"] = fig_watchlist(runs).round(2).to_dict(orient="records")
    summary_out["concentration"] = fig_concentration(runs)
    summary_out["market_signal"] = fig_market(runs)
    (OUT / "numbers.json").write_text(json.dumps(summary_out, indent=1, default=float))
    print(json.dumps({k: summary_out[k] for k in ("overfitting", "portfolio_value_end")}, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "canslim-results"))

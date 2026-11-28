"""Erzeugt die Grafiken der Fallstudie (docs/case_study/figures/) aus den veröffentlichten Ergebnissen.

Aufruf: pip install -e ".[casestudy]"; python tools/case_study.py /pfad/zu/slimshady-results

Nutzt nur Dateien aus `slimshady-results/runs/`: für Alpaca/EDGAR-Läufe auch Trades und Watchlist-Folge-Renditen,
für Sharadar-Läufe ausschließlich aggregierte Kennzahlen (stats.json, summary.json) – Sharadar-Lizenz.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "case_study" / "figures"
TOP10 = ["v17_di_do_bear8", "v18_di_do_b_bear15", "v20_di_do_b_pos6", "v21_di_do_b_slip20", "v20_mo_do_b_pos6",
         "v21_mo_do_a_basis", "v19b_di_do_b_winbear12", "v19b_di_do_c_winbear20", "v19b_mo_do_b_winbear12",
         "v21_di_fr_a_basis"]
RHYTHMS = ["mo_do", "di_fr", "di_do", "mo_mi"]
BEST = "v19b_di_do_b_winbear12"
C = {"alpaca": "#4C78A8", "sh_short": "#F58518", "sh_long": "#E45756", "book": "#54A24B", "spy": "#333333"}


def stats(runs: Path, name: str) -> dict | None:
    f = runs / f"{name}.stats.json"
    return json.loads(f.read_text()) if f.exists() else None


def cagr(runs: Path, name: str) -> float | None:
    s = stats(runs, name)
    return s["cagr_pct"] if s else None


def long_name(runs: Path, variant: str) -> str | None:
    hits = sorted(runs.glob(f"sh_l_[0-9][0-9]_{variant}.stats.json"))
    return hits[0].name[: -len(".stats.json")] if hits else None


def spy_cagr(runs: Path, name: str) -> float:
    return json.loads((runs / f"{name}.summary.json").read_text())["spy"]["cagr_pct"]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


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
    ax.bar([i - w for i in x], [r[1] for r in rows], w, label="Research data 2017–2025 (Alpaca + SEC EDGAR)", color=C["alpaca"])
    ax.bar(list(x), [r[2] for r in rows], w, label="Survivorship-free data 2017–2025", color=C["sh_short"])
    ax.bar([i + w for i in x], [r[3] or 0 for r in rows], w, label="Survivorship-free data 1999–2026", color=C["sh_long"])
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
    fig.tight_layout()
    fig.savefig(OUT / "overfitting.png", dpi=150)
    plt.close(fig)
    return {"variants_alpaca": mean([r[1] for r in rows]), "variants_short": mean([r[2] for r in rows]),
            "variants_long": mean([r[3] for r in rows]), "book_short": book_short, "book_long": book_long,
            "spy_short": spy_s, "spy_long": spy_l}


def fig_ladder(runs: Path) -> None:
    steps = [("Original\n(Alpaca, EDGAR)", BEST), ("1: Sharadar\nprices", "sh_d1_v19b_di_do_b"),
             ("2: + market\ntiming data", "sh_d2_v19b_di_do_b"), ("3: + fundamentals\n(SF1 vs EDGAR)", "sh_d3_v19b_di_do_b"),
             ("4: + full listed\nuniverse", "sh_d4_v19b_di_do_b"), ("5: + delisted\nstocks", f"sh_k_{BEST}")]
    vals = [cagr(runs, n) for _, n in steps]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [C["alpaca"]] + ["#999999"] * 2 + [C["sh_long"]] + ["#999999"] * 2
    ax.bar(range(len(vals)), vals, color=colors)
    for i, v in enumerate(vals):
        d = "" if i == 0 else f"\n({v - vals[i - 1]:+.1f})"
        ax.text(i, v + 0.3, f"{v:.1f} %{d}", ha="center", fontsize=8)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([s for s, _ in steps], fontsize=8)
    ax.set_ylabel("CAGR 2017–2025 (%)")
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title("Diagnosis ladder: change one data component at a time")
    fig.tight_layout()
    fig.savefig(OUT / "diagnosis_ladder.png", dpi=150)
    plt.close(fig)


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


def fig_market(runs: Path) -> None:
    short = json.loads((runs / f"{BEST}.summary.json").read_text())["market"]
    long_ = json.loads((runs / f"{long_name(runs, BEST)}.summary.json").read_text())["market"]
    keys = [("confirmed_uptrend", "Confirmed\nuptrend"), ("uptrend_under_pressure", "Uptrend under\npressure"),
            ("correction", "Correction")]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.38
    ax.bar([i - w / 2 for i in range(3)], [short[k]["spy_ann_pct"] for k, _ in keys], w, color=C["alpaca"],
           label="2017–2025")
    ax.bar([i + w / 2 for i in range(3)], [long_[k]["spy_ann_pct"] for k, _ in keys], w, color=C["sh_long"],
           label="1999–2026")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels([l for _, l in keys])
    ax.set_ylabel("S&P 500 return p.a. in this state (%)")
    ax.set_title("Market direction signal (M): strong in 2017–2025, no edge over 27 years")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "market_signal.png", dpi=150)
    plt.close(fig)


def main(results: str) -> None:
    runs = Path(results) / "runs"
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"overfitting": fig_overfitting(runs)}
    fig_ladder(runs)
    summary["watchlist"] = fig_watchlist(runs).round(2).to_dict(orient="records")
    summary["concentration"] = fig_concentration(runs)
    fig_market(runs)
    (OUT / "numbers.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "slimshady-results"))

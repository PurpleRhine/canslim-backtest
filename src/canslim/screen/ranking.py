"""Stufe 5 – Ranking auf zwei Achsen.

Qualität (Tier):
    A  = alle MUST-Regeln erfüllt und >= 70 % der verfügbaren SHOULD-Regeln
    B  = alle MUST-Regeln erfüllt
    C  = genau eine MUST-Regel verfehlt ODER MUST-Werte fehlen ODER eine AVOID-Regel greift
         (Beobachtungsliste)
    -  = sonst
Timing (aus bases.timing_state): near_pivot | building | extended | broken | deep_in_base | no_base

Kaufkandidat = Tier A/B UND timing == near_pivot UND Markt == confirmed_uptrend (BUY-01, M-06).
Fehlende Daten (None): Bei SHOULD-Regeln zählen sie weder als erfüllt noch als verfehlt. Bei
MUST-Regeln deckeln sie das Tier auf C, solange allow_missing_must nicht gesetzt ist (nur für
Demo-Läufe ohne Fundamentaldaten gedacht) – eine nicht geprüfte MUST-Regel ist nicht erfüllt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Regel-IDs siehe docs/CANSLIM_Regelwerk.md
MUST_RULES = ["U-universe", "C-02", "A-01", "A-05", "L-01", "B-02", "B-01", "G-05"]
SHOULD_RULES = ["C-02+", "C-03", "C-06", "C-07", "A-02", "L-01bull", "L-05_rs_line_high",
                "N-02_near_high", "B-handle_upper_half", "B-handle_depth", "B-handle_above_10w",
                "B-08_depth", "B-09_not_v", "B-05_tight", "B-06_dry_up", "G-02"]
# I-02 (Sponsorship) kommt dazu, sobald es berechnet wird.
WARNING_RULES = ["C-11_decel_warning"]
# AVOID: trifft die Regel zu (True), höchstens Tier C – z. B. "nie etwas aus den Bottom-Gruppen besitzen" (G-02)
AVOID_RULES = ["G-02_bottom"]


@dataclass
class RankResult:
    tier: str
    must_failed: list[str] = field(default_factory=list)
    must_missing: list[str] = field(default_factory=list)
    should_passed: list[str] = field(default_factory=list)
    should_failed: list[str] = field(default_factory=list)
    should_missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    incomplete: bool = False  # MUST-Werte fehlen -> Tier gedeckelt
    score: float = 0.0  # nur zur Sortierung innerhalb eines Tiers


def rank(checks: dict[str, bool | None], should_share_for_a: float = 0.7,
         allow_missing_must: bool = False) -> RankResult:
    r = RankResult(tier="-")
    for k in MUST_RULES:
        v = checks.get(k)
        (r.must_missing if v is None else r.must_failed if v is False else []).append(k)
    for k in SHOULD_RULES:
        v = checks.get(k)
        (r.should_missing if v is None else r.should_passed if v else r.should_failed).append(k)
    r.warnings = [k for k in WARNING_RULES if checks.get(k)]
    avoid = [k for k in AVOID_RULES if checks.get(k)]
    avail = len(r.should_passed) + len(r.should_failed)
    share = len(r.should_passed) / avail if avail else 0.0
    r.incomplete = bool(r.must_missing) and not allow_missing_must
    if not r.must_failed and r.incomplete:
        r.tier = "C"
    elif not r.must_failed:
        r.tier = "A" if share >= should_share_for_a and not r.warnings else "B"
    elif len(r.must_failed) == 1:
        r.tier = "C"
    if avoid and r.tier in ("A", "B"):
        r.tier = "C"
    r.warnings += avoid
    r.score = round(share * 100 - 25 * len(r.must_failed) - 10 * len(r.warnings), 1)
    return r


def is_buy_candidate(tier: str, timing: str, market_state: str) -> bool:
    return tier in ("A", "B") and timing == "near_pivot" and market_state == "confirmed_uptrend"

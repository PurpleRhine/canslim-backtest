"""Stufe 6 – Claude prüft nur die Endkandidaten (qualitativ). NIE im Backtest verwenden
(das Modell kennt den späteren Kursverlauf -> Lookahead-Bias).

Aufgaben:
    N-01   Gibt es ein neues Produkt / neues Management / neue Branchenbedingungen?
    C-04   Enthält das letzte Quartal Einmaleffekte? Bereinigtes EPS-Wachstum?
    G-05   Wer sind die wichtigsten Wettbewerber (für die Gruppenbestätigung)?

Prinzip: Claude extrahiert aus DOKUMENTEN, die der Code vorher geholt hat (10-Q/10-K/8-K, News),
und antwortet als JSON. Kosten sparen: Batch API (50 % Rabatt) + Prompt Caching für den Regeltext.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from canslim.config import P, load_secrets

SYSTEM_PROMPT = """Du bist ein Analyse-Assistent für ein regelbasiertes CAN-SLIM-System (William O'Neil).
Du bewertest ausschließlich anhand der mitgelieferten Dokumente. Wenn eine Information nicht in den
Dokumenten steht, antworte mit null und sage das in "evidence". Erfinde keine Zahlen.

Antworte NUR mit einem JSON-Objekt in genau diesem Schema:
{
  "symbol": str,
  "n_new_factor": {"present": bool|null, "type": "product"|"management"|"industry"|null, "evidence": str},
  "one_time_items": {"present": bool|null, "description": str, "adjusted_eps_yoy_pct": number|null},
  "competitors": [str],
  "red_flags": [str],
  "summary_de": str
}"""


@dataclass
class Candidate:
    symbol: str
    company: str
    documents: str          # bereits gekürzte Auszüge (z. B. MD&A + Ergebnis-Tabelle des letzten 10-Q)
    metrics: dict


def _user_prompt(c: Candidate) -> str:
    return (f"Aktie: {c.symbol} ({c.company})\nBerechnete Kennzahlen (vom Code): {json.dumps(c.metrics, default=str)}\n\n"
            f"--- DOKUMENTE ---\n{c.documents[:120_000]}")


def _params(c: Candidate, model: str) -> dict:
    return {
        "model": model,
        "max_tokens": 1200,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": _user_prompt(c)}],
    }


def _parse(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1]) if start >= 0 else {"error": "kein JSON", "raw": text}


def review_candidates(cands: list[Candidate], strong: bool = False, poll_s: int = 30,
                      timeout_s: int = 3 * 3600) -> dict[str, dict]:
    """Schickt alle Kandidaten als einen Batch. Gibt {symbol: ergebnis} zurück."""
    cfg = P("implementation", "llm", default={})
    secrets = load_secrets()
    if not cfg.get("enabled") or not secrets.has_anthropic:
        return {c.symbol: {"skipped": "LLM deaktiviert oder kein ANTHROPIC_API_KEY"} for c in cands}

    import anthropic

    client = anthropic.Anthropic(api_key=secrets.anthropic_key)
    model = cfg.get("strong_model") if strong else cfg.get("cheap_model")
    cands = cands[: cfg.get("max_candidates_per_run", 25)]

    if not cfg.get("use_batch_api", True):
        out = {}
        for c in cands:
            msg = client.messages.create(**_params(c, model))
            out[c.symbol] = _parse("".join(b.text for b in msg.content if b.type == "text"))
        return out

    batch = client.messages.batches.create(
        requests=[{"custom_id": c.symbol, "params": _params(c, model)} for c in cands])
    t0 = time.time()
    while client.messages.batches.retrieve(batch.id).processing_status != "ended":
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Batch {batch.id} nicht fertig")
        time.sleep(poll_s)
    out = {}
    for entry in client.messages.batches.results(batch.id):
        if entry.result.type == "succeeded":
            text = "".join(b.text for b in entry.result.message.content if b.type == "text")
            out[entry.custom_id] = _parse(text)
        else:
            out[entry.custom_id] = {"error": entry.result.type}
    return out

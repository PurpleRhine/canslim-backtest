"""Stufe 6 – Claude prüft nur die Endkandidaten (qualitativ). NIE im Backtest verwenden
(das Modell kennt den späteren Kursverlauf -> Lookahead-Bias).

Aufgaben:
    N-01   Gibt es ein neues Produkt / neues Management / neue Branchenbedingungen?
    C-04   Enthält das letzte Quartal Einmaleffekte? Bereinigtes EPS-Wachstum?
    G-05   Wer sind die wichtigsten Wettbewerber (für die Gruppenbestätigung)?

Prinzip: Claude extrahiert aus DOKUMENTEN, die der Code vorher geholt hat (10-Q/10-K, llm/documents.py),
und antwortet als JSON (Structured Outputs: output_config.format). Das Ergebnis ist eine Zusatzinfo
für den Menschen; es ändert Tier und Kaufsignal nicht. Kosten sparen: Batch API (50 % Rabatt).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from canslim.config import P, load_secrets

SYSTEM_PROMPT = """Du bist ein Analyse-Assistent für ein regelbasiertes CAN-SLIM-System (William O'Neil).
Du bewertest ausschließlich anhand der mitgelieferten Dokumente (Auszüge aus dem letzten 10-Q bzw. 10-K).
Steht eine Information nicht in den Dokumenten, setze null und sage das in "evidence". Erfinde keine Zahlen.

- n_new_factor: neues Produkt, neue Dienstleistung, neues Management oder veränderte Branchenbedingungen,
  die das Gewinnwachstum treiben (O'Neil: das "N"). Belege mit einem kurzen Zitat oder einer Zahl.
- one_time_items: Einmaleffekte im letzten Quartal (Verkaufsgewinne, Steuereffekte, Abschreibungen ...).
  adjusted_eps_yoy_pct nur, wenn es sich aus den Dokumenten berechnen lässt.
- competitors: die wichtigsten Wettbewerber, wenn genannt (Ticker, falls bekannt).
- red_flags: z. B. Klumpenrisiko eines Kunden, Going-Concern, Restatement, stark fallende Margen.
- summary_de: höchstens drei Sätze auf Deutsch."""

def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "n_new_factor": {
            "type": "object",
            "properties": {
                "present": _nullable({"type": "boolean"}),
                "type": _nullable({"type": "string", "enum": ["product", "management", "industry"]}),
                "evidence": {"type": "string"},
            },
            "required": ["present", "type", "evidence"],
            "additionalProperties": False,
        },
        "one_time_items": {
            "type": "object",
            "properties": {
                "present": _nullable({"type": "boolean"}),
                "description": {"type": "string"},
                "adjusted_eps_yoy_pct": _nullable({"type": "number"}),
            },
            "required": ["present", "description", "adjusted_eps_yoy_pct"],
            "additionalProperties": False,
        },
        "competitors": {"type": "array", "items": {"type": "string"}},
        "red_flags": {"type": "array", "items": {"type": "string"}},
        "summary_de": {"type": "string"},
    },
    "required": ["n_new_factor", "one_time_items", "competitors", "red_flags", "summary_de"],
    "additionalProperties": False,
}


@dataclass
class Candidate:
    symbol: str
    company: str
    documents: str          # bereits gekürzte Auszüge (z. B. MD&A + Ergebnis-Tabelle des letzten 10-Q)
    metrics: dict


def _user_prompt(c: Candidate) -> str:
    return (f"Aktie: {c.symbol} ({c.company})\nBerechnete Kennzahlen (vom Code): {json.dumps(c.metrics, default=str)}\n\n"
            f"--- DOKUMENTE ---\n{c.documents}")


def _params(c: Candidate, model: str) -> dict:
    return {
        "model": model,
        # Die Modelle denken standardmäßig mit; das zählt gegen max_tokens -> genug Luft lassen.
        "max_tokens": 16000,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": _user_prompt(c)}],
        "output_config": {"format": {"type": "json_schema", "schema": REVIEW_SCHEMA}},
    }


def _parse(text: str) -> dict:
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        try:
            return json.loads(text[start: end + 1]) if start >= 0 else {"error": "kein JSON", "raw": text[:500]}
        except ValueError:
            return {"error": "kein gültiges JSON", "raw": text[:500]}


def _from_message(msg) -> dict:
    """Ergebnis aus einer Antwort; Ablehnung und abgeschnittene Antworten werden als Fehler markiert."""
    if msg.stop_reason == "refusal":
        return {"error": "refusal"}
    if msg.stop_reason == "max_tokens":
        return {"error": "max_tokens"}
    return _parse("".join(b.text for b in msg.content if b.type == "text"))


def usage_cost_usd(model: str, input_tokens: int, output_tokens: int, batch: bool) -> float | None:
    """Kosten nach implementation.llm.prices_usd_per_mtok ([Input, Output] je 1 Mio. Tokens); Batch = 50 %."""
    price = (P("implementation", "llm", "prices_usd_per_mtok", default={}) or {}).get(model)
    if not price:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6 * (0.5 if batch else 1.0)


def review_candidates(cands: list[Candidate], strong: bool = False, poll_s: int = 30,
                      timeout_s: int = 3 * 3600, client=None) -> tuple[dict[str, dict], dict]:
    """Schickt alle Kandidaten (als Batch oder einzeln). Rückgabe: ({symbol: ergebnis}, usage) mit
    usage = {model, batch, requests, input_tokens, output_tokens, cost_usd}."""
    cfg = P("implementation", "llm", default={})
    secrets = load_secrets()
    usage = {"model": None, "batch": bool(cfg.get("use_batch_api", True)), "requests": 0,
             "input_tokens": 0, "output_tokens": 0, "cost_usd": None}
    if client is None and (not cfg.get("enabled") or not secrets.has_anthropic):
        return {c.symbol: {"skipped": "LLM deaktiviert oder kein ANTHROPIC_API_KEY"} for c in cands}, usage
    if client is None:
        import anthropic

        client = anthropic.Anthropic(api_key=secrets.anthropic_key)
    model = cfg.get("strong_model") if strong else cfg.get("cheap_model")
    cands = cands[: cfg.get("max_candidates_per_run", 25)]
    usage["model"] = model

    def add_usage(msg) -> None:
        usage["requests"] += 1
        usage["input_tokens"] += (msg.usage.input_tokens + (msg.usage.cache_creation_input_tokens or 0)
                                  + (msg.usage.cache_read_input_tokens or 0))
        usage["output_tokens"] += msg.usage.output_tokens

    out: dict[str, dict] = {}
    if not usage["batch"]:
        for c in cands:
            try:
                msg = client.messages.create(**_params(c, model))
            except Exception as e:  # noqa: BLE001 – ein Kandidat darf scheitern, der Lauf nicht
                out[c.symbol] = {"error": type(e).__name__}
                continue
            add_usage(msg)
            out[c.symbol] = _from_message(msg)
    else:
        batch = client.messages.batches.create(
            requests=[{"custom_id": c.symbol, "params": _params(c, model)} for c in cands])
        t0 = time.time()
        while client.messages.batches.retrieve(batch.id).processing_status != "ended":
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"Batch {batch.id} nicht fertig")
            time.sleep(poll_s)
        for entry in client.messages.batches.results(batch.id):   # Reihenfolge beliebig -> custom_id
            if entry.result.type == "succeeded":
                add_usage(entry.result.message)
                out[entry.custom_id] = _from_message(entry.result.message)
            else:
                out[entry.custom_id] = {"error": entry.result.type}
    usage["cost_usd"] = usage_cost_usd(model, usage["input_tokens"], usage["output_tokens"], usage["batch"])
    return out, usage

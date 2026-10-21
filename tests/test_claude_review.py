"""Stufe 6: Dokumente aus 10-Q/10-K und Claude-Review – mit simulierter SEC und simuliertem Claude (keine echten Aufrufe)."""

import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from canslim.llm import claude_review as CR
from canslim.llm.documents import extract_sections, html_to_text, latest_report, report_excerpt

TOC = "<p>Item 1. Financial Statements 3</p><p>Item 2. Management's Discussion and Analysis 20</p><p>Item 3. Quantitative 30</p>"
BODY = ("<p>Item 1. Financial Statements</p><table><tr><td>Net income per share</td><td>&nbsp;</td><td>1.25</td></tr></table>"
        "<p>Notes ...</p><p>Item 2. Management&#8217;s Discussion and Analysis</p><p>Revenue grew 40% driven by our new "
        "AI accelerator.</p><script>var x=1;</script><p>Item 3. Quantitative and Qualitative Disclosures</p><p>Rates</p>")


def test_html_to_text_keeps_tables_and_drops_scripts():
    t = html_to_text(BODY)
    assert "Net income per share | 1.25" in t and "var x" not in t and "Management’s Discussion" in t


def test_extract_sections_skips_table_of_contents():
    text = html_to_text(TOC + BODY)
    out = extract_sections(text, "10-Q")
    assert "=== MD&A ===" in out and "new AI accelerator" in out
    assert "Rates" not in out                                   # endet vor Item 3
    assert "1.25" in out.split("=== MD&A ===")[0]               # Finanzteil mit EPS-Zeile
    assert extract_sections("kein Abschnitt hier", "10-K") == "kein Abschnitt hier"


SUB = {"name": "NVIDIA CORP", "filings": {"recent": {
    "form": ["8-K", "10-Q", "10-K", "10-Q", "4"],
    "filingDate": ["2026-08-28", "2026-08-27", "2026-03-01", "2025-11-20", "2026-09-01"],
    "accessionNumber": ["a", "0001045810-26-000123", "c", "d", "e"],
    "primaryDocument": ["x.htm", "nvda-20260727.htm", "k.htm", "q.htm", "f.xml"],
    "reportDate": ["", "2026-07-27", "2026-01-25", "2025-10-26", ""]}}}


def test_latest_report_is_point_in_time():
    assert latest_report(SUB)["document"] == "nvda-20260727.htm"
    assert latest_report(SUB, "2026-05-01")["form"] == "10-K"       # 10-Q vom August war noch nicht da
    assert latest_report(SUB, "2025-01-01") is None


def test_report_excerpt_builds_archive_url():
    urls = []

    class Client:
        def fetch(self, url):
            urls.append(url)
            return NS(json=lambda: SUB) if "submissions" in url else NS(text=TOC + BODY)

    text, rep = report_excerpt(Client(), 1045810)
    assert urls[1] == "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000123/nvda-20260727.htm"
    assert "new AI accelerator" in text and rep["company"] == "NVIDIA CORP"


REVIEW = {"n_new_factor": {"present": True, "type": "product", "evidence": "new AI accelerator"},
          "one_time_items": {"present": False, "description": "", "adjusted_eps_yoy_pct": None},
          "competitors": ["AMD"], "red_flags": [], "summary_de": "Neues Produkt treibt das Wachstum."}


def _msg(text, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="thinking", thinking=""), NS(type="text", text=text)],
              usage=NS(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0, cache_read_input_tokens=0))


class FakeClient:
    def __init__(self, replies):
        self.replies, self.sent = replies, []
        outer = self

        class Messages:
            def create(self, **params):
                outer.sent.append(params)
                return outer.replies[params["messages"][0]["content"].split()[1]]

            class batches:  # noqa: N801
                @staticmethod
                def create(requests):
                    outer.sent.extend(r["params"] for r in requests)
                    outer.batch = [r["custom_id"] for r in requests]
                    return NS(id="b1")

                @staticmethod
                def retrieve(_id):
                    return NS(processing_status="ended")

                @staticmethod
                def results(_id):
                    for s in reversed(outer.batch):                     # Reihenfolge beliebig
                        yield NS(custom_id=s, result=NS(type="succeeded", message=outer.replies[s]))

        self.messages = Messages()


CANDS = [CR.Candidate("NVDA", "NVIDIA", "Dokument", {"eps": 1}), CR.Candidate("XYZ", "X", "Dok", {}),
         CR.Candidate("ABC", "A", "Dok", {})]
REPLIES = {"NVDA": _msg(json.dumps(REVIEW)), "XYZ": _msg("", "refusal"), "ABC": _msg('{"n_new', "max_tokens")}


@pytest.mark.parametrize("batch", [False, True])
def test_review_results_usage_and_request_shape(monkeypatch, batch):
    monkeypatch.setitem(CR.P("implementation", "llm"), "use_batch_api", batch)
    client = FakeClient(REPLIES)
    out, usage = CR.review_candidates(CANDS, client=client)
    assert out["NVDA"]["n_new_factor"]["present"] is True and out["NVDA"]["competitors"] == ["AMD"]
    assert out["XYZ"] == {"error": "refusal"} and out["ABC"] == {"error": "max_tokens"}
    assert usage["requests"] == 3 and usage["input_tokens"] == 3000 and usage["batch"] is batch
    expected = (3000 * 0.10 + 600 * 0.50) / 1e6 * (0.5 if batch else 1)   # Haiku 5.5, Batch = 50 %
    assert usage["model"] == "claude-haiku-5-5" and usage["cost_usd"] == pytest.approx(expected)
    p = client.sent[0]
    assert p["max_tokens"] >= 16000 and p["output_config"]["format"]["type"] == "json_schema"
    assert "Dokument" in p["messages"][0]["content"]


def test_review_skipped_without_key_or_when_disabled():
    out, usage = CR.review_candidates(CANDS)                      # params: enabled false
    assert all("skipped" in v for v in out.values()) and usage["requests"] == 0


def test_full_screen_review_attaches_results_and_logs_cost(tmp_path, monkeypatch):
    from canslim.data import store
    from canslim.pipeline import runs

    monkeypatch.setenv("CANSLIM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("canslim.llm.documents.report_excerpt",
                        lambda client, cik, as_of, n: ("Text", {"form": "10-Q", "period": "2026-07-27",
                                                               "filed": "2026-08-27", "url": "u", "company": "NVIDIA"}))
    seen = []

    def fake_review(cands):
        seen.extend(c.symbol for c in cands)
        return {c.symbol: dict(REVIEW) for c in cands}, {"requests": len(cands), "input_tokens": 10,
                                                          "output_tokens": 5, "cost_usd": 0.01, "model": "m"}

    monkeypatch.setattr(CR, "review_candidates", fake_review)
    fund = NS(cik=lambda s: 1, client=None)
    res = pd.DataFrame({"symbol": ["NVDA", "OLD", "LOW"], "tier": ["A", "A", "C"],
                        "timing": ["near_pivot", "extended", "near_pivot"], "rs_rating": [95, 90, 80],
                        "fund_metrics": [{}, {}, {}], "group_name": ["Semis", None, None]})
    out = runs.review_final_candidates(res, fund, pd.Timestamp("2026-10-21").date())
    assert seen == ["NVDA"]                                       # nur Tier A/B nahe am Pivot
    assert out["NVDA"]["report"] == "10-Q 2026-07-27" and out["NVDA"]["n_new_factor"]["present"]
    assert store.load_llm_usage()[0]["cost_usd"] == 0.01

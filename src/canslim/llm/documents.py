"""Dokumente für das Claude-Review (Stufe 6): Auszüge aus dem letzten 10-Q bzw. 10-K einer Firma.

Ablauf: submissions-JSON der SEC (Liste der Einreichungen) -> jüngstes 10-Q/10-K mit filingDate <= Stichtag ->
Hauptdokument (HTML) laden -> in Text umwandeln -> Item 1/8 (Finanzteil, Anfang mit Gewinn- und
Verlustrechnung) und Item 2/7 (MD&A) ausschneiden. Nur für den Live-Lauf; der Backtest nutzt kein Claude.
"""

from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser

from canslim.data.edgar import SUBMISSIONS_URL

ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A")
# Abschnitte je Formular: (Finanzteil, MD&A, Ende der MD&A)
SECTIONS = {
    "10-Q": (r"item\s*1\.?\s*financial\s+statements", r"item\s*2\.?\s*management.{0,3}s\s+discussion",
             r"item\s*3\.?\s*quantitative"),
    "10-K": (r"item\s*8\.?\s*financial\s+statements", r"item\s*7\.?\s*management.{0,3}s\s+discussion",
             r"item\s*7a\.?\s*quantitative"),
}


class _Text(HTMLParser):
    """HTML -> Text; Tabellenzellen mit " | ", Zeilen und Absätze mit Zeilenumbruch."""

    BREAK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "ix:header"):
            self._skip += 1
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif tag in self.BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "ix:header"):
            self._skip = max(0, self._skip - 1)
        elif tag in self.BREAK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    text = unescape("".join(p.parts)).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?:[ \t]*\|[ \t]*)+", " | ", text)        # leere Tabellenzellen zusammenfassen
    text = re.sub(r"^ \| | \| $", "", text, flags=re.M)      # Trenner am Zeilenanfang/-ende
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def latest_report(submissions: dict, as_of: str | None = None) -> dict | None:
    """Jüngstes 10-Q/10-K (filingDate <= as_of, ISO-Datum) aus dem submissions-JSON der SEC."""
    r = submissions.get("filings", {}).get("recent", {})
    rows = zip(r.get("form", []), r.get("filingDate", []), r.get("accessionNumber", []),
               r.get("primaryDocument", []), r.get("reportDate", [None] * len(r.get("form", []))))
    best = None
    for form, filed, acc, doc, period in rows:
        if form in FORMS and doc and (as_of is None or filed <= as_of) and (best is None or filed > best["filed"]):
            best = {"form": form, "filed": filed, "accession": acc, "document": doc, "period": period}
    return best


def _longest(text: str, start_pat: str, end_pat: str | None) -> tuple[int, int] | None:
    """Abschnitt ab einer Überschrift: das Inhaltsverzeichnis nennt sie auch, deshalb gewinnt der Treffer
    mit dem längsten Text bis zur nächsten Überschrift."""
    best = None
    for m in re.finditer(start_pat, text, flags=re.I):
        end_m = re.search(end_pat, text[m.end():], flags=re.I) if end_pat else None
        end = m.end() + end_m.start() if end_m else len(text)
        if best is None or end - m.start() > best[1] - best[0]:
            best = (m.start(), end)
    return best


def extract_sections(text: str, form: str, max_chars: int = 60_000) -> str:
    """Finanzteil (Anfang, mit EPS-Tabelle) und MD&A; ohne erkennbare Abschnitte der Anfang des Dokuments."""
    fin_pat, mda_pat, end_pat = SECTIONS["10-K" if form.startswith("10-K") else "10-Q"]
    mda = _longest(text, mda_pat, end_pat)
    fin = _longest(text, fin_pat, mda_pat)
    parts = []
    if fin:
        parts.append("=== FINANZTEIL (Auszug) ===\n" + text[fin[0]:fin[1]][: max_chars // 4])
    if mda:
        parts.append("=== MD&A ===\n" + text[mda[0]:mda[1]])
    out = "\n\n".join(parts) if parts else text
    return out[:max_chars]


def report_excerpt(client, cik: int, as_of: str | None = None, max_chars: int = 60_000) -> tuple[str, dict] | None:
    """client: canslim.data.edgar.EdgarClient. Rückgabe: (Text, Metadaten des Berichts) oder None."""
    sub = client.fetch(SUBMISSIONS_URL.format(cik=cik)).json()
    rep = latest_report(sub, as_of)
    if rep is None:
        return None
    url = ARCHIVE_URL.format(cik=int(cik), acc=rep["accession"].replace("-", ""), doc=rep["document"])
    text = html_to_text(client.fetch(url).text)
    rep["url"] = url
    rep["company"] = sub.get("name")
    return extract_sections(text, rep["form"], max_chars), rep

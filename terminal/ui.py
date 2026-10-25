"""HTML-Bausteine und Zahlenformat (deutsch: 1.234,56; Minus als −) für das Terminal."""

from __future__ import annotations

import html
import math
from contextlib import contextmanager
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

MINUS = "−"
VIEWS = [("F1", "COCKPIT", "cockpit"), ("F2", "MARKT", "markt"), ("F3", "SCREENER", "screener"),
         ("F4", "AKTIE", "aktie"), ("F5", "JOURNAL", "journal"), ("F6", "SYSTEM", "system"),
         ("F7", "WATCHLIST", "watchlist")]
STATE_TEXT = {"confirmed_uptrend": ("BESTÄTIGTER AUFWÄRTSTREND", "st-up", "up"),
              "uptrend_under_pressure": ("AUFWÄRTSTREND UNTER DRUCK", "st-pr", "amb"),
              "correction": ("MARKT IN KORREKTUR", "st-co", "dn")}


# --------------------------------------------------------------------------- Zahlen
def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x, d: int = 2, sign: bool = False) -> str:
    if _bad(x):
        return "—"
    s = f"{abs(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if x < 0:
        return MINUS + s
    return ("+" + s) if sign and x > 0 else s


def pct(x, d: int = 1, sign: bool = True) -> str:
    return "—" if _bad(x) else f"{num(x, d, sign)} %"


def usd(x, d: int = 0, sign: bool = False) -> str:
    if _bad(x):
        return "—"
    body = num(abs(x), d)
    pre = MINUS if x < 0 else ("+" if sign and x > 0 else "")
    return f"{pre}${body}"


def cls(x, neutral: str = "mut") -> str:
    if _bad(x) or x == 0:
        return neutral
    return "up" if x > 0 else "dn"


def date_de(d, year: bool = False) -> str:
    if d is None or (hasattr(d, "year") is False) or str(d) == "NaT":
        return "—"
    return d.strftime("%d.%m.%Y" if year else "%d.%m.")


WEEKDAYS = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]


def dt_de(ts) -> str:
    """Zeitpunkt als „Di 20.10. 19:31“ (unabhängig von der Sprache des Servers)."""
    if ts is None or str(ts) == "NaT":
        return "—"
    return f"{WEEKDAYS[ts.weekday()]} {ts:%d.%m. %H:%M}"


def esc(x) -> str:
    return html.escape(str(x)) if x is not None else ""


# --------------------------------------------------------------------------- Seitenrahmen
def inject_css() -> None:
    css = (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def href(path: str) -> str:
    """Relativer Link zu einer Ansicht. Streamlit liefert die Startseite (Cockpit) immer unter „/“ aus."""
    return "./" if path == "cockpit" else path


def header(active: str, pills: list[tuple[str, str]]) -> None:
    keys = "".join(f'<a class="t-key{" on" if path == active else ""}" href="{href(path)}" target="_self"><b>{k}</b>{name}</a>'
                   for k, name, path in VIEWS)
    p = "".join(f'<span class="pill {c}">{esc(t)}</span>' for t, c in pills)
    st.html(f'<header class="t-header"><div class="t-logo">SLIMSHADY<span> ▸ CAN SLIM TERMINAL</span></div>'
            f'<nav class="t-nav" aria-label="Ansichten">{keys}</nav><div class="t-pills">{p}</div></header>')


def hotkeys_and_refresh(seconds: int = 300) -> None:
    """Tasten F1–F7 wechseln die Ansicht (verhindert Browser-Hilfe/Neuladen). Alle `seconds` Sekunden
    lädt die Seite neu – das Terminal liest dann frisch (Caches haben dieselbe TTL)."""
    paths = {k: ("" if p == "cockpit" else p) for k, _, p in VIEWS}
    js = f"""<script>
    const doc = window.parent.document, paths = {paths!r};
    if (!doc.__ssKeys) {{
      doc.__ssKeys = true;
      doc.addEventListener('keydown', (e) => {{
        if (paths[e.key] && !e.ctrlKey && !e.metaKey && !e.altKey) {{
          e.preventDefault();
          const base = window.parent.location.pathname.replace(/[^/]*$/, '');
          window.parent.location.href = base + paths[e.key];
        }}
      }}, true);
      setTimeout(() => window.parent.location.reload(), {seconds * 1000});
    }}
    </script>"""
    components.html(js, height=0)


def tape(state: str | None, items: list[tuple[str, str, str, str]]) -> None:
    text, bg, _ = STATE_TEXT.get(state, ("MARKTZUSTAND UNBEKANNT", "st-na", "mut"))
    dot = {"st-up": "#2FD08B", "st-pr": "#FFB020", "st-co": "#FF6B6F"}.get(bg, "#8B97A8")
    cells = "".join(f'<div><span class="mut">{esc(k)}</span><span>{esc(v)}</span><span class="{c}">{esc(d)}</span></div>'
                    for k, v, d, c in items)
    st.html(f'<div class="t-tape"><div class="t-state {bg}"><svg width="10" height="10" aria-hidden="true">'
            f'<circle cx="5" cy="5" r="5" fill="{dot}"></circle></svg><span>{text}</span></div>{cells}</div>')


@contextmanager
def panel(key: str, title: str, context: str = ""):
    """Panel als Streamlit-Container (für Charts/Widgets); Kopfzeile im Mockup-Stil."""
    with st.container(key=f"panel_{key}"):
        st.html(f'<div class="t-h">{esc(title)}<span>{esc(context)}</span></div>')
        yield


def html_panel(title: str, context: str, body: str) -> None:
    st.html(f'<section class="t-panel"><div class="t-h">{esc(title)}<span>{esc(context)}</span></div>{body}</section>')


def empty(msg: str) -> str:
    return f'<div class="t-empty">{esc(msg)}</div>'


def kpis(items: list[tuple[str, str, str, str, str]]) -> None:
    """(Label, Wert, Unterzeile, Klasse Unterzeile, Klasse Wert)."""
    cells = "".join(f'<div><div class="kpi-l">{esc(l)}</div><div class="kpi-v {vc}">{esc(v)}</div>'
                    f'<div class="kpi-s {sc}">{esc(s)}</div></div>' for l, v, s, sc, vc in items)
    st.html(f'<section class="t-kpis" aria-label="Kennzahlen">{cells}</section>')


def table(headers: list[str], rows: list[list[tuple[str, str] | str]], left: set[int] | None = None,
          center: set[int] | None = None, titles: dict[int, str] | None = None) -> str:
    """rows: Zellen als Text oder (HTML, Klasse). Texte werden escaped, HTML-Zellen nicht."""
    left, center, titles = left or set(), center or set(), titles or {}
    def th(i, h):
        c = "l" if i in left else "rc" if i in center else ""
        t = f' title="{esc(titles[i])}"' if i in titles else ""
        return f'<th class="{c}"{t}>{esc(h)}</th>'
    head = "".join(th(i, h) for i, h in enumerate(headers))
    body = []
    for r in rows:
        tds = []
        for i, cell in enumerate(r):
            content, c = (cell if isinstance(cell, tuple) else (esc(cell), ""))
            c = " ".join(x for x in (c, "l" if i in left else "rc" if i in center else "") if x)
            tds.append(f'<td class="{c}">{content}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="scroll"><table class="t-tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def sym_link(symbol: str, extra: str = "") -> tuple[str, str]:
    return f'<a class="sym" href="aktie?symbol={esc(symbol)}{extra}" target="_self">{esc(symbol)}</a>', ""


def bar_rows(rows: list[tuple[str, float, str, str, str, str]], three: bool = False) -> str:
    """(Name, Anteil 0..1, Farbe, Wert 1, Wert 2, Klasse Wert 2) -> Balkenliste."""
    out = []
    for name, share, color, v1, v2, c2 in rows:
        w = max(0.0, min(1.0, share)) * 100
        extra = "" if three else f'<span style="text-align:right" class="{c2}">{esc(v2)}</span>'
        out.append(f'<div class="bar-row{" three" if three else ""}"><span class="mut">{esc(name)}</span>'
                   f'<div class="bar-track"><div class="bar-fill" style="width:{w:.1f}%;background:{color}"></div></div>'
                   f'<span style="text-align:right">{esc(v1)}</span>{extra}</div>')
    return f'<div class="bars">{"".join(out)}</div>'


def kv(rows: list[tuple[str, str, str]]) -> str:
    return "".join(f'<div class="kv"><span>{esc(k)}</span><span class="{c}">{esc(v)}</span></div>' for k, v, c in rows)


def grade_badge(g: str) -> tuple[str, str]:
    color = {"A": "#2FD08B", "B": "#5DB4FF", "C": "#FFB020", "D": "#FF6B6F"}.get(g, "#8B97A8")
    return f'<span class="grade" style="color:{color};border:1px solid {color}">{esc(g)}</span>', ""


def check_mark(v) -> tuple[str, str]:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–", "mut"
    return ("✓", "ok") if bool(v) else ("✕", "no")


def rule_glyph(v) -> tuple[str, str]:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–", "rn"
    return ("●", "r1") if bool(v) else ("✕", "r0")


def footer(parts: list[str]) -> None:
    st.html('<footer class="t-footer">' + "".join(f"<span>{esc(p)}</span>" for p in parts) + "</footer>")

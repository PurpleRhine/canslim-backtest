"""Diagnose als eigenständige HTML-Seite (ohne Internet, druckbar als PDF): `data/runs/<name>.diagnose.html`.

Jede Grafik beantwortet eine Frage, darunter steht in Klartext, wie man sie liest und was die Zahlen sagen.
Die „Kernaussagen“ oben werden aus den Zahlen abgeleitet (feste Schwellen, keine Bewertung von außen).
"""

from __future__ import annotations

from html import escape

from canslim.backtest.diagnose import MARKET_LABELS, exit_label

CSS = """
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--ref:#a9a8a0;
--pos:#2a78d6;--neg:#e34948;--good:#006300;--bad:#d03b3b;--note:#f0efec}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;
--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--s1:#3987e5;--s2:#d95926;--ref:#6b6a64;--pos:#3987e5;--neg:#e66767;--good:#0ca30c;--bad:#e66767;--note:#242422}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 16px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 6px}h3{font-size:16px;margin:22px 0 6px}
.sub{color:var(--ink2);margin:0 0 18px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:16px 18px;margin:12px 0}
.q{font-weight:600}.how{color:var(--ink2);font-size:14px}
.note{background:var(--note);border-radius:8px;padding:10px 14px;font-size:14px;margin:10px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.tile .v{font-size:24px;font-weight:650}.tile .l{color:var(--ink2);font-size:13px}
.key li{margin:6px 0}
.bars{display:grid;grid-template-columns:minmax(120px,38%) 1fr 76px;gap:6px 10px;align-items:center;margin:8px 0}
.bars .lab{font-size:14px}.bars .lab small{display:block;color:var(--muted);font-size:12px}
.track{position:relative;height:18px}
.track .zero{position:absolute;top:-3px;bottom:-3px;width:1px;background:var(--axis)}
.bar{position:absolute;top:3px;height:12px;border-radius:0 4px 4px 0}
.bar.neg{border-radius:4px 0 0 4px}
.val{font-variant-numeric:tabular-nums;font-size:14px;text-align:right}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--ink2);margin:4px 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.grp{font-weight:600;font-size:13px;color:var(--ink2);grid-column:1/-1;margin-top:8px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--grid);text-align:right}th{color:var(--ink2);font-weight:600}
th:first-child,td:first-child{text-align:left}
.tw{overflow-x:auto}
details{margin:8px 0}summary{cursor:pointer;color:var(--ink2);font-size:14px}
svg text{fill:var(--muted);font-size:11px}
.up{color:var(--good)}.down{color:var(--bad)}
@media print{body{background:#fff}details{display:block}details>*{display:block}.card,.tile{break-inside:avoid}}
"""


def _p(x, d: int = 1, sign: bool = True) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "–"
    if x != x:
        return "–"
    return (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace(".", ",").replace("-", "−") + " %"


def _cls(x) -> str:
    return "" if x is None else ("up" if x > 0 else "down" if x < 0 else "")


def _bars(rows: list[tuple], legend: list[tuple[str, str]] | None = None) -> str:
    """rows: (label, sublabel, wert, farbe|None, tooltip[, signed]) oder ("__group__", titel). Farbe None = Vorzeichen.
    signed=False für Anteile (0–100 %, ohne Vorzeichen)."""
    vals = [r[2] for r in rows if r[0] != "__group__" and r[2] is not None]
    lo, hi = min(vals + [0]), max(vals + [0])
    span = (hi - lo) or 1
    zero = -lo / span * 100
    out = []
    if legend:
        out.append('<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{escape(t)}</span>'
                                                    for t, c in legend) + "</div>")
    out.append('<div class="bars">')
    for r in rows:
        if r[0] == "__group__":
            out.append(f'<div class="grp">{escape(r[1])}</div>')
            continue
        lab, sub, v, color, tip = r[:5]
        signed = r[5] if len(r) > 5 else True
        out.append(f'<div class="lab">{escape(lab)}' + (f"<small>{escape(sub)}</small>" if sub else "") + "</div>")
        bar = ""
        if v is not None:
            w = abs(v) / span * 100
            left = zero if v >= 0 else zero - w
            c = color or ("var(--pos)" if v >= 0 else "var(--neg)")
            bar = (f'<div class="bar{" neg" if v < 0 else ""}" style="left:{left:.2f}%;width:{max(w, .4):.2f}%;'
                   f'background:{c}"></div>')
        out.append(f'<div class="track" title="{escape(tip)}"><div class="zero" style="left:{zero:.2f}%"></div>{bar}</div>'
                   f'<div class="val">{_p(v) if signed else _p(v, 0, False)}</div>')
    out.append("</div>")
    return "".join(out)


def _table(headers: list[str], rows: list[list]) -> str:
    if not rows:
        return "<p class='how'>keine Daten</p>"
    h = "".join(f"<th>{escape(str(x))}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def _line(curve: list[list]) -> str:
    """Strategie vs. SPY, beide auf 100 indexiert; Hover je Woche über <title>."""
    pts = [(d, s, p) for d, s, p in curve if s is not None and p is not None]
    if len(pts) < 2:
        return ""
    W, H, L, R, T, B = 900, 260, 44, 10, 10, 26
    vals = [v for _, s, p in pts for v in (s, p)]
    lo, hi = min(vals), max(vals)
    lo, hi = lo - (hi - lo) * .05, hi + (hi - lo) * .05
    n = len(pts)

    def x(i):
        return L + i / (n - 1) * (W - L - R)

    def y(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)

    grid, step = [], 10 ** max(0, len(str(int(hi - lo))) - 1)
    g = (lo // step + 1) * step
    while g < hi:
        grid.append(f'<line x1="{L}" x2="{W - R}" y1="{y(g):.1f}" y2="{y(g):.1f}" stroke="var(--grid)"/>'
                    f'<text x="{L - 6}" y="{y(g) + 4:.1f}" text-anchor="end">{g:.0f}</text>')
        g += step
    years, last = [], None
    for i, (d, _, _) in enumerate(pts):
        if d[:4] != last:
            last = d[:4]
            years.append(f'<text x="{x(i):.1f}" y="{H - 8}" text-anchor="middle">{last}</text>')
    path = lambda k: "M" + " L".join(f"{x(i):.1f},{y(p[k]):.1f}" for i, p in enumerate(pts))  # noqa: E731
    hov = "".join(f'<rect x="{x(i) - (W - L - R) / n / 2:.1f}" y="{T}" width="{(W - L - R) / n + .5:.2f}" '
                  f'height="{H - T - B}" fill="transparent"><title>{d}: Strategie {s:.0f} · SPY {p:.0f}</title></rect>'
                  for i, (d, s, p) in enumerate(pts))
    return (f'<div class="legend"><span><i style="background:var(--s1)"></i>Strategie</span>'
            f'<span><i style="background:var(--ref)"></i>S&amp;P 500 (SPY)</span></div>'
            f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Strategie und SPY, Start = 100">'
            f'{"".join(grid)}{"".join(years)}'
            f'<path d="{path(2)}" fill="none" stroke="var(--ref)" stroke-width="2"/>'
            f'<path d="{path(1)}" fill="none" stroke="var(--s1)" stroke-width="2"/>{hov}</svg>')


# --------------------------------------------------------------------------- Kernaussagen
def _takeaways(d: dict) -> list[str]:
    out = []
    lists = {r["key"]: r for r in d["A"]["lists"].get("6 M", [])}
    w, rs = lists.get("watch", {}), lists.get("rs", {})
    if w.get("n"):
        diff = w["vs_spy"]
        verdict = ("besser als" if diff > 2 else "schlechter als" if diff < -2 else "etwa so gut wie")
        out.append(f"<b>Auswahl:</b> Wer jede Watchlist-Aktie einfach 6 Monate gehalten hätte, lag im Schnitt bei "
                   f"{_p(w['mean'])} – {verdict} der S&amp;P 500 im selben Zeitraum ({_p(diff)} Unterschied). "
                   f"{_p(w['beat'], 0, False)} der Aufnahmen schlugen den SPY.")
        if rs.get("n"):
            gap = w["mean"] - rs["mean"]
            out.append("<b>Mehrwert des Screenings:</b> " + (
                f"Die Watchlist war {_p(gap)} besser als einfach alle Aktien mit RS ≥ {d['rs_min']} – die "
                f"Filter (C, A, Basis) bringen also etwas." if gap > 2 else
                f"Die Watchlist war nicht klar besser als einfach alle Aktien mit RS ≥ {d['rs_min']} ({_p(gap)}). "
                f"Der Vorteil kommt vor allem aus der relativen Stärke, weniger aus den übrigen Filtern."))
    st = d["run"].get("strategy", {})
    if st.get("total_pct") is not None and w.get("n"):
        out.append(f"<b>Strategie mit allen Regeln:</b> insgesamt {_p(st['total_pct'])} "
                   f"(SPY {_p(d['run'].get('spy', {}).get('total_pct'))}). Der Abstand zwischen „Auswahl einfach halten“ "
                   f"und diesem Ergebnis entsteht beim Einstieg (wie oft und wann gekauft wird) und beim Ausstieg.")
    bym = {r["state"]: r for r in d["A"]["by_market"]}
    c, k = bym.get("confirmed_uptrend", {}), bym.get("correction", {})
    if c.get("n") and k.get("n"):
        out.append(f"<b>Marktfilter:</b> Aufnahmen im bestätigten Aufwärtstrend brachten im Schnitt {_p(c['mean'])}, "
                   f"in der Korrektur {_p(k['mean'])} (je 6 Monate). " + (
                       "Warten auf den Aufwärtstrend hat sich gelohnt." if c["mean"] - k["mean"] > 3 else
                       "Der Unterschied ist klein – der Marktfilter hat vor allem Käufe verhindert."))
    cv = {r["key"]: r for r in d["C"]}
    if cv.get("book", {}).get("total") and cv.get("now", {}).get("n"):
        b, n = cv["book"], cv["now"]
        out.append(f"<b>Einstieg:</b> Die Buchregel (Pivot-Durchbruch mit Volumen ≥ +{d['min_vol']} %) kam nur bei "
                   f"{_p(b['trig_pct'], 0, False)} der Watchlist-Aufnahmen. Wenn sie kam, brachte sie {_p(b.get('mean'))} in "
                   f"6 Monaten; „sofort kaufen“ brachte {_p(n.get('mean'))} – bei allen Aufnahmen.")
    by = sorted(d["B"]["by_reason"], key=lambda r: -r["n"])[:2]
    for r in by:
        if r.get("ret_6m") is None:
            continue
        verdict = ("die Aktien stiegen danach im Schnitt weiter – hier wurde eher zu früh verkauft" if r["ret_6m"] > 5 else
                   "der Verkauf hat im Schnitt weitere Verluste erspart" if r["ret_6m"] < -3 else
                   "danach ging es im Schnitt kaum weiter – der Verkauf hat wenig gekostet")
        out.append(f"<b>Ausstieg {escape(exit_label(r['reason']))}:</b> {r['n']} Verkäufe; 6 Monate später stand die Aktie im "
                   f"Schnitt bei {_p(r['ret_6m'])} gegenüber dem Verkaufskurs – {verdict}.")
    D = d["D"]
    if D.get("vol_n"):
        out.append(f"<b>Große Gewinner:</b> Von {D['n']} Watchlist-Aktien mit ≥ +{d['big_gain']} % hatten nur "
                   f"{D['vol_ok']} von {D['vol_n']} am ersten Tag über dem Pivot das Buch-Volumen "
                   f"(≥ +{d['min_vol']} %). Median: {_p(D['median_vol'])}.")
    return out


# --------------------------------------------------------------------------- Seite
def render_html(d: dict) -> str:
    run, big = d["run"], d["big_gain"]
    st, spy = run.get("strategy", {}), run.get("spy", {})
    corr = (run.get("market_share") or {}).get("correction")
    h = [f"<!doctype html><html lang='de'><head><meta charset='utf-8'><meta name='viewport' "
         f"content='width=device-width,initial-scale=1'><title>Diagnose {escape(d['name'])}</title><style>{CSS}</style>"
         f"</head><body><main>",
         f"<h1>Backtest-Diagnose: {escape(d['name'])}</h1>",
         f"<p class='sub'>{run.get('start', '?')} bis {run.get('end', '?')} · aus den gespeicherten Dateien berechnet, "
         f"keine Regel geändert · zum Speichern als PDF: Drucken → „Als PDF sichern“</p>"]

    h.append("<div class='tiles'>" + "".join(
        f"<div class='tile'><div class='v {c}'>{v}</div><div class='l'>{lbl}</div></div>" for v, lbl, c in [
            (_p(st.get("total_pct")), "Strategie gesamt", _cls(st.get("total_pct"))),
            (_p(spy.get("total_pct")), "S&amp;P 500 (SPY) gesamt", _cls(spy.get("total_pct"))),
            (_p(run.get("invested_avg_pct"), 0, False), "im Schnitt investiert", ""),
            (_p(corr, 0, False), "der Tage Markt in Korrektur", ""),
        ]) + "</div>")
    if run.get("curve"):
        h.append("<div class='card'><div class='q'>Wie lief die Strategie gegen den S&amp;P 500? (Start = 100)</div>"
                 + _line(run["curve"]) + "<div class='how'>Mit der Maus über die Grafik fahren zeigt die Werte je Woche."
                 "</div></div>")

    h.append("<h2>Das Wichtigste in Kürze</h2><div class='card'><ul class='key'>"
             + "".join(f"<li>{t}</li>" for t in _takeaways(d)) + "</ul>"
             "<div class='note'><b>Wichtig beim Lesen:</b> „Halten“ heißt hier ohne Stop-Loss und ohne Verkaufsregel. "
             "Aktien, die pleite gingen oder übernommen wurden, fehlen in den Kursdaten (Survivorship Bias). "
             "Darum sehen die „einfach halten“-Zahlen besser aus, als sie in Wirklichkeit gewesen wären. "
             "Sie zeigen, wo Potenzial liegt, nicht was sicher erreichbar ist.</div></div>")

    h.append("<h2>So entsteht ein Trade – und wo dabei Rendite verloren gehen kann</h2><div class='card how'>"
             "<b>1. Auswahl</b> (Screening: Gewinnwachstum, relative Stärke, Chartbasis → Watchlist) → "
             "<b>2. Einstieg</b> (Kauf erst beim Ausbruch über das Pivot mit hohem Volumen und nur bei bestätigtem "
             "Markt) → <b>3. Ausstieg</b> (Stop-Loss, Gewinnziel, Warnsignale). Teil A prüft Schritt 1, Teil C und D "
             "Schritt 2, Teil B Schritt 3.</div>")

    # A
    h.append("<h2>A. Wie gut ist die Auswahl?</h2>")
    h.append("<div class='card'><div class='q'>Was hätte die Watchlist gebracht, wenn man jede Aktie einfach gehalten "
             "hätte?</div>")
    rows = []
    for hz, lst in d["A"]["lists"].items():
        rows.append(("__group__", f"gehalten {hz.replace('M', 'Monate')}"))
        by = {r["key"]: r for r in lst}
        for key, color in (("watch", "var(--s1)"), ("rs", "var(--s2)")):
            r = by.get(key, {})
            if r.get("n"):
                rows.append((r["label"], f"{r['n']} Aufnahmen", r["mean"], color,
                             f"Ø {_p(r['mean'])}, Median {_p(r['median'])}, im Plus {_p(r['pos'], 0, False)}"))
        w = by.get("watch", {})
        if w.get("n"):
            rows.append(("S&P 500 (SPY) im selben Zeitraum", "", w["spy"], "var(--ref)", "gleiche Kauftage wie Watchlist"))
    h.append(_bars(rows, [("Watchlist", "var(--s1)"), (f"alle Aktien mit RS ≥ {d['rs_min']}", "var(--s2)"),
                          ("S&P 500", "var(--ref)")]))
    h.append(f"<div class='how'><b>So liest du das:</b> Jeder Balken ist die durchschnittliche Rendite, wenn man am Tag "
             f"nach der Aufnahme auf die Liste kauft und 3, 6 oder 12 Monate hält. Blau = unsere Watchlist, orange = alle "
             f"starken Aktien (Vergleich: „bringt unser Screening mehr als nur relative Stärke?“), grau = der Index. "
             f"Eine Aktie zählt erneut, wenn sie mehr als {d['gap_days']} Tage nicht auf der Liste stand.</div>")
    tab = []
    for hz, lst in d["A"]["lists"].items():
        for r in lst:
            if r.get("n"):
                tab.append([hz, r["label"], r["n"], _p(r["mean"]), _p(r["median"]), _p(r["pos"], 0, False),
                            _p(r["beat"], 0, False), _p(r["vs_spy"]), _p(r["big"], 0, False)])
    h.append("<details><summary>Alle Zahlen als Tabelle</summary>" + _table(
        ["Halten", "Liste", "Aufnahmen", "Ø", "Median", "im Plus", "besser als SPY", "Ø vs. SPY",
         f"zwischendurch ≥ +{big} %"], tab) + "</details></div>")

    if d["A"]["by_year"]:
        rows = [(str(r["year"]), f"{r['n']} Aufnahmen · Watchlist {_p(r.get('mean'))} · SPY {_p(r.get('spy'))}",
                 r.get("vs_spy"), None, f"Watchlist {_p(r.get('mean'))}, SPY {_p(r.get('spy'))}")
                for r in d["A"]["by_year"] if r.get("n")]
        h.append("<div class='card'><div class='q'>War die Auswahl in jedem Jahr besser als der Index?</div>"
                 + _bars(rows) + "<div class='how'><b>So liest du das:</b> Balken = Vorsprung der Watchlist vor dem SPY "
                 "(6 Monate gehalten), nach Jahr der Aufnahme. Blau nach rechts = besser als der Index, rot nach links = "
                 "schlechter. Zeigt, ob der Vorteil stabil ist oder nur aus einzelnen Jahren kommt.</div></div>")
    if d["A"]["by_market"]:
        rows = [(MARKET_LABELS.get(r["state"], r["state"]), f"{r['n']} Aufnahmen · {_p(r.get('big'), 0, False)} mit "
                 f"≥ +{big} %", r.get("mean"), None, f"Ø vs. SPY {_p(r.get('vs_spy'))}")
                for r in d["A"]["by_market"] if r.get("n")]
        h.append("<div class='card'><div class='q'>Lohnt es sich, nur im bestätigten Aufwärtstrend zu kaufen?</div>"
                 + _bars(rows) + "<div class='how'><b>So liest du das:</b> Durchschnittliche 6-Monats-Rendite der "
                 "Watchlist-Aufnahmen, getrennt nach dem Marktzustand am Aufnahmetag. Die Strategie kauft nur im "
                 "„bestätigten Aufwärtstrend“. Sind die anderen Balken ähnlich hoch, hat der Marktfilter gute Käufe "
                 "verhindert.</div></div>")

    # B
    h.append("<h2>B. Verkaufen wir zu früh?</h2>")
    br = d["B"]["by_reason"]
    if not br:
        h.append("<div class='card how'>Keine Verkäufe im Backtest.</div>")
    else:
        rows = []
        for r in br:
            rows.append(("__group__", f"{exit_label(r['reason'])} · {r['n']} Verkäufe · Trade Ø {_p(r['trade'])}"))
            rows.append(("höchster Kurs in 6 M danach", f"{_p(r['share_50'], 0, False)} stiegen danach ≥ +50 %",
                         r["max_6m"], "var(--s2)", "Durchschnitt des Höchstkurses relativ zum Verkaufskurs"))
            rows.append(("Kurs 6 Monate danach", "", r["ret_6m"], None,
                         "positiv = Aktie stand 6 Monate später höher als beim Verkauf"))
        h.append("<div class='card'><div class='q'>Was machten die Aktien, nachdem wir sie verkauft hatten?</div>"
                 + _bars(rows, [("höchster Kurs danach (Chance, die verpasst wurde)", "var(--s2)"),
                                ("Kurs 6 Monate danach: blau = stieg weiter, rot = fiel weiter", "var(--pos)")])
                 + "<div class='how'><b>So liest du das:</b> Für jede Verkaufsregel: Wie hoch stieg die Aktie in den "
                 "6 Monaten nach dem Verkauf höchstens (orange), und wo stand sie nach 6 Monaten (blau/rot)? "
                 "Ein großer blauer Balken heißt: Nach dem Verkauf ging es im Schnitt deutlich weiter nach oben – die "
                 "Regel verkauft zu früh. Ein roter Balken heißt: Der Verkauf hat Verluste erspart – die Regel schützt. "
                 "Beim Stop-Loss ist ein blauer Balken normal: Er schützt vor den wenigen großen Verlusten, nicht vor "
                 "dem Durchschnitt.</div>")
        h.append("<details><summary>Alle Zahlen als Tabelle</summary>" + _table(
            ["Verkaufsgrund", "Verkäufe", "Ø Trade", "Ø höchster Kurs 6 M danach", "danach ≥ +20 %", "danach ≥ +50 %",
             "Ø Kurs nach 6 M", "Ø tiefster Kurs 60 T danach"],
            [[exit_label(r["reason"]), r["n"], _p(r["trade"]), _p(r["max_6m"]), _p(r["share_20"], 0, False),
              _p(r["share_50"], 0, False), _p(r["ret_6m"]), _p(r["min_60"])] for r in br]) + "</details>")
        h.append("<details><summary>Die 15 Verkäufe, nach denen die Aktie am stärksten stieg</summary>" + _table(
            ["Aktie", "Kauf", "Verkauf", "Grund", "unser Trade", "höchster Kurs 6 M danach", "Kurs nach 6 M"],
            [[r["symbol"], r["entry_date"], r["exit_date"], exit_label(r["reason"]), _p(r["return_pct"]),
              _p(r["max_6m"]), _p(r["ret_6m"])] for r in d["B"]["top"]]) + "</details></div>")

    # C
    h.append("<h2>C. Kaufen wir zum richtigen Zeitpunkt?</h2>")
    if d["C"]:
        trig = [(r["label"], f"{r['triggered']} von {r['total']} Aufnahmen", r["trig_pct"], "var(--ref)",
                 "Anteil der Watchlist-Aufnahmen, bei denen das Signal in 6 Monaten kam", False) for r in d["C"]]
        ret = [(r["label"], f"im Plus {_p(r.get('pos'), 0, False)} · vs. SPY {_p(r.get('vs_spy'))}", r.get("mean"),
                "var(--s1)", f"Median {_p(r.get('median'))}") for r in d["C"]]
        h.append("<div class='card'><div class='q'>Welches Kaufsignal hätte am meisten gebracht?</div>"
                 "<h3>1. Wie oft kauft die Regel überhaupt?</h3>" + _bars(trig)
                 + "<h3>2. Was bringt der Kauf, wenn die Regel kauft? (Ø Rendite 6 Monate)</h3>" + _bars(ret)
                 + f"<div class='how'><b>So liest du das:</b> Dieselben Watchlist-Aktien, vier verschiedene Kaufregeln. "
                 f"Jede Regel wartet bis zu 6 Monate auf ihr Signal, kauft am Tag danach und hält 6 Monate. Oben: wie oft "
                 f"die Regel überhaupt kauft. Unten: was sie dann bringt. Eine gute Regel kauft oft <i>und</i> bringt viel. "
                 f"Die Buchregel (die letzte) ist die, die der Backtest benutzt; sie kauft höchstens bis "
                 f"+{d['chase_pct']} % über dem Pivot.</div></div>")

    # D
    D = d["D"]
    h.append("<h2>D. Warum kaufen wir die größten Gewinner nicht?</h2>")
    if not D.get("n"):
        h.append("<div class='card how'>Keine Watchlist-Aktie mit ≥ +50 % in 6 Monaten.</div>")
    else:
        h.append("<div class='tiles'>" + "".join(
            f"<div class='tile'><div class='v'>{v}</div><div class='l'>{lbl}</div></div>" for v, lbl in [
                (D["n"], f"Watchlist-Aktien mit ≥ +{big} % in 6 Monaten"),
                (f"{D['crossed']}", "davon schlossen über dem Pivot"),
                (f"{D['vol_ok']} von {D['vol_n']}", f"hatten dabei Volumen ≥ +{d['min_vol']} % (Buchregel)"),
                (D["already_above"], "standen schon bei Aufnahme über dem Pivot"),
                (D["gap"], f"sprangen direkt über Pivot + {d['chase_pct']} %"),
                ("–" if D["median_days"] is None else f"{D['median_days']:.0f}", "Handelstage bis über dem Pivot (Median)"),
            ]) + "</div>")
        hist = D.get("vol_hist") or []
        tot = sum(x["n"] for x in hist) or 1
        rows = [(x["label"], f"{x['n']} Aktien", x["n"] / tot * 100, "var(--s1)" if i < 3 else "var(--s2)",
                 f"{x['n']} von {tot}", False) for i, x in enumerate(hist)]
        h.append("<div class='card'><div class='q'>Mit wie viel Volumen liefen die großen Gewinner über das Pivot?</div>"
                 + _bars(rows, [("unter der Buchschwelle → kein Kauf", "var(--s1)"),
                                (f"≥ +{d['min_vol']} % → Kaufsignal", "var(--s2)")])
                 + f"<div class='how'><b>So liest du das:</b> Volumen am ersten Tag mit Schlusskurs über dem Pivot, "
                 f"verglichen mit dem Durchschnitt der 50 Tage davor. Das Buch verlangt mindestens +{d['min_vol']} %. Nur "
                 f"die orangen Balken hätten ein Kaufsignal ausgelöst. Werte in % aller großen Gewinner, die über das "
                 f"Pivot liefen.</div>")
        h.append("<details><summary>Die größten Gewinner im Einzelnen</summary>" + _table(
            ["Aktie", "auf Watchlist seit", "höchster Gewinn 6 M", "Tage bis über Pivot", "Volumen an dem Tag",
             "schon über Pivot", "Sprung über Kaufzone"],
            [[r["symbol"], r["date"], _p(r["max"]), "–" if r["days_to_pivot"] is None else r["days_to_pivot"],
              _p(r["vol_at_pivot"]), "ja" if r["already_above"] else "nein", "ja" if r["gap_over_zone"] else "nein"]
             for r in D["top"]]) + "</details></div>")

    h.append("<h2>Begriffe</h2><div class='card how'><ul>"
             "<li><b>Watchlist:</b> Aktien mit Tier A oder B (erfüllen die Pflichtkriterien), die nahe am Pivot stehen "
             "oder eine Basis bilden.</li>"
             "<li><b>Pivot:</b> der Kaufpunkt einer Chartbasis, meist das Hoch vor dem Ausbruch.</li>"
             "<li><b>RS (relative Stärke):</b> wie gut eine Aktie im letzten Jahr gegenüber allen anderen lief, 1–99.</li>"
             "<li><b>Volumen +40 %:</b> am Ausbruchstag wird mindestens 40 % mehr gehandelt als im 50-Tage-Schnitt.</li>"
             "<li><b>Ø vs. SPY:</b> durchschnittlicher Vorsprung gegenüber dem S&amp;P 500 bei gleichem Kauf- und "
             "Verkaufstag.</li>"
             "<li><b>Median:</b> der mittlere Wert – die Hälfte war besser, die Hälfte schlechter. Weniger anfällig für "
             "einzelne Ausreißer als der Durchschnitt.</li></ul></div>")
    h.append("</main></body></html>")
    return "".join(h)

"""SlimShady Terminal – rein lesendes Kontrollsystem.

Start:  streamlit run terminal/app.py            (Demo: TERMINAL_DEMO=1 streamlit run terminal/app.py)
Spezifikation: docs/terminal/SPEC.md. Das Terminal liest nur; fällt es aus, läuft der Handel weiter.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # `terminal` importierbar bei `streamlit run`

import streamlit as st  # noqa: E402

from terminal import plotly_theme  # noqa: E402,F401  (registriert die Plotly-Vorlage)
from terminal import ui  # noqa: E402
from terminal.views import aktie, cockpit, journal, markt, screener, system, watchlist  # noqa: E402

st.set_page_config(page_title="SlimShady Terminal", page_icon="▸", layout="wide",
                   initial_sidebar_state="collapsed")
ui.inject_css()

RENDER = {"cockpit": cockpit.render, "markt": markt.render, "screener": screener.render,
          "aktie": aktie.render, "journal": journal.render, "system": system.render,
          "watchlist": watchlist.render}
pages = [st.Page(RENDER[path], title=f"{key} {name.title()}", url_path=path, default=(path == "cockpit"))
         for key, name, path in ui.VIEWS]
nav = st.navigation(pages, position="hidden")
ui.hotkeys_and_refresh(300)
nav.run()

"""Plotly-Vorlage im Terminal-Look (SPEC §2 Design-Tokens)."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

BG, PANEL, BORDER, GRID = "#07090C", "#0E1217", "#1F2733", "#1A222C"
TEXT, MUTED, ACCENT = "#E3E8EF", "#8B97A8", "#FFB020"
UP, DOWN, INFO, PURPLE = "#2FD08B", "#FF6B6F", "#5DB4FF", "#B48CFF"
UP_DIM, DOWN_DIM, CORR = "#1E5C43", "#6A2A2D", "#3A1A1C"
FONT = "IBM Plex Mono, ui-monospace, monospace"

# plot_bgcolor transparent: Streamlits Plotly.js (4.1) zeichnet Formen mit layer="between" in Subplots
# nicht; mit layer="below" liegen sie nur sichtbar unter den Kurven, wenn der Plot-Hintergrund durchscheint.
pio.templates["terminal"] = go.layout.Template(layout=dict(
    paper_bgcolor=PANEL, plot_bgcolor="rgba(0,0,0,0)", colorway=[ACCENT, INFO, UP, DOWN, PURPLE],
    font=dict(family=FONT, size=11, color=MUTED),
    margin=dict(l=48, r=16, t=12, b=32),
    xaxis=dict(gridcolor=GRID, linecolor=BORDER, zeroline=False, showspikes=False),
    yaxis=dict(gridcolor=GRID, linecolor=BORDER, zeroline=False, side="left"),
    legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11, color=MUTED), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#131A23", bordercolor=BORDER, font=dict(family=FONT, size=11, color=TEXT)),
    separators=",.",
))

CONFIG = {"displayModeBar": False, "responsive": True}


def fig(height: int = 320, **layout) -> go.Figure:
    f = go.Figure()
    f.update_layout(template="terminal", height=height, **layout)
    return f

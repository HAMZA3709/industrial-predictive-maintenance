"""Graphiques Plotly au style commun."""
from __future__ import annotations

import plotly.graph_objects as go

from app.components.theme import COLORS, STATE_COLORS


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0f1a2c", height=height,
                      margin=dict(l=10, r=10, t=40, b=10), font=dict(color=COLORS["text"]), legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(gridcolor="#1c2b44"); fig.update_yaxes(gridcolor="#1c2b44")
    return fig


def gauge(value: float, critical: float, warning: float, vmax: float = 200, title: str = "RUL prédite (cycles)") -> go.Figure:
    f = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title},
                               gauge={"axis": {"range": [0, vmax]}, "bar": {"color": COLORS["cyan"]},
                                      "steps": [{"range": [0, critical], "color": "#7f1d1d"}, {"range": [critical, warning], "color": "#7c4a12"}, {"range": [warning, vmax], "color": "#0f4f3a"}]}))
    return style(f, 260)


def state_color(s: str) -> str:
    return STATE_COLORS.get(s, "#6b7280")

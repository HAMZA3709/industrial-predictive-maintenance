"""Thème industriel sombre, état de session global et en-têtes de page."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

COLORS = {"navy": "#0b1220", "panel": "#111c2e", "cyan": "#22d3ee", "orange": "#f97316", "red": "#ef4444", "green": "#10b981", "violet": "#a78bfa", "text": "#e5edf7", "muted": "#8aa0bd"}
STATE_COLORS = {"Healthy": COLORS["green"], "Degraded": COLORS["orange"], "Critical": COLORS["red"], "Failed": "#6b7280", "Unknown": "#6b7280"}

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#0d1b2e 0%,#0b1220 100%); border-right: 1px solid #1c2b44;}
.brand {font-weight: 800; letter-spacing: .08em; color: #22d3ee; font-size: 1.05rem; margin-bottom: .1rem;}
.brand-sub {color: #8aa0bd; font-size: .78rem; margin-bottom: 1rem;}
.kpi {background: #111c2e; border: 1px solid #1c2b44; border-left: 4px solid var(--c,#22d3ee); border-radius: 10px; padding: .8rem 1rem;}
.kpi .l {color: #8aa0bd; font-size: .72rem; text-transform: uppercase; letter-spacing: .06em;}
.kpi .v {font-size: 1.9rem; font-weight: 700; color: #e5edf7; line-height: 1.15;}
.kpi .s {color: #8aa0bd; font-size: .72rem;}
.banner {background: #1a2a42; border: 1px solid #27406a; border-radius: 8px; padding: .55rem .9rem; color: #bcd0ea; font-size: .85rem; margin-bottom: .8rem;}
.banner.warn {background: #3a2410; border-color: #7a4a1c; color: #fdd5a8;}
h1, h2, h3 {letter-spacing: .01em;}
</style>
"""


def setup(title: str, icon: str = "⚙️", subtitle: str = "") -> None:
    """À appeler en PREMIER dans chaque page."""
    st.set_page_config(page_title=f"{title} · Industrial Intelligence", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    render_sidebar()
    st.title(f"{icon} {title}")
    if subtitle:
        st.caption(subtitle)


def init_state() -> None:
    defaults = {"critical": 30, "warning": 80, "replay_cycle": 150, "snap_model": "LSTM", "split_filter": "Tous les moteurs",
                "uploaded_df": None, "uploaded_name": None, "sim_scenarios": [], "chat": []}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def render_sidebar() -> None:
    from src.services import inference as I
    with st.sidebar:
        st.markdown('<div class="brand">INDUSTRIAL INTELLIGENCE</div><div class="brand-sub">Predictive Maintenance System</div>', unsafe_allow_html=True)
        st.markdown("**Paramètres globaux**")
        st.slider("Seuil critique (cycles)", 5, 100, key="critical", help="Seuil EXPÉRIMENTAL, pas une norme industrielle.")
        st.slider("Seuil d'avertissement (cycles)", 20, 200, key="warning", help="Seuil EXPÉRIMENTAL, pas une norme industrielle.")
        if st.session_state.critical >= st.session_state.warning:
            st.error("Le seuil critique doit être < au seuil d'avertissement.")
        with st.expander("État des modèles"):
            for name, ok in I.models_status().items():
                st.write(("✅ " if ok else "❌ ") + name)
        st.caption("Seuils expérimentaux. Données = rejeu d'historiques, pas de mesures temps réel.")


def kpi(label: str, value, sub: str = "", color: str = COLORS["cyan"]) -> None:
    st.markdown(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def banner(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="banner {"warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)

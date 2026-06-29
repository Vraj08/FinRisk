"""Streamlit interface for the FinRisk Nexus risk analytics workflow.

The app combines model-generated equity risk scores with filing-grounded
retrieval so a reviewer can move from portfolio triage to source evidence.

Made by Vraj Patel
LinkedIn: https://www.linkedin.com/in/vraj-patel-585902235
"""

import os
import html
import streamlit as st
import duckdb
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import pickle
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

# Project ownership metadata used by the UI footer and source attribution.
# Made by Vraj Patel | LinkedIn: https://www.linkedin.com/in/vraj-patel-585902235
AUTHOR_NAME = "Vraj Patel"
AUTHOR_LINKEDIN = "https://www.linkedin.com/in/vraj-patel-585902235"
COPYRIGHT_YEAR = "2026"

# Streamlit page configuration.
st.set_page_config(
    page_title="FinRisk Nexus",
    page_icon="FR",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={}
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Dark"

theme_mode = st.session_state.theme_mode
is_light_theme = theme_mode == "Light"

THEME = {
    "Dark": {
        "name": "Dark",
        "bg": "#050814",
        "bg_2": "#0A1022",
        "panel": "rgba(12, 18, 34, 0.88)",
        "panel_2": "rgba(20, 31, 55, 0.84)",
        "line": "#31445F",
        "line_bright": "#5E7EA6",
        "text": "#F4F8FF",
        "muted": "#A9B9CE",
        "faint": "#6E829D",
        "cyan": "#00E5FF",
        "mint": "#39FFB6",
        "coral": "#FF3D71",
        "amber": "#FFD166",
        "violet": "#A78BFA",
        "app_bg": "linear-gradient(135deg, #050814 0%, #071B31 36%, #271232 70%, #130A24 100%)",
        "sidebar_bg": "linear-gradient(180deg, rgba(6,12,27,0.99), rgba(9,12,24,0.99))",
        "grid_a": "rgba(0,229,255,0.052)",
        "grid_b": "rgba(57,255,182,0.038)",
        "glow_a": "rgba(0,229,255,0.14)",
        "glow_b": "rgba(255,61,113,0.12)",
        "chart_plot": "rgba(8,14,28,0.80)",
        "hover_bg": "#111B31",
        "button_text": "#031018",
        "shadow": "rgba(0,0,0,0.24)",
    },
    "Light": {
        "name": "Light",
        "bg": "#F8FBFF",
        "bg_2": "#EAF4FF",
        "panel": "rgba(255, 255, 255, 0.82)",
        "panel_2": "rgba(240, 248, 255, 0.92)",
        "line": "#B6C7DB",
        "line_bright": "#6C86A8",
        "text": "#102033",
        "muted": "#496279",
        "faint": "#7589A0",
        "cyan": "#006BFF",
        "mint": "#00B879",
        "coral": "#F7255D",
        "amber": "#F59E0B",
        "violet": "#7C3AED",
        "app_bg": "linear-gradient(135deg, #F8FBFF 0%, #EAF4FF 36%, #FFF3F8 70%, #F4EDFF 100%)",
        "sidebar_bg": "linear-gradient(180deg, rgba(255,255,255,0.96), rgba(234,244,255,0.96))",
        "grid_a": "rgba(0,107,255,0.075)",
        "grid_b": "rgba(0,184,121,0.052)",
        "glow_a": "rgba(0,107,255,0.16)",
        "glow_b": "rgba(247,37,93,0.13)",
        "chart_plot": "rgba(255,255,255,0.86)",
        "hover_bg": "#FFFFFF",
        "button_text": "#FFFFFF",
        "shadow": "rgba(20, 42, 70, 0.15)",
    },
}[theme_mode]

TICKER_SEQUENCE = ["MSFT", "AAPL", "AMZN", "WMT", "TSLA", "JPM", "BAC", "GS", "XOM", "JNJ"]
TICKER_ORDER = {ticker: index for index, ticker in enumerate(TICKER_SEQUENCE)}

def hex_to_rgba(hex_color, alpha):
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"

def order_by_ticker_sequence(df, ticker_col="ticker"):
    if ticker_col not in df.columns:
        return df
    ordered = df.copy()
    ordered["_ticker_order"] = ordered[ticker_col].map(TICKER_ORDER).fillna(len(TICKER_SEQUENCE)).astype(int)
    return ordered.sort_values(["_ticker_order", ticker_col]).drop(columns="_ticker_order")

# Global CSS - FinRisk Nexus visual system
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Manrope:wght@500;600;700;800&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #080808;
    color: #E8E0D0;
}

/* Main background */
.stApp {
    background: #080808;
}

/* Sidebar stays visible for the three-workflow navigation. */
[data-testid="stSidebar"] {
    background: #0D0D0D !important;
    border-right: 1px solid #2A2400 !important;
    min-width: 220px !important;
    max-width: 220px !important;
    transform: none !important;
    visibility: visible !important;
}

[data-testid="stSidebar"] * {
    color: #E8E0D0 !important;
}

/* Hide ALL collapse/expand buttons */
[data-testid="collapsedControl"],
button[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[kind="headerNoPadding"],
.css-1rs6os, .css-17ziqus {
    display: none !important;
    visibility: hidden !important;
}

/* Sidebar inner padding */
[data-testid="stSidebar"] > div:first-child {
    padding: 0 16px !important;
    overflow-y: auto !important;
}

/* Sidebar radio buttons */
[data-testid="stSidebar"] .stRadio > div {
    gap: 0 !important;
}

[data-testid="stSidebar"] .stRadio > div > label {
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 0.08em !important;
    color: #8A7A5A !important;
    text-transform: uppercase !important;
    padding: 12px 8px !important;
    border-bottom: 1px solid #1A1800 !important;
    display: block !important;
    width: 100% !important;
    transition: color 0.2s !important;
    cursor: pointer !important;
}

[data-testid="stSidebar"] .stRadio > div > label:hover {
    color: #C9A84C !important;
}

/* Hide Streamlit chrome while keeping the custom FinRisk footer visible. */
#MainMenu, header {visibility: hidden;}
footer:not(.fr-footer) {visibility: hidden;}

/* Metric cards */
[data-testid="metric-container"] {
    background: #0F0F0F;
    border: 1px solid #2A2400;
    border-top: 2px solid #C9A84C;
    padding: 20px;
    border-radius: 2px;
}

[data-testid="metric-container"] label {
    font-family: 'DM Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.15em;
    color: #8A7A5A !important;
    text-transform: uppercase;
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    font-size: 32px !important;
    color: #C9A84C !important;
}

/* Text input */
.stTextInput > div > div > input {
    background: #0F0F0F !important;
    border: 1px solid #2A2400 !important;
    border-radius: 2px !important;
    color: #E8E0D0 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
    padding: 12px 16px !important;
}

.stTextInput > div > div > input:focus {
    border-color: #C9A84C !important;
    box-shadow: 0 0 0 1px #C9A84C22 !important;
}

/* Buttons */
.stButton > button {
    background: transparent !important;
    border: 1px solid #C9A84C !important;
    color: #C9A84C !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 10px 24px !important;
    border-radius: 2px !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    background: #C9A84C !important;
    color: #080808 !important;
}

/* Selectbox */
.stSelectbox > div > div {
    background: #0F0F0F !important;
    border: 1px solid #2A2400 !important;
    border-radius: 2px !important;
    color: #E8E0D0 !important;
    font-family: 'DM Mono', monospace !important;
}

/* Dataframe */
.stDataFrame {
    border: 1px solid #2A2400 !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: #C9A84C !important;
}

/* Divider */
hr {
    border-color: #1A1A00 !important;
    margin: 2rem 0 !important;
}

/* Success/error boxes */
.stSuccess {
    background: #0A0F08 !important;
    border: 1px solid #2A4A1A !important;
    border-left: 3px solid #5A8A3A !important;
    border-radius: 2px !important;
    color: #A8C888 !important;
}

.stError {
    background: #0F0808 !important;
    border: 1px solid #4A1A1A !important;
    border-left: 3px solid #C94C4C !important;
    border-radius: 2px !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: #0F0F0F !important;
    border: 1px solid #2A2400 !important;
    color: #8A7A5A !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.08em;
}

.streamlit-expanderContent {
    background: #0A0A0A !important;
    border: 1px solid #1A1800 !important;
    border-top: none !important;
    color: #8A7A5A !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
}

/* Analyst question cards */
.stInfo {
    background: #0F0D08 !important;
    border: 1px solid #2A2000 !important;
    border-left: 3px solid #C9A84C !important;
    border-radius: 2px !important;
    color: #8A7A5A !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #080808; }
::-webkit-scrollbar-thumb { background: #2A2400; border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: #C9A84C; }

/* Loading overlay */
#finrisk-loader {
    position: fixed; inset: 0;
    background: #080808;
    z-index: 99999;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    animation: loaderFadeOut 0.8s ease 2.8s forwards;
}
@keyframes loaderFadeOut {
    to { opacity: 0; pointer-events: none; visibility: hidden; }
}
#finrisk-loader .logo {
    font-family: 'Playfair Display', serif;
    font-size: 48px;
    color: #C9A84C;
    opacity: 0;
    animation: logoReveal 0.8s ease 0.3s forwards;
}
@keyframes logoReveal {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
#finrisk-loader .tagline {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.3em;
    color: #4A3A1A;
    text-transform: uppercase;
    margin-top: 12px;
    opacity: 0;
    animation: logoReveal 0.8s ease 0.7s forwards;
}
#finrisk-loader .bar-track {
    width: 200px;
    height: 1px;
    background: #1A1800;
    margin-top: 40px;
    overflow: hidden;
    opacity: 0;
    animation: logoReveal 0.4s ease 1s forwards;
}
#finrisk-loader .bar-fill {
    height: 100%;
    width: 0%;
    background: #C9A84C;
    animation: barLoad 1.6s ease 1.1s forwards;
}
@keyframes barLoad { to { width: 100%; } }
#finrisk-loader canvas {
    position: absolute; inset: 0;
    pointer-events: none;
}

/* ── Page fade-in ── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fade-up-1 { animation: fadeUp 0.6s ease 3.0s both; }
.fade-up-2 { animation: fadeUp 0.6s ease 3.2s both; }
.fade-up-3 { animation: fadeUp 0.6s ease 3.4s both; }
.fade-up-4 { animation: fadeUp 0.6s ease 3.6s both; }

/* ── Metric card hover lift ── */
[data-testid="metric-container"] {
    transition: border-color 0.3s, transform 0.3s !important;
}
[data-testid="metric-container"]:hover {
    border-top-color: #E8C86C !important;
    transform: translateY(-3px) !important;
}

/* ── Chart fade in ── */
.stPlotlyChart { animation: fadeUp 0.7s ease both; }

/* ── Dataframe fade in ── */
.stDataFrame {
    animation: fadeUp 0.7s ease 0.3s both;
    border: 1px solid #2A2400 !important;
}

/* ── Expander hover ── */
.streamlit-expanderHeader {
    transition: background 0.2s, color 0.2s !important;
}
.streamlit-expanderHeader:hover {
    background: #1A1800 !important;
    color: #C9A84C !important;
}

/* ── Button glow on hover ── */
.stButton > button:hover {
    background: #C9A84C !important;
    color: #080808 !important;
    box-shadow: 0 0 16px #C9A84C33 !important;
}

/* Sidebar navigation accent on hover */
[data-testid="stSidebar"] .stRadio > div > label {
    position: relative; overflow: hidden;
}
[data-testid="stSidebar"] .stRadio > div > label::before {
    content: '';
    position: absolute;
    left: -4px; top: 0; bottom: 0;
    width: 3px;
    background: #C9A84C;
    transition: left 0.2s ease;
}
[data-testid="stSidebar"] .stRadio > div > label:hover::before {
    left: 0;
}

/* Animated gradient text */
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position: 200% center; }
}
.gold-shimmer {
    background: linear-gradient(90deg, #8A6A2C 0%, #C9A84C 40%, #E8D08C 50%, #C9A84C 60%, #8A6A2C 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 4s linear infinite;
}

/* ── Blinking cursor ── */
@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0; }
}
.cursor::after {
    content: '|';
    color: #C9A84C;
    animation: blink 1s step-end infinite;
    margin-left: 2px;
}

/* ── Scanning line ── */
@keyframes scanLine {
    0%   { top: -2px; opacity: 0.4; }
    100% { top: 100%; opacity: 0; }
}
.scan-container {
    position: relative;
    overflow: hidden;
}
.scan-line {
    position: absolute;
    left: 0; right: 0;
    height: 1px;
    background: linear-gradient(to right, transparent, #C9A84C55, transparent);
    animation: scanLine 4s ease-in-out infinite;
    pointer-events: none;
}

/* Modern neon analytics cockpit overrides */
:root {
    --fr-bg: #050816;
    --fr-bg-2: #09111F;
    --fr-panel: rgba(11, 18, 32, 0.86);
    --fr-panel-2: rgba(16, 26, 44, 0.82);
    --fr-line: #26364D;
    --fr-line-bright: #3B5575;
    --fr-text: #EAF2FF;
    --fr-muted: #8EA3B8;
    --fr-faint: #53657C;
    --fr-cyan: #2EE8FF;
    --fr-mint: #3DFFA2;
    --fr-coral: #FF4D6D;
    --fr-amber: #FFD166;
    --fr-violet: #8B5CF6;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--fr-text);
}

.stApp {
    background:
        linear-gradient(135deg, #050816 0%, #09111F 42%, #120F24 100%) !important;
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(46,232,255,0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(61,255,162,0.026) 1px, transparent 1px),
        linear-gradient(135deg, rgba(46,232,255,0.08), transparent 34%, rgba(255,77,109,0.055) 68%, transparent);
    background-size: 48px 48px, 48px 48px, 100% 100%;
    mask-image: linear-gradient(to bottom, black 0%, black 70%, transparent 100%);
    z-index: 0;
}

[data-testid="stAppViewContainer"] > .main {
    position: relative;
    z-index: 1;
}

[data-testid="stAppViewContainer"] .block-container {
    max-width: 1280px;
    padding-top: 28px;
    padding-bottom: 48px;
}

[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, rgba(9,17,31,0.98), rgba(7,11,20,0.98)) !important;
    border-right: 1px solid var(--fr-line) !important;
    box-shadow: 12px 0 34px rgba(0,0,0,0.28) !important;
}

[data-testid="stSidebar"] * {
    color: var(--fr-text) !important;
}

[data-testid="stSidebar"] .stRadio > div > label {
    border: 1px solid transparent !important;
    border-bottom-color: rgba(59,85,117,0.38) !important;
    border-radius: 6px !important;
    color: var(--fr-muted) !important;
    margin-bottom: 6px !important;
    padding: 12px 10px !important;
}

[data-testid="stSidebar"] .stRadio > div > label:hover {
    background: rgba(46,232,255,0.08) !important;
    border-color: rgba(46,232,255,0.34) !important;
    color: var(--fr-cyan) !important;
}

[data-testid="stSidebar"] .stRadio > div > label::before {
    background: linear-gradient(180deg, var(--fr-cyan), var(--fr-mint)) !important;
}

.fr-sidebar-brand {
    padding: 24px 0 30px 0;
}

.fr-sidebar-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 24px;
    font-weight: 700;
    color: var(--fr-text);
}

.fr-sidebar-title span {
    color: var(--fr-cyan);
}

.fr-sidebar-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: var(--fr-muted);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 6px;
}

.fr-sidebar-rule {
    height: 1px;
    margin-top: 20px;
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-mint), transparent);
}

.fr-stack {
    border-top: 1px solid rgba(59,85,117,0.5);
    color: var(--fr-faint);
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 0.15em;
    line-height: 2.1;
    margin-top: 42px;
    padding-top: 16px;
    text-transform: uppercase;
}

.fr-hero {
    border-bottom: 1px solid rgba(59,85,117,0.7);
    margin-bottom: 28px;
    padding: 4px 0 30px 0;
    position: relative;
}

.fr-hero::after {
    content: "";
    position: absolute;
    left: 0;
    bottom: -1px;
    width: 260px;
    height: 2px;
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-mint), var(--fr-coral));
}

.fr-eyebrow,
.fr-section-label {
    color: var(--fr-cyan);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    font-weight: 500;
    letter-spacing: 0.18em;
    margin-bottom: 10px;
    text-transform: uppercase;
}

.fr-title {
    color: var(--fr-text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 44px;
    font-weight: 700;
    line-height: 1.08;
}

.fr-subtitle {
    color: var(--fr-muted);
    font-size: 15px;
    line-height: 1.7;
    margin-top: 10px;
    max-width: 820px;
}

.fr-chip-row,
.fr-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 18px;
}

.fr-chip,
.fr-legend span {
    align-items: center;
    background: rgba(11, 18, 32, 0.75);
    border: 1px solid rgba(59,85,117,0.74);
    border-radius: 999px;
    color: var(--fr-muted);
    display: inline-flex;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    gap: 8px;
    letter-spacing: 0.08em;
    padding: 7px 10px;
    text-transform: uppercase;
}

.fr-chip::before,
.fr-legend span::before {
    background: var(--chip-color, var(--fr-cyan));
    border-radius: 50%;
    box-shadow: 0 0 14px var(--chip-color, var(--fr-cyan));
    content: "";
    height: 7px;
    width: 7px;
}

[data-testid="metric-container"] {
    background:
        linear-gradient(145deg, rgba(16,26,44,0.94), rgba(7,11,20,0.92)) !important;
    border: 1px solid rgba(59,85,117,0.85) !important;
    border-radius: 8px !important;
    box-shadow: 0 18px 48px rgba(0,0,0,0.2), inset 0 1px 0 rgba(255,255,255,0.05) !important;
    min-height: 120px;
    overflow: hidden;
    padding: 18px 20px !important;
    position: relative;
}

[data-testid="metric-container"]::before {
    content: "";
    position: absolute;
    inset: 0;
    border-top: 3px solid var(--fr-cyan);
    opacity: 0.9;
    pointer-events: none;
}

[data-testid="metric-container"]:hover {
    border-color: rgba(46,232,255,0.62) !important;
    box-shadow: 0 20px 52px rgba(46,232,255,0.10), inset 0 1px 0 rgba(255,255,255,0.08) !important;
    transform: translateY(-3px) !important;
}

[data-testid="metric-container"] label {
    color: var(--fr-muted) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.14em !important;
}

[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--fr-text) !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 34px !important;
    font-weight: 700 !important;
}

.stPlotlyChart {
    background: rgba(11, 18, 32, 0.68);
    border: 1px solid rgba(59,85,117,0.72);
    border-radius: 8px;
    box-shadow: 0 18px 46px rgba(0,0,0,0.18);
    padding: 8px;
}

.stDataFrame {
    border: 1px solid rgba(59,85,117,0.76) !important;
    border-radius: 8px;
    overflow: hidden;
}

.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: rgba(11, 18, 32, 0.88) !important;
    border: 1px solid rgba(59,85,117,0.82) !important;
    border-radius: 8px !important;
    color: var(--fr-text) !important;
    min-height: 44px;
}

.stTextInput > div > div > input:focus {
    border-color: var(--fr-cyan) !important;
    box-shadow: 0 0 0 3px rgba(46,232,255,0.12) !important;
}

.stButton > button {
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-mint)) !important;
    border: 0 !important;
    border-radius: 8px !important;
    color: #041018 !important;
    font-family: 'DM Mono', monospace !important;
    font-weight: 700 !important;
    min-height: 44px;
    text-transform: uppercase;
}

.stButton > button:hover {
    background: linear-gradient(90deg, var(--fr-mint), var(--fr-amber)) !important;
    box-shadow: 0 0 28px rgba(46,232,255,0.28) !important;
    color: #041018 !important;
}

.query-card,
.fr-output,
.fr-equity-card {
    background:
        linear-gradient(145deg, rgba(16,26,44,0.9), rgba(7,11,20,0.88));
    border: 1px solid rgba(59,85,117,0.78);
    border-left: 3px solid var(--accent, var(--fr-cyan));
    border-radius: 8px;
    box-shadow: 0 18px 42px rgba(0,0,0,0.18);
    color: var(--fr-muted);
}

.query-card {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    line-height: 1.65;
    min-height: 82px;
    padding: 15px 16px;
}

.query-card:hover,
.fr-output:hover,
.fr-equity-card:hover {
    border-color: rgba(46,232,255,0.54);
}

.fr-output {
    margin-bottom: 20px;
    padding: 24px;
}

.fr-output-title {
    color: var(--accent, var(--fr-cyan));
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.18em;
    margin-bottom: 14px;
    text-transform: uppercase;
}

.fr-output-body {
    color: #D8E6F8;
    font-size: 14px;
    line-height: 1.85;
}

.fr-equity-card {
    align-items: center;
    display: flex;
    justify-content: space-between;
    margin-bottom: 24px;
    padding: 22px 24px;
}

.fr-equity-symbol,
.fr-equity-price {
    color: var(--fr-text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 700;
}

.fr-equity-price {
    color: var(--fr-cyan);
}

.fr-equity-meta,
.fr-equity-risk {
    color: var(--fr-muted);
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.14em;
    margin-top: 5px;
    text-transform: uppercase;
}

.streamlit-expanderHeader {
    background: rgba(11, 18, 32, 0.88) !important;
    border: 1px solid rgba(59,85,117,0.78) !important;
    border-radius: 8px !important;
    color: var(--fr-muted) !important;
}

.streamlit-expanderHeader:hover {
    background: rgba(46,232,255,0.08) !important;
    color: var(--fr-cyan) !important;
}

.streamlit-expanderContent {
    background: rgba(7,11,20,0.92) !important;
    border: 1px solid rgba(59,85,117,0.58) !important;
    border-radius: 0 0 8px 8px !important;
    color: var(--fr-muted) !important;
}

#finrisk-loader {
    background: #050816;
}

#finrisk-loader .logo {
    color: var(--fr-cyan);
    font-family: 'Space Grotesk', sans-serif;
}

#finrisk-loader .tagline {
    color: var(--fr-muted);
}

#finrisk-loader .bar-track {
    background: rgba(59,85,117,0.7);
}

#finrisk-loader .bar-fill {
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-mint), var(--fr-coral));
}

.gold-shimmer {
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-mint), var(--fr-amber), var(--fr-coral), var(--fr-cyan));
    background-size: 220% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.cursor::after {
    color: var(--fr-cyan);
}

.scan-line {
    background: linear-gradient(to right, transparent, rgba(46,232,255,0.7), rgba(61,255,162,0.55), transparent);
}

@media (max-width: 780px) {
    [data-testid="stAppViewContainer"] .block-container {
        padding-left: 18px;
        padding-right: 18px;
    }

    .fr-title {
        font-size: 32px;
    }

    .fr-equity-card {
        align-items: flex-start;
        flex-direction: column;
        gap: 16px;
    }
}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<style>
:root {{
    --fr-bg: {THEME["bg"]};
    --fr-bg-2: {THEME["bg_2"]};
    --fr-panel: {THEME["panel"]};
    --fr-panel-2: {THEME["panel_2"]};
    --fr-line: {THEME["line"]};
    --fr-line-bright: {THEME["line_bright"]};
    --fr-text: {THEME["text"]};
    --fr-muted: {THEME["muted"]};
    --fr-faint: {THEME["faint"]};
    --fr-cyan: {THEME["cyan"]};
    --fr-mint: {THEME["mint"]};
    --fr-coral: {THEME["coral"]};
    --fr-amber: {THEME["amber"]};
    --fr-violet: {THEME["violet"]};
    --fr-shadow: {THEME["shadow"]};
}}

html, body, [class*="css"], .stApp, p, div, span, label, input, textarea, button {{
    font-family: 'Inter Tight', sans-serif !important;
}}

.fr-title,
.fr-sidebar-title,
.fr-equity-symbol,
.fr-equity-price,
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    font-family: 'Manrope', sans-serif !important;
}}

.fr-eyebrow,
.fr-section-label,
.fr-sidebar-subtitle,
.fr-stack,
.fr-chip,
.fr-legend span,
.query-card,
.fr-output-title,
.fr-equity-meta,
.fr-equity-risk,
[data-testid="stSidebar"] .stRadio > div > label,
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stButton > button {{
    font-family: 'JetBrains Mono', monospace !important;
}}

.stApp {{
    background: {THEME["app_bg"]} !important;
}}

.stApp::before {{
    background-image:
        linear-gradient({THEME["grid_a"]} 1px, transparent 1px),
        linear-gradient(90deg, {THEME["grid_b"]} 1px, transparent 1px),
        radial-gradient(circle at 16% 12%, {THEME["glow_a"]}, transparent 34%),
        radial-gradient(circle at 86% 18%, {THEME["glow_b"]}, transparent 30%),
        radial-gradient(circle at 45% 88%, {hex_to_rgba(THEME["violet"], 0.12)}, transparent 34%);
    background-size: 42px 42px, 42px 42px, 100% 100%, 100% 100%, 100% 100%;
}}

[data-testid="stSidebar"] {{
    background: {THEME["sidebar_bg"]} !important;
    border-right: 1px solid var(--fr-line) !important;
    box-shadow: 14px 0 36px var(--fr-shadow) !important;
}}

[data-testid="stSidebar"] * {{
    color: var(--fr-text) !important;
}}

[data-testid="stSidebar"] .stRadio > div > label {{
    background: transparent !important;
    border-color: transparent !important;
    border-bottom-color: {hex_to_rgba(THEME["line"], 0.48)} !important;
    color: var(--fr-muted) !important;
}}

[data-testid="stSidebar"] .stRadio > div > label:hover {{
    background: {hex_to_rgba(THEME["cyan"], 0.12)} !important;
    border-color: {hex_to_rgba(THEME["cyan"], 0.42)} !important;
    color: var(--fr-cyan) !important;
}}

.fr-theme-label {{
    color: var(--fr-faint);
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 9px;
    letter-spacing: 0.16em;
    margin: 4px 0 8px 0;
    text-transform: uppercase;
}}

.fr-active-theme {{
    color: var(--fr-muted);
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 9px;
    letter-spacing: 0.12em;
    margin: -8px 0 20px 0;
    text-transform: uppercase;
}}

.fr-active-theme span {{
    color: var(--fr-cyan);
}}

.fr-theme-shell {{
    background: linear-gradient(135deg, {hex_to_rgba(THEME["cyan"], 0.12)}, {hex_to_rgba(THEME["violet"], 0.10)});
    border: 1px solid {hex_to_rgba(THEME["line_bright"], 0.34)};
    border-radius: 10px;
    margin: 2px 0 18px 0;
    padding: 10px;
}}

[data-testid="stSidebar"] div[role="radiogroup"][aria-label="button group"] {{
    background: var(--fr-panel) !important;
    border: 1px solid {hex_to_rgba(THEME["line_bright"], 0.44)} !important;
    border-radius: 10px !important;
    gap: 4px !important;
    padding: 4px !important;
}}

[data-testid="stSidebar"] div[role="radiogroup"][aria-label="button group"] button {{
    background: transparent !important;
    border: 0 !important;
    border-radius: 7px !important;
    color: var(--fr-muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    min-height: 34px !important;
}}

[data-testid="stSidebar"] div[role="radiogroup"][aria-label="button group"] button[aria-pressed="true"],
[data-testid="stSidebar"] div[role="radiogroup"][aria-label="button group"] button[aria-checked="true"] {{
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-violet)) !important;
    color: {THEME["button_text"]} !important;
    box-shadow: 0 10px 22px {hex_to_rgba(THEME["cyan"], 0.20)} !important;
}}

.fr-sidebar-title span,
.fr-eyebrow,
.fr-section-label,
.fr-equity-price {{
    color: var(--fr-cyan) !important;
}}

.fr-sidebar-rule,
.fr-hero::after,
#finrisk-loader .bar-fill {{
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-mint), var(--fr-amber), var(--fr-coral)) !important;
}}

.fr-title,
.fr-sidebar-title,
.fr-equity-symbol {{
    color: var(--fr-text) !important;
}}

.fr-subtitle {{
    color: var(--fr-text) !important;
    opacity: 0.88 !important;
}}

.fr-sidebar-subtitle,
.fr-stack,
.fr-equity-meta,
.fr-output-body,
.query-card {{
    color: var(--fr-muted) !important;
    opacity: 1 !important;
}}

.fr-stack {{
    line-height: 1.75 !important;
}}

.fr-hero {{
    border-bottom-color: {hex_to_rgba(THEME["line_bright"], 0.52)} !important;
}}

.fr-chip,
.fr-legend span {{
    background: linear-gradient(135deg, {hex_to_rgba(THEME["cyan"], 0.10)}, {hex_to_rgba(THEME["violet"], 0.08)}) !important;
    border-color: {hex_to_rgba(THEME["line_bright"], 0.38)} !important;
    color: var(--fr-muted) !important;
}}

[data-testid="metric-container"],
.stPlotlyChart,
.query-card,
.fr-output,
.fr-equity-card {{
    background: linear-gradient(145deg, var(--fr-panel-2), var(--fr-panel)) !important;
    border-color: {hex_to_rgba(THEME["line_bright"], 0.56)} !important;
    box-shadow: 0 22px 60px var(--fr-shadow), inset 0 1px 0 {hex_to_rgba("#FFFFFF", 0.16)} !important;
}}

[data-testid="metric-container"] {{
    background: linear-gradient(145deg, {hex_to_rgba(THEME["bg_2"], 0.96)}, var(--fr-panel)) !important;
    border-width: 1px !important;
    min-height: 116px !important;
    opacity: 1 !important;
    padding: 22px 24px !important;
}}

[data-testid="metric-container"]:hover,
.query-card:hover,
.fr-output:hover,
.fr-equity-card:hover {{
    border-color: {hex_to_rgba(THEME["cyan"], 0.72)} !important;
    box-shadow: 0 24px 64px {hex_to_rgba(THEME["cyan"], 0.16)}, inset 0 1px 0 {hex_to_rgba("#FFFFFF", 0.20)} !important;
}}

[data-testid="metric-container"] label,
[data-testid="metric-container"] label *,
[data-testid="metric-container"] [data-testid="stMetricLabel"],
[data-testid="metric-container"] [data-testid="stMetricLabel"] * {{
    color: var(--fr-muted) !important;
    opacity: 0.98 !important;
    -webkit-text-fill-color: var(--fr-muted) !important;
}}

[data-testid="metric-container"] [data-testid="stMetricValue"],
[data-testid="metric-container"] [data-testid="stMetricValue"] * {{
    color: var(--fr-text) !important;
    font-size: 38px !important;
    letter-spacing: -0.02em !important;
    opacity: 1 !important;
    filter: none !important;
    -webkit-text-fill-color: var(--fr-text) !important;
    text-shadow: 0 0 18px {hex_to_rgba(THEME["cyan"], 0.18)} !important;
}}

.stPlotlyChart .gtitle,
.stPlotlyChart .xtick text,
.stPlotlyChart .ytick text {{
    fill: var(--fr-text) !important;
    opacity: 1 !important;
}}

.fr-metric-grid {{
    display: grid;
    gap: 14px;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    margin: 0 0 24px 0;
}}

.fr-metric-grid--roomy {{
    grid-template-columns: repeat(2, minmax(0, 1fr));
}}

.fr-metric-card {{
    background: linear-gradient(145deg, {hex_to_rgba(THEME["bg_2"], 0.96)}, var(--fr-panel)) !important;
    border: 1px solid {hex_to_rgba(THEME["line_bright"], 0.58)};
    border-radius: 8px;
    box-shadow: 0 22px 60px var(--fr-shadow), inset 0 1px 0 {hex_to_rgba("#FFFFFF", 0.16)};
    min-height: 118px;
    overflow: hidden;
    padding: 22px 24px;
    position: relative;
}}

.fr-metric-card::before {{
    background: linear-gradient(90deg, var(--accent, var(--fr-cyan)), transparent);
    content: "";
    height: 3px;
    left: 0;
    position: absolute;
    right: 0;
    top: 0;
}}

.fr-metric-label {{
    color: var(--fr-muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px;
    letter-spacing: 0.12em;
    line-height: 1.35;
    text-transform: uppercase;
}}

.fr-metric-value {{
    color: var(--fr-text) !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 42px;
    font-weight: 800;
    letter-spacing: 0;
    line-height: 1.05;
    margin-top: 12px;
    overflow-wrap: normal;
    text-shadow: 0 0 18px {hex_to_rgba(THEME["cyan"], 0.18)};
    white-space: nowrap;
}}

.fr-metric-value--compact {{
    font-size: 34px;
}}

.fr-author-mini {{
    border-top: 1px solid {hex_to_rgba(THEME["line_bright"], 0.38)};
    color: var(--fr-muted);
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 9px;
    letter-spacing: 0.12em;
    line-height: 1.7;
    margin-top: 18px;
    padding-top: 18px;
    text-transform: uppercase;
}}

.fr-author-mini strong {{
    color: var(--fr-text);
    display: block;
    font-family: 'Manrope', sans-serif !important;
    font-size: 17px;
    letter-spacing: 0;
    margin: 2px 0 4px 0;
    text-transform: none;
}}

.fr-author-mini a,
.fr-footer a {{
    color: var(--fr-cyan) !important;
    text-decoration: none !important;
}}

.fr-author-mini a:hover,
.fr-footer a:hover {{
    color: var(--fr-mint) !important;
}}

.fr-footer {{
    border-top: 1px solid {hex_to_rgba(THEME["line_bright"], 0.40)};
    color: var(--fr-muted);
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px;
    letter-spacing: 0.08em;
    margin-top: 48px;
    padding: 22px 0 10px 0;
    text-transform: uppercase;
}}

.fr-footer-grid {{
    align-items: center;
    display: flex;
    gap: 14px;
    justify-content: space-between;
}}

.fr-footer-title {{
    color: var(--fr-text);
    font-family: 'Manrope', sans-serif !important;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 0;
    text-transform: none;
}}

.fr-footer-note {{
    margin-top: 4px;
}}

@media (max-width: 980px) {{
    .fr-metric-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}

    .fr-footer-grid {{
        align-items: flex-start;
        flex-direction: column;
    }}
}}

@media (max-width: 560px) {{
    .fr-metric-grid {{
        grid-template-columns: 1fr;
    }}
}}

.stTextInput > div > div > input,
.stSelectbox > div > div {{
    background: var(--fr-panel) !important;
    border-color: {hex_to_rgba(THEME["line_bright"], 0.60)} !important;
    color: var(--fr-text) !important;
}}

.stTextInput > div > div > input:focus {{
    border-color: var(--fr-cyan) !important;
    box-shadow: 0 0 0 4px {hex_to_rgba(THEME["cyan"], 0.16)} !important;
}}

.stButton > button {{
    background: linear-gradient(90deg, var(--fr-cyan), var(--fr-violet), var(--fr-coral)) !important;
    color: {THEME["button_text"]} !important;
    min-width: 148px !important;
    white-space: nowrap !important;
    box-shadow: 0 16px 34px {hex_to_rgba(THEME["cyan"], 0.20)} !important;
}}

.stButton > button:hover {{
    background: linear-gradient(90deg, var(--fr-mint), var(--fr-cyan), var(--fr-amber)) !important;
    color: {THEME["button_text"]} !important;
}}

.fr-output-body {{
    color: var(--fr-text) !important;
}}

.streamlit-expanderHeader,
.streamlit-expanderContent {{
    background: var(--fr-panel) !important;
    border-color: {hex_to_rgba(THEME["line_bright"], 0.52)} !important;
    color: var(--fr-muted) !important;
}}

#finrisk-loader {{
    background: var(--fr-bg) !important;
}}

#finrisk-loader .logo {{
    font-family: 'Manrope', sans-serif !important;
}}

::-webkit-scrollbar-track {{ background: var(--fr-bg); }}
::-webkit-scrollbar-thumb {{ background: var(--fr-line-bright); }}
::-webkit-scrollbar-thumb:hover {{ background: var(--fr-cyan); }}
</style>
""", unsafe_allow_html=True)

# Loading screen with lightweight particle animation.
st.markdown("""
<div id="finrisk-loader">
    <canvas id="particle-canvas"></canvas>
    <div class="logo gold-shimmer">FinRisk Nexus</div>
    <div class="tagline">Calibrating market signals</div>
    <div class="bar-track"><div class="bar-fill"></div></div>
</div>
<script>
(function(){
    const canvas = document.getElementById('particle-canvas');
    if(!canvas) return;
    const ctx = canvas.getContext('2d');
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    const pts = Array.from({length:55},()=>({
        x: Math.random()*canvas.width,
        y: Math.random()*canvas.height,
        r: Math.random()*1.4+0.3,
        dx:(Math.random()-0.5)*0.35,
        dy:(Math.random()-0.5)*0.35,
        a: Math.random()*0.4+0.1
    }));
    function frame(){
        ctx.clearRect(0,0,canvas.width,canvas.height);
        pts.forEach(p=>{
            ctx.beginPath();
            ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
            ctx.fillStyle=`rgba(46,232,255,${p.a})`;
            ctx.fill();
            p.x+=p.dx; p.y+=p.dy;
            if(p.x<0||p.x>canvas.width)  p.dx*=-1;
            if(p.y<0||p.y>canvas.height) p.dy*=-1;
        });
        for(let i=0;i<pts.length;i++){
            for(let j=i+1;j<pts.length;j++){
                const d=Math.hypot(pts[i].x-pts[j].x,pts[i].y-pts[j].y);
                if(d<130){
                    ctx.beginPath();
                    ctx.moveTo(pts[i].x,pts[i].y);
                    ctx.lineTo(pts[j].x,pts[j].y);
                    ctx.strokeStyle=`rgba(61,255,162,${0.08*(1-d/130)})`;
                    ctx.lineWidth=0.5;
                    ctx.stroke();
                }
            }
        }
        const loader=document.getElementById('finrisk-loader');
        if(loader && getComputedStyle(loader).visibility!=='hidden') requestAnimationFrame(frame);
    }
    frame();
})();
</script>
""", unsafe_allow_html=True)

# Shared Plotly theme for risk charts.
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor=THEME["chart_plot"],
    font=dict(family='JetBrains Mono, monospace', color=THEME["muted"], size=11),
    title_font=dict(family='Manrope, sans-serif', color=THEME["text"], size=17),
    xaxis=dict(
        gridcolor=hex_to_rgba(THEME["line_bright"], 0.34), gridwidth=0.5,
        linecolor=THEME["line"], tickcolor=THEME["line"],
        tickfont=dict(color=THEME["muted"], size=10),
        zerolinecolor=hex_to_rgba(THEME["line_bright"], 0.48)
    ),
    yaxis=dict(
        gridcolor=hex_to_rgba(THEME["line_bright"], 0.34), gridwidth=0.5,
        linecolor=THEME["line"], tickcolor=THEME["line"],
        tickfont=dict(color=THEME["muted"], size=10),
        zerolinecolor=hex_to_rgba(THEME["line_bright"], 0.48)
    ),
    margin=dict(l=16, r=16, t=48, b=16),
    legend=dict(
        bgcolor=THEME["panel"],
        bordercolor=THEME["line"],
        borderwidth=1,
        font=dict(color=THEME["muted"], size=10)
    ),
    hoverlabel=dict(
        bgcolor=THEME["hover_bg"],
        bordercolor=THEME["cyan"],
        font=dict(color=THEME["text"], family='JetBrains Mono, monospace', size=11)
    ),
    transition=dict(
        duration=800,
        easing='cubic-in-out'
    )
)

GOLD       = THEME["cyan"]
GOLD_DIM   = THEME["muted"]
RED        = THEME["coral"]
GREEN      = THEME["mint"]
AMBER      = THEME["amber"]
VIOLET     = THEME["violet"]
BG_CARD    = THEME["panel"]
BORDER     = THEME["line"]
CHART_TEXT = THEME["text"]
BAR_BORDER = hex_to_rgba(THEME["text"], 0.34)
CYAN_FILL  = hex_to_rgba(GOLD, 0.12 if not is_light_theme else 0.16)
AMBER_FILL = hex_to_rgba(AMBER, 0.12 if not is_light_theme else 0.18)
RED_BAND   = 0.10 if not is_light_theme else 0.14
AMBER_BAND = 0.09 if not is_light_theme else 0.13
GREEN_BAND = 0.08 if not is_light_theme else 0.12

def render_html_text(value, max_chars=None):
    text = "" if value is None else str(value)
    if max_chars is not None:
        text = text[:max_chars]
    return html.escape(text).replace("\n", "<br>")

def render_page_header(eyebrow, title, subtitle, chips):
    chip_html = "".join(
        f"<span class='fr-chip' style='--chip-color:{color}'>{html.escape(label)}</span>"
        for label, color in chips
    )
    st.markdown(f"""
    <div class='fr-hero scan-container fade-up-1'>
        <div class='scan-line'></div>
        <div class='fr-eyebrow'>{html.escape(eyebrow)}</div>
        <div class='fr-title cursor'>{html.escape(title)}</div>
        <div class='fr-subtitle'>{html.escape(subtitle)}</div>
        <div class='fr-chip-row'>{chip_html}</div>
    </div>
    """, unsafe_allow_html=True)

def render_section_label(label):
    st.markdown(f"<div class='fr-section-label'>{html.escape(label)}</div>", unsafe_allow_html=True)

def render_metric_grid(metrics, variant=None):
    grid_class = "fr-metric-grid"
    if variant:
        grid_class += f" fr-metric-grid--{html.escape(str(variant))}"
    cards = "".join(
        (
            f"<div class='fr-metric-card' style='--accent:{html.escape(str(color))}'>"
            f"<div class='fr-metric-label'>{html.escape(str(label))}</div>"
            f"<div class='fr-metric-value{' fr-metric-value--compact' if len(str(value)) > 4 else ''}'>"
            f"{html.escape(str(value))}</div>"
            "</div>"
        )
        for label, value, color in metrics
    )
    st.markdown(f"<div class='{grid_class}'>{cards}</div>", unsafe_allow_html=True)

def render_footer():
    st.markdown(f"""
    <div class='fr-footer' role='contentinfo'>
        <div class='fr-footer-grid'>
            <div>
                <div class='fr-footer-title'>FinRisk Nexus</div>
                <div class='fr-footer-note'>Copyright (c) {html.escape(COPYRIGHT_YEAR)} {html.escape(AUTHOR_NAME)}. All rights reserved.</div>
            </div>
            <div>
                Made by {html.escape(AUTHOR_NAME)} |
                <a href='{html.escape(AUTHOR_LINKEDIN)}' target='_blank' rel='noopener noreferrer'>LinkedIn</a>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Repository paths shared by the database, vector store, and model loaders.
DB_PATH     = str(BASE_DIR / "data" / "financial_warehouse.duckdb")
CHROMA_PATH = str(BASE_DIR / "data" / "chroma_db")
MODEL_PATH  = str(BASE_DIR / "models" / "xgboost_risk_model.pkl")
SCALER_PATH = str(BASE_DIR / "models" / "scaler.pkl")

# Cached resource loaders keep Streamlit reruns fast.
@st.cache_resource
def load_db():
    return duckdb.connect(DB_PATH, read_only=True)

@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

@st.cache_resource
def load_rag_chain():
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured. Add GROQ_API_KEY=your_key to the repo-root .env file or Streamlit secrets.")

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )
    prompt_template = """You are a senior financial risk analyst.
Use the following SEC filing excerpts to answer the question with precision.
Always cite which company and filing date the information comes from.
If information is insufficient, state that clearly.

SEC Filing Context:
{context}

Analyst Query: {question}

Analysis:"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # Groq handles generation after retrieval supplies filing excerpts.
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.1,
        max_tokens=1024,
        api_key=groq_api_key,
    )

    def format_docs(docs):
        return "\n\n".join([
            f"[{doc.metadata['ticker']} | {doc.metadata['filing_date']}]\n{doc.page_content}"
            for doc in docs
        ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever

# Sidebar navigation and theme controls.
with st.sidebar:
    st.markdown(f"""
    <div class='fr-sidebar-brand'>
        <div class='fr-sidebar-title'><span>FinRisk</span> Nexus</div>
        <div class='fr-sidebar-subtitle'>portfolio risk lab</div>
        <div class='fr-sidebar-rule'></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='fr-theme-label'>Visual theme</div>", unsafe_allow_html=True)
    st.segmented_control(
        "",
        ["Dark", "Light"],
        key="theme_mode",
        label_visibility="collapsed",
    )
    st.markdown(
        f"<div class='fr-active-theme'>Active: <span>{html.escape(theme_mode)}</span> mode</div>",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "",
        ["DASHBOARD", "AI ANALYST", "EQUITY LENS"],
        key="page_nav",
        label_visibility="collapsed"
    )

    st.markdown(f"""
    <div class='fr-stack'>
        signal model / filing memory<br>
        risk scorecards / equity lens<br>
        explainable ml / retrieval qa
    </div>
    <div class='fr-author-mini'>
        Made by
        <strong>{html.escape(AUTHOR_NAME)}</strong>
        <a href='{html.escape(AUTHOR_LINKEDIN)}' target='_blank' rel='noopener noreferrer'>LinkedIn profile</a>
    </div>
    """, unsafe_allow_html=True)

# Page 1 - Dashboard
# Original risk dashboard section made by Vraj Patel.
# LinkedIn: https://www.linkedin.com/in/vraj-patel-585902235
if page == "DASHBOARD":

    render_page_header(
        "Portfolio signal board",
        "Risk Dashboard",
        "Ranks a curated 10-name equity universe with rolling volatility, return momentum, and calibrated downside-risk scoring.",
        [("custom ticker sequence", GOLD), ("15,010 training labels", GREEN), ("0.6799 ROC-AUC", AMBER)],
    )

    try:
        con = load_db()

        latest = con.execute("""
            SELECT ticker, date, close, risk_score, risk_category, volatility_30d
            FROM risk_scores
            WHERE date = (SELECT MAX(date) FROM risk_scores)
            ORDER BY ticker
        """).df()
        latest = order_by_ticker_sequence(latest)

        high   = len(latest[latest['risk_category'] == 'High Risk'])
        medium = len(latest[latest['risk_category'] == 'Medium Risk'])
        low    = len(latest[latest['risk_category'] == 'Low Risk'])
        avg_score = latest['risk_score'].mean()

        render_metric_grid([
            ("High Risk", high, RED),
            ("Medium Risk", medium, AMBER),
            ("Low Risk", low, GREEN),
            ("Avg Score", f"{avg_score:.2f}", GOLD),
        ])

        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

        colors = latest['risk_category'].map({
            'High Risk':   RED,
            'Medium Risk': AMBER,
            'Low Risk':    GREEN
        })

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=latest['ticker'],
            y=latest['risk_score'].round(2),
            marker=dict(color=colors, line=dict(color=BAR_BORDER, width=0.7)),
            text=[f"{v:.2f}" for v in latest['risk_score']],
            textposition='outside',
            textfont=dict(family='JetBrains Mono, monospace', size=10, color=CHART_TEXT),
            hovertemplate="<b>%{x}</b><br>Risk score: %{y:.2f}<extra></extra>",
        ))
        fig.add_hline(y=0.6, line_dash="dot", line_color=AMBER, line_width=1,
                      annotation_text="MEDIUM THRESHOLD",
                      annotation_font=dict(size=9, color=AMBER, family='JetBrains Mono, monospace'))
        fig.add_hline(y=0.3, line_dash="dot", line_color=GREEN, line_width=1,
                      annotation_text="LOW THRESHOLD",
                      annotation_font=dict(size=9, color=GREEN, family='JetBrains Mono, monospace'))
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title="CURRENT RISK SCORES - TRACKED EQUITY UNIVERSE",
            yaxis_range=[0, 1.1],
            showlegend=False,
            height=380,
            bargap=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"""
        <div class='fr-legend' style='margin-bottom:24px;'>
            <span style='--chip-color:{RED}'>High risk &gt; 0.60</span>
            <span style='--chip-color:{AMBER}'>Medium risk 0.30-0.60</span>
            <span style='--chip-color:{GREEN}'>Low risk &lt; 0.30</span>
        </div>
        """, unsafe_allow_html=True)

        render_section_label("Risk scorecard")

        display_df = latest[['ticker','close','risk_score','risk_category','volatility_30d']].copy()
        display_df.columns = ['TICKER', 'PRICE ($)', 'RISK SCORE', 'CATEGORY', '30D VOLATILITY']
        display_df['PRICE ($)'] = display_df['PRICE ($)'].round(2)
        display_df['RISK SCORE'] = display_df['RISK SCORE'].round(4)
        display_df['30D VOLATILITY'] = display_df['30D VOLATILITY'].round(4)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Database error: {e}")

# Page 2 - AI Analyst
# Original filing-grounded analyst section made by Vraj Patel.
# LinkedIn: https://www.linkedin.com/in/vraj-patel-585902235
elif page == "AI ANALYST":

    render_page_header(
        "Filing-memory analyst",
        "AI Risk Analyst",
        "Ask filing-grounded risk questions over the indexed 10-K corpus and inspect the evidence behind each answer.",
        [("1,982 filing chunks", GOLD), ("top-5 evidence", VIOLET), ("citation-first answers", GREEN)],
    )

    render_section_label("Sample queries")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class='query-card' style='--accent:{RED}'>
            Trace Tesla's battery, pricing, and supply-chain risk themes.
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class='query-card' style='--accent:{GOLD}'>
            Compare JPMorgan credit controls against Bank of America disclosures.
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class='query-card' style='--accent:{AMBER}'>
            Which filings flag inflation, rates, or margin pressure most clearly?
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    render_section_label("Enter analyst query")

    question = st.text_input(
        "",
        placeholder="e.g. Where does Apple disclose supply-chain concentration risk?",
        label_visibility="collapsed"
    )

    col_btn, col_space = st.columns([1.4, 3.6])
    with col_btn:
        submit = st.button("ANALYZE", type="primary")

    if submit and question:
        with st.spinner("Retrieving filing evidence..."):
            try:
                chain, retriever = load_rag_chain()
                answer  = chain.invoke(question)
                sources = retriever.invoke(question)
                answer_html = render_html_text(answer)

                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class='fr-output' style='--accent:{GREEN}'>
                    <div class='fr-output-title'>Analysis output</div>
                    <div class='fr-output-body'>{answer_html}</div>
                </div>
                """, unsafe_allow_html=True)

                render_section_label("Source documents")

                for doc in sources:
                    ticker = doc.metadata['ticker']
                    date   = doc.metadata['filing_date']
                    excerpt = render_html_text(doc.page_content, max_chars=600)
                    with st.expander(f"{ticker} | 10-K | {date}"):
                        st.markdown(f"""
                        <div style='font-family:"JetBrains Mono",monospace; font-size:11px; color:var(--fr-muted); line-height:1.7;'>
                            {excerpt}...
                        </div>
                        """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Analysis failed: {e}")

# Page 3 - Equity Lens
# Original single-equity analysis section made by Vraj Patel.
# LinkedIn: https://www.linkedin.com/in/vraj-patel-585902235
elif page == "EQUITY LENS":

    render_page_header(
        "Single-stock deep dive",
        "Equity Lens",
        "Inspect price movement, model risk trajectory, rolling volatility, and return distribution for one tracked equity.",
        [("price history", GOLD), ("risk trajectory", RED), ("volatility surface", AMBER)],
    )

    tickers = TICKER_SEQUENCE

    render_section_label("Select equity")

    ticker = st.selectbox("", tickers, label_visibility="collapsed")

    try:
        con = load_db()
        df = con.execute("""
            SELECT date, close, daily_return, volatility_30d, risk_score, risk_category
            FROM risk_scores
            WHERE ticker = ?
            ORDER BY date
        """, [ticker]).df()

        if df.empty:
            st.warning(f"No risk-score history found for {ticker}.")
            st.stop()

        latest_row = df.iloc[-1]
        cat        = str(latest_row['risk_category'])
        score      = latest_row['risk_score']
        price      = latest_row['close']
        vol        = latest_row['volatility_30d']

        cat_color = {'High Risk': RED, 'Medium Risk': AMBER, 'Low Risk': GREEN}.get(cat, GOLD)

        st.markdown(f"""
                <div class='fr-equity-card' style='--accent:{cat_color}'>
            <div>
                <div class='fr-equity-symbol'>{ticker}</div>
                <div class='fr-equity-meta'>tracked equity universe / model coverage</div>
            </div>
            <div style='text-align:right;'>
                <div class='fr-equity-price'>${price:.2f}</div>
                <div class='fr-equity-risk' style='color:{cat_color};'>{cat.upper()} / {score:.3f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        render_metric_grid([
            ("Risk Score", f"{score:.3f}", cat_color),
            ("Category", cat.upper().replace(' RISK', ''), cat_color),
            ("30D Vol", f"{vol:.4f}", AMBER),
            ("Last Close", f"${price:.2f}", GOLD),
        ], variant="roomy")

        st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=df['date'], y=df['close'].round(2),
            mode='lines', name='Close Price',
            line=dict(color=GOLD, width=2.4),
            fill='tozeroy', fillcolor=CYAN_FILL,
            hovertemplate="<b>%{x}</b><br>Close: $%{y:.2f}<extra></extra>",
        ))
        fig1.update_layout(**PLOTLY_LAYOUT, title=f"{ticker} - PRICE HISTORY",
                           height=280, showlegend=False, yaxis_title="USD")
        st.plotly_chart(fig1, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=df['date'], y=df['risk_score'].round(4),
                mode='lines', name='Risk Score',
                line=dict(color=RED, width=2.4),
                hovertemplate="<b>%{x}</b><br>Risk score: %{y:.4f}<extra></extra>",
            ))
            fig2.add_hrect(y0=0.6, y1=1.0, fillcolor=RED,   opacity=RED_BAND, line_width=0)
            fig2.add_hrect(y0=0.3, y1=0.6, fillcolor=AMBER,  opacity=AMBER_BAND, line_width=0)
            fig2.add_hrect(y0=0.0, y1=0.3, fillcolor=GREEN,  opacity=GREEN_BAND, line_width=0)
            fig2.add_hline(y=0.6, line_dash="dot", line_color=AMBER, line_width=0.8)
            fig2.add_hline(y=0.3, line_dash="dot", line_color=GREEN, line_width=0.8)
            fig2.update_layout(**PLOTLY_LAYOUT, title="RISK SCORE TRAJECTORY",
                               height=260, showlegend=False, yaxis_range=[0, 1])
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(
                x=df['date'], y=df['volatility_30d'].round(4),
                mode='lines', name='30D Volatility',
                line=dict(color=AMBER, width=2.4),
                fill='tozeroy', fillcolor=AMBER_FILL,
                hovertemplate="<b>%{x}</b><br>30D volatility: %{y:.4f}<extra></extra>",
            ))
            fig3.update_layout(**PLOTLY_LAYOUT, title="30-DAY ROLLING VOLATILITY",
                               height=260, showlegend=False)
            st.plotly_chart(fig3, use_container_width=True)

        fig4 = go.Figure()
        fig4.add_trace(go.Histogram(
            x=df['daily_return'].dropna().round(4),
            nbinsx=60,
            marker=dict(color=VIOLET, line=dict(color=BAR_BORDER, width=0.3)),
            name='Daily Return',
            hovertemplate="Return: %{x:.4f}<br>Days: %{y}<extra></extra>",
        ))
        fig4.update_layout(**PLOTLY_LAYOUT, title=f"{ticker} - DAILY RETURN DISTRIBUTION",
                           height=240, showlegend=False,
                           xaxis_title="Daily Return", yaxis_title="Frequency")
        st.plotly_chart(fig4, use_container_width=True)

    except Exception as e:
        st.error(f"Data error: {e}")

render_footer()

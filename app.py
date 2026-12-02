"""Streamlit app: generates guesstimation trees, groups them by approach and logs the user study."""

import streamlit as st
import graphviz
import statistics
import json
import datetime
import re
import copy
from pathlib import Path
import anthropic
from tree_logic import (generate_trees, compute_value, flag_outliers,
                        semantic_leaf_grouping, canonicalize_tree)

st.set_page_config(
    page_title="Guesstimation Trees",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# base styles; the theme below overrides their colors
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --surface:     rgba(30,36,88,0.55);
    --surface-2:   #232A63;
    --surface-3:   #2B2F70;
    --border:      #3A428C;
    --border-soft: #2C3373;
    --text:        #F5F6FF;
    --muted:       #A9AEDB;
    --accent:    #8B7BFF;
    --grad:        linear-gradient(135deg, #3B82F6 0%, #8B5CF6 55%, #C026D3 100%);
    --lavender:    #C4B5FD;
    --mint:        #34D399;
    --amber:       #FBBF24;
    --coral:       #F87171;
    --radius:      16px;
}

/* ---------- base ---------- */
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.stApp, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(900px 600px at 85% -5%, rgba(168,85,247,0.35) 0%, transparent 60%),
        radial-gradient(800px 600px at 10% 10%, rgba(59,130,246,0.30) 0%, transparent 60%),
        radial-gradient(900px 700px at 60% 100%, rgba(99,102,241,0.25) 0%, transparent 60%),
        linear-gradient(160deg, #0F1A4A 0%, #161245 45%, #24124F 100%) !important;
    background-attachment: fixed !important;
    color: var(--text);
}
[data-testid="stMain"] { background: transparent !important; }
[data-testid="stHeader"] { background: rgba(16,20,60,0.55) !important; backdrop-filter: blur(10px); }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 3.5rem; }
.stApp p, .stApp li, .stApp label, .stApp span, .stMarkdown { color: var(--text); }
h1, h2, h3, h4 { color: var(--text) !important; letter-spacing: -0.02em; font-weight: 700 !important; }
code { background: var(--surface-3) !important; color: var(--lavender) !important; border-radius: 6px; }
[data-testid="stCaptionContainer"], .stCaption, small { color: var(--muted) !important; }
hr { border-color: var(--border-soft) !important; }

/* ---------- hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(60% 120% at 15% 0%, rgba(59,130,246,0.55) 0%, transparent 70%),
        radial-gradient(60% 120% at 90% 10%, rgba(192,38,211,0.45) 0%, transparent 70%),
        linear-gradient(135deg, #1E2A78 0%, #3A1F8F 55%, #5B1E8C 100%);
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0 24px 60px rgba(30,20,90,0.55);
    border-radius: 24px;
    padding: 44px 48px 40px;
    margin-bottom: 32px;
    text-align: center;
}
.hero::before {
    content: '';
    position: absolute;
    left: 50%; top: -60%;
    width: 70%; height: 140%;
    transform: translateX(-50%);
    background: radial-gradient(ellipse, rgba(255,255,255,0.14) 0%, transparent 65%);
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    right: -6%; bottom: -55%;
    width: 38%; height: 120%;
    background: radial-gradient(ellipse, rgba(56,189,248,0.25) 0%, transparent 65%);
    pointer-events: none;
}
.hero-badges {
    position: relative;
    display: flex; justify-content: center; flex-wrap: wrap; gap: 10px 28px;
    margin-bottom: 18px;
}
.stApp .hero-badge { display: inline-flex; align-items: center; gap: 8px; color: #E6E8FF !important; font-size: 0.92rem;
    background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.18);
    padding: 5px 12px; border-radius: 999px; }
.hero-badge .tick {
    width: 16px; height: 16px; border-radius: 50%;
    background: var(--lavender);
    display: inline-flex; align-items: center; justify-content: center;
    color: #3B2A8F !important; font-size: 10px; font-weight: 800;
}
.stApp .hero p.hero-title {
    position: relative;
    font-size: clamp(2.1rem, 4.2vw, 3.4rem) !important;
    font-weight: 700 !important;
    letter-spacing: -0.035em;
    line-height: 1.05 !important;
    color: #FFFFFF !important;
    margin: 0 0 14px 0 !important;
}
.stApp .hero p.hero-sub {
    position: relative;
    color: #D6D9FF !important;
    font-size: 1.02rem !important;
    max-width: 640px;
    margin: 0 auto;
}

/* ---------- inputs ---------- */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-baseweb="select"] > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
}
[data-testid="stTextInput"] input::placeholder { color: var(--muted) !important; opacity: 1 !important; }
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(124,92,255,0.25) !important; }
[data-baseweb="input"], [data-baseweb="base-input"] { background: transparent !important; border: none !important; }
[data-testid="stNumberInput"] button { background: var(--surface-2) !important; color: var(--text) !important; border: 1px solid var(--border) !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--surface-2) !important; }
[data-baseweb="popover"] li { color: var(--text) !important; }
.stApp label, [data-testid="stWidgetLabel"] p { color: #C8C8D0 !important; font-weight: 500; }

/* slider: violet track and thumb */
[data-testid="stSlider"] [role="slider"] { background: #FFFFFF !important; border: 3px solid var(--accent) !important; box-shadow: 0 0 0 4px rgba(124,92,255,0.2); }
[data-testid="stSliderThumbValue"], [data-testid="stSlider"] [data-testid="stThumbValue"] { color: var(--lavender) !important; font-weight: 600; }

/* ---------- buttons ---------- */
button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background: var(--grad) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.6rem !important;
    box-shadow: 0 8px 24px rgba(139,92,246,0.45);
    transition: transform .15s ease, box-shadow .15s ease, background .15s ease;
}
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
    background: var(--grad) !important;
    filter: brightness(1.12);
    transform: translateY(-1px);
    box-shadow: 0 10px 28px rgba(124,92,255,0.45);
}
button[kind="secondary"], [data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button {
    background: var(--surface-2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
}
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover {
    border-color: var(--accent) !important;
    color: #FFFFFF !important;
}
button:disabled { opacity: 0.45 !important; }

/* ---------- cards: expanders, alerts, tabs ---------- */
[data-testid="stExpander"] details, [data-testid="stExpander"] {
    background: var(--surface) !important;
    backdrop-filter: blur(8px);
    border: 1px solid var(--border-soft) !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary { color: var(--text) !important; font-weight: 600; background: transparent !important; }
[data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span { color: var(--text) !important; }
[data-testid="stExpander"] summary:hover { color: var(--lavender) !important; }
[data-testid="stExpanderDetails"] { background: transparent !important; }

[data-testid="stAlert"], [data-testid="stAlertContainer"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    color: var(--text) !important;
}
[data-testid="stAlertContentSuccess"], [data-testid="stAlertContentSuccess"] p { color: var(--mint) !important; }
[data-testid="stAlertContentInfo"], [data-testid="stAlertContentInfo"] p { color: var(--lavender) !important; }
[data-testid="stAlertContentWarning"], [data-testid="stAlertContentWarning"] p { color: var(--amber) !important; }
[data-testid="stAlertContentError"], [data-testid="stAlertContentError"] p { color: var(--coral) !important; }

[data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border-soft); }
[data-baseweb="tab"] { color: var(--muted) !important; border-radius: 10px 10px 0 0; padding: 6px 10px !important; }
[data-baseweb="tab"]:hover { color: var(--text) !important; }
[data-baseweb="tab"][aria-selected="true"] { color: #FFFFFF !important; }
[data-baseweb="tab"][aria-selected="true"] p { color: #FFFFFF !important; font-weight: 600; }
[data-baseweb="tab-highlight"] { background: var(--grad) !important; height: 3px !important; border-radius: 3px; }
[data-baseweb="tab-border"] { background: transparent !important; }

/* ---------- custom blocks ---------- */
.question-box {
    background: linear-gradient(135deg, rgba(59,130,246,0.35) 0%, rgba(139,92,246,0.35) 60%, rgba(192,38,211,0.25) 100%);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: var(--radius);
    padding: 18px 22px;
    margin-bottom: 20px;
    font-size: 1.1rem;
    color: #FFFFFF;
    font-weight: 600;
    letter-spacing: -0.01em;
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #131A52 0%, #1B1352 60%, #261456 100%) !important;
    border-right: 1px solid var(--border-soft);
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-size: 1.05rem !important; color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stTextInput label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: var(--muted) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] { background: rgba(59,130,246,0.18) !important; border-color: rgba(96,165,250,0.45) !important; }

/* sidebar can be hidden: keep the collapse (<<) and expand (>>) arrows always visible */
[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stExpandSidebarButton"] {
    color: var(--lavender) !important;
}

/* ---------- trees ---------- */
/* operator symbols between sibling nodes: Streamlit forces all graphviz text to a small
   size, so the operators get their own, larger size here */
[data-testid="stGraphVizChart"] g.tree-op text {
    font-size: 30px !important;
    font-weight: 600;
    fill: var(--lavender);
}
[data-testid="stGraphVizChart"] { background: transparent !important; }

/* leaf adjustments next to the tree: compact labels, no big gaps */
.adj-hint { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.25rem; }
.adj-label { font-size: 0.85rem; font-weight: 600; line-height: 1.25; margin-top: 0.35rem; color: var(--text); }
.adj-runs { font-size: 0.72rem; color: var(--muted); line-height: 1.6; }
.adj-runs code { font-size: 0.7rem; padding: 0 4px; margin-right: 2px; }
[data-testid="stExpanderDetails"] [data-testid="stSlider"] { margin-top: 0.15rem; margin-bottom: -0.5rem; }
/* summary tree + leaf adjustments: the tree column takes only the tree's own width,
   the adjustments sit right next to it */
div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] [data-testid="stGraphVizChart"]) {
    justify-content: flex-start;
    flex-wrap: nowrap !important;      /* keep the adjustments beside the tree, never below it */
}
div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] [data-testid="stGraphVizChart"])
    > div[data-testid="stColumn"]:first-child {
    flex: 0 1 auto !important;
    width: auto !important;
    min-width: 0 !important;           /* the tree may shrink if the window is narrow */
    max-width: 68%;
}
div[data-testid="stHorizontalBlock"]:has(> div[data-testid="stColumn"] [data-testid="stGraphVizChart"])
    > div[data-testid="stColumn"]:last-child {
    flex: 1 1 300px !important;
    min-width: 280px !important;
    max-width: 560px;
}
/* trees never wider than their column */
[data-testid="stGraphVizChart"] svg { max-width: 100%; height: auto; }

/* ---------- statistics bar: pinned to the screen (top right), stays visible while scrolling ---------- */
.sticky-stats {
    position: fixed;
    top: 4.25rem;
    right: 1.5rem;
    z-index: 1000;
    max-width: min(720px, 70vw);
    display: flex;
    flex-wrap: wrap;
    gap: 6px 22px;
    background: linear-gradient(135deg, rgba(37,58,160,0.85) 0%, rgba(88,40,170,0.85) 100%);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 18px;
    padding: 12px 20px;
    box-shadow: 0 18px 40px rgba(0,0,0,0.55), inset 0 1px 0 rgba(255,255,255,0.04);
}
.ss-item { min-width: 90px; }
.ss-label { font-size: 0.66rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; color: #C7CCFF; }
.ss-value { font-family: 'JetBrains Mono', monospace; font-size: 1.08rem; font-weight: 600; color: #FFFFFF; }
.ss-note { width: 100%; font-size: 0.75rem; color: #C7CCFF; }
.ss-adjusted { color: var(--amber); }

div[data-testid="metric-container"], [data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: var(--radius);
    padding: 18px !important;
}
div[data-testid="metric-container"] label, [data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
div[data-testid="metric-container"] div[data-testid="metric-value"], [data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)

# header
st.markdown("""
<div class="hero">
    <div class="hero-badges">
        <span class="hero-badge"><span class="tick">✓</span>Repeated sampling</span>
        <span class="hero-badge"><span class="tick">✓</span>Decomposition trees</span>
        <span class="hero-badge"><span class="tick">✓</span>Human in the loop</span>
    </div>
    <p class="hero-title">Guesstimation Tree Prototype</p>
    <p class="hero-sub">Run LLMs many times on the same question, compare their decomposition strategies and see where the variance comes from.</p>
</div>
""", unsafe_allow_html=True)


# ── color themes ─────────────────
# The theme overrides the colors of the base style above.
# GC = colors used inside the Graphviz trees for the current theme.
GRAPH_COLORS = {
    "Lavender": {"leaf": "#EEF2FF", "inner": "#F3E8FF", "font": "#1E1B4B", "edge": "#8B7BFF", "op": "#7C3AED", "accent": "#7C3AED"},
}

_LIGHT_COMMON = """
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: var(--text) !important; }
.stApp p, .stApp li, .stApp span, .stMarkdown, .stApp label { color: var(--text); }
h1, h2, h3, h4 { color: var(--text) !important; }
.stApp label, [data-testid="stWidgetLabel"] p { color: #3F3D66 !important; }
[data-testid="stHeader"] { background: rgba(255,255,255,0.65) !important; }
[data-testid="stHeader"] * { color: #3F3D66 !important; }
[data-baseweb="tab"][aria-selected="true"], [data-baseweb="tab"][aria-selected="true"] p { color: #1E1B4B !important; }
[data-testid="stMetricValue"], div[data-testid="metric-container"] div[data-testid="metric-value"] { color: #1E1B4B !important; }
[data-testid="stExpander"] details, [data-testid="stExpander"] { box-shadow: 0 6px 24px rgba(79,70,229,0.08); }
button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover { color: #1E1B4B !important; }
.sticky-stats {
    background: rgba(255,255,255,0.80) !important;
    border: 1px solid #DDD6FE !important;
    box-shadow: 0 18px 40px rgba(79,70,229,0.18) !important;
}
.ss-label, .ss-note { color: #6B6B8F !important; }
.ss-value { color: #1E1B4B !important; }
.question-box {
    background: linear-gradient(135deg, #DBEAFE 0%, #EDE9FE 60%, #FAE8FF 100%) !important;
    border: 1px solid #D8D2FF !important;
    color: #1E1B4B !important;
}
[data-testid="stAlertContentSuccess"], [data-testid="stAlertContentSuccess"] p { color: #047857 !important; }
[data-testid="stAlertContentInfo"], [data-testid="stAlertContentInfo"] p { color: #4338CA !important; }
[data-testid="stAlertContentWarning"], [data-testid="stAlertContentWarning"] p { color: #B45309 !important; }
[data-testid="stAlertContentError"], [data-testid="stAlertContentError"] p { color: #B91C1C !important; }
"""

THEME_CSS = {
    # light: white and lavender, blue-purple accents, colorful hero
    "Lavender": """
:root {
    --surface: #FFFFFF; --surface-2: #F4F1FF; --surface-3: #ECE7FF;
    --border: #DDD6FE; --border-soft: #E9E4FF;
    --text: #1E1B4B; --muted: #6B6B8F; --lavender: #7C3AED;
}
.stApp, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(900px 600px at 90% -10%, rgba(192,132,252,0.30) 0%, transparent 60%),
        radial-gradient(800px 600px at 0% 0%, rgba(96,165,250,0.28) 0%, transparent 60%),
        linear-gradient(160deg, #F5F7FF 0%, #F7F3FF 55%, #FBF2FF 100%) !important;
    background-attachment: fixed !important;
}
[data-testid="stSidebar"] { background: linear-gradient(180deg, #EEF2FF 0%, #F3EEFF 100%) !important; border-right: 1px solid #E4DEFF; }
[data-testid="stSidebar"] [data-testid="stAlert"] { background: #EEF2FF !important; border-color: #C7D2FE !important; }
""" + _LIGHT_COMMON,
}

# sidebar: model, number of runs and participant details
with st.sidebar:
    theme_choice = "Lavender"
    GC = GRAPH_COLORS[theme_choice]
    st.markdown("### ⚙️ Settings")
    model_choice = st.selectbox(
        "Model",
        ["claude-haiku-4-5",  "llama3.3:70b", "qwen2:72b","deepseek-r1:70b",
         "mistral-large:123b"],
        help="Select which LLM to use"
    )
    n_runs = st.slider("Number of runs", min_value=1, max_value=100, value=5)
    st.toggle("📌 Show statistics bar", value=True, key="show_stats_bar",
              help="The bar with mean, median, std dev, min and max pinned to the top right")
    st.markdown("---")
    st.markdown("**Model info**")
    if model_choice.startswith("claude"):
        st.info("☁️ Running via Anthropic API")
    else:
        st.info("🖥️ Running via Ollama (Lichtenberg cluster), no API cost")

    # participant details: each participant has one log file
    st.markdown("---")
    st.markdown("### 🧪 User study log")
    st.text_input("Participant ID", value="P1", key="participant_id",
                  help="Each participant gets one log file: study_logs/<ID>.json")
    st.selectbox("Gender", ["", "female", "male", "diverse", "prefer not to say"],
                 key="participant_gender")
    st.number_input("Age", min_value=0, max_value=120, value=0, step=1, key="participant_age")

# theme colors, injected after the base style so they take precedence
st.markdown(f"<style>{THEME_CSS[theme_choice]}</style>", unsafe_allow_html=True)

question = st.text_input(
    "Guesstimation question",
    placeholder="e.g. How many smartphone users are there in Dhaka?"
)

run_button = st.button("▶  Run", type="primary", use_container_width=False)


# ── user study log ───────────────────────────────────────────────────────────
# Every UI change is appended to the participant's log, which is written to
# study_logs/<participant>.json immediately. One entry per question (one batch).
LOG_DIR = Path(__file__).parent / "study_logs"


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _log_path():
    pid = (st.session_state.get("participant_id") or "unnamed").strip() or "unnamed"
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in pid)
    return LOG_DIR / f"{safe}.json"


def get_study_log():
    """The log of the current participant (loaded from its file if it already exists)."""
    path = _log_path()
    if st.session_state.get("_log_file") != str(path):
        log = None
        if path.exists():
            try:
                log = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                log = None
        if log and log.get("questions") and "details" in log["questions"][0]:
            log = {"created": log.get("created", _now()),
                   "participant": log.get("participant", {}),
                   "questions": [{"question": q["question"], "model": q["model"],
                                  "started": q["details"]["started"], **q["details"]}
                                 for q in log["questions"]]}
        st.session_state["study_log"] = log or {"created": _now(), "questions": []}
        st.session_state["_log_file"] = str(path)
    return st.session_state["study_log"]


def _fmt(v):
    """Readable number: thousands separators for large values, 4 significant digits otherwise."""
    if v is None:
        return "-"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def _mmss(seconds):
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def _runs_text(runs):
    return ("run " if len(runs) == 1 else "runs ") + ", ".join(str(n) for n in runs)


def _describe(e):
    """One readable line per change."""
    when, a = _mmss(e.get("seconds_since_start", 0)), e["action"]
    if a == "change_leaf":
        text = f"Changed '{e.get('leaf')}' from {_fmt(e.get('previous_value'))} to {_fmt(e.get('new_value'))}"
        if e.get("previous_value") != e.get("model_value"):
            text += f" (model's value: {_fmt(e.get('model_value'))})"
        return f"{when}  {text}, in {_runs_text(e.get('runs', []))}"
    labels = {"remove_tree": "Removed a summary tree", "restore_tree": "Restored a summary tree",
              "remove_run": "Removed", "restore_run": "Restored",
              "restore_all": "Restored all removed runs", "reset_leaves": "Reset the leaf values of a tree"}
    if a in ("remove_run", "restore_run"):
        line = f"{when}  {labels[a]} {_runs_text(e.get('runs', []))}"
    else:
        line = f"{when}  {labels.get(a, a)} ({_runs_text(e.get('runs', []))})"
    if e.get("removed"):
        # one indented line per removed run: its estimate and its leaves
        def _est(d):
            if d.get("model_estimate") is not None and d["estimate"] is not None \
                    and abs(d["estimate"] - d["model_estimate"]) > 1e-9 * max(1.0, abs(d["model_estimate"])):
                return f"estimate {_fmt(d['estimate'])}, model {_fmt(d['model_estimate'])}"
            return f"estimate {_fmt(d['estimate'])}"
        return [line] + [f"        run {d['run']} ({_est(d)}): {d['formula']}" for d in e["removed"]]
    return line


def _readable_question(q):
    final = q.get("final") or {}
    model_est = final.get("model_mean")
    if model_est is None:
        vals = [r["answer"] for r in q["model_runs"]
                if r.get("answer") and r["answer"] > 0 and not r["failed"] and not r["outlier"]]
        model_est = statistics.mean(vals) if vals else None
    part_est = final.get("estimate_mean", model_est)
    diff = (f"{(part_est / model_est - 1) * 100:+.1f}%"
            if model_est and part_est else "-")
    details = {k: v for k, v in q.items() if k not in ("question", "model")}
    return {
        "question": q["question"],
        "model": q["model"],
        "started": q["started"].replace("T", " "),
        "model_estimate": round(model_est) if model_est is not None else None,
        "participant_estimate": round(part_est) if part_est is not None else None,
        "difference": diff,
        "removed_runs": final.get("removed_runs", []),
        "what_the_participant_did": [line for e in q["events"]
                                     for line in (lambda d: d if isinstance(d, list) else [d])(_describe(e))]
                                    or ["no changes"],
        "details": details,
    }


def readable_log():
    """The log as it is written to the file: a short summary per question at the top,
    the raw data for the analysis under 'details'."""
    log = get_study_log()
    # values from the sidebar; if a field is left empty, keep what the file already had
    stored = log.get("participant") or {}
    return {
        "participant": {
            "id": st.session_state.get("participant_id", ""),
            "gender": st.session_state.get("participant_gender") or stored.get("gender", ""),
            "age": st.session_state.get("participant_age") or stored.get("age"),
        },
        "how_to_read": ("One entry per question. model_estimate = mean of the model's runs; "
                        "participant_estimate = mean after the participant's changes. "
                        "what_the_participant_did lists every change (minutes:seconds after the "
                        "question started). details = raw data for the analysis."),
        "created": log.get("created"),
        "updated": _now(),
        "questions": [_readable_question(q) for q in log["questions"]],
    }


def save_study_log():
    LOG_DIR.mkdir(exist_ok=True)
    _log_path().write_text(json.dumps(readable_log(), indent=2, ensure_ascii=False, default=str),
                           encoding="utf-8")


def _current_entry():
    log = get_study_log()
    return log["questions"][-1] if log["questions"] else None


def save_full_run(question, model, batch_started, result):
    """Append one finished run (answer, tree, thinking, attempts) to
    study_logs/<participant>_runs.jsonl right away, one JSON object per line, so the
    full runs survive a reload of the page or a lost connection during a batch."""
    try:
        LOG_DIR.mkdir(exist_ok=True)
        path = _log_path().with_name(_log_path().stem + "_runs.jsonl")
        record = {"question": question, "model": model, "batch_started": batch_started,
                  "saved": _now(), **result}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as e:
        print(f"Could not save full run: {e}")


def log_new_question(question, model, results):
    """Called once when a batch is run: starts a new entry for this question."""
    log = get_study_log()
    log["questions"].append({
        "question": question,
        "model": model,
        "started": _now(),
        "model_runs": [{"run": r["run"], "answer": r.get("answer"),
                        "failed": bool(r.get("failed")), "outlier": bool(r.get("outlier"))}
                       for r in results],
        "events": [],
        "final": None,
    })
    save_study_log()


def log_event(action, **details):
    entry = _current_entry()
    if entry is None:
        return
    started = datetime.datetime.fromisoformat(entry["started"])
    entry["events"].append({
        "time": _now(),
        "seconds_since_start": round((datetime.datetime.now() - started).total_seconds()),
        "action": action,
        **details,
    })
    save_study_log()


def leaf_at_path(node, path):
    for i in path:
        children = node.get("children") or []
        if i >= len(children):
            return None
        node = children[i]
    return node


def update_final_state(results, deselected, answers):
    """Stores the current outcome of the question (estimate after all changes); the file
    is only rewritten when something actually changed."""
    entry = _current_entry()
    if entry is None:
        return
    original = [r["answer"] for r in results
                if r["run"] not in deselected and r.get("answer") and r["answer"] > 0
                and not r.get("failed") and not r.get("outlier")]
    adjusted = {}
    for rn, adj in st.session_state.get("leaf_adjustments", {}).items():
        if not adj or rn in deselected:
            continue
        r = next((x for x in results if x["run"] == rn), None)
        root = (r or {}).get("tree", {}) or {}
        root = root.get("root") if isinstance(root, dict) else None
        items = []
        for path, value in adj.items():
            leaf = leaf_at_path(root, path) if root else None
            items.append({"path": list(path),
                          "question": (leaf or {}).get("question"),
                          "model_value": (leaf or {}).get("value"),
                          "new_value": value})
        adjusted[str(rn)] = items
    final = {
        "estimate_mean": statistics.mean(answers) if answers else None,
        "estimate_median": statistics.median(answers) if answers else None,
        "n_valid_runs": len(answers),
        "model_mean": statistics.mean(original) if original else None,
        "removed_runs": sorted(deselected),
        "adjusted_leaves": adjusted,
    }
    if entry.get("final") != json.loads(json.dumps(final, default=str)):
        entry["final"] = final
        entry["final_updated"] = _now()
        save_study_log()


# operators drawn between sibling nodes and in formulas, as math symbols
OP_SYMBOLS = {"*": "×", "/": "÷", "+": "+", "-": "−"}


def tree_formula(node, original=None, top=True):
    """The tree as one readable line, e.g. 'Days in a year = 365 × (Minutes per day = 200)'.
    A leaf the participant changed shows the model's value too: '= 200 (model: 180)'."""
    children = node.get("children") or []
    orig_children = (original or {}).get("children") or []
    if not children:
        text = f"{node.get('question', '?')} = {_fmt(node.get('value'))}"
        if original is not None and original.get("value") != node.get("value"):
            text += f" (model: {_fmt(original.get('value'))})"
        return text
    parts = []
    for i, c in enumerate(children):
        op = c.get("operation")
        text = tree_formula(c, orig_children[i] if i < len(orig_children) else None, top=False)
        parts.append(text if i == 0 or not op else f"{OP_SYMBOLS.get(op, op)} {text}")
    inner = " ".join(parts)
    return inner if top else f"({inner})"


def describe_runs(nums):
    """For the log: estimate and leaves of each run as currently shown (including the
    participant's leaf changes), so a removed tree can be read later."""
    adj_all = st.session_state.get("leaf_adjustments", {})
    out = []
    for r in st.session_state.get("results", []):
        if r["run"] not in nums or not (r.get("tree") or {}).get("root"):
            continue
        root = r["tree"]["root"]
        if adj_all.get(r["run"]):
            root = apply_leaf_overrides_by_path(root, adj_all[r["run"]])
        leaves = [{"question": leaf.get("question"), "value": leaf.get("value"),
                   "model_value": leaf_at_path(r["tree"]["root"], path).get("value")}
                  for path, leaf in get_leaves_with_paths(root)]
        out.append({"run": r["run"], "strategy": r.get("strategy_name"),
                    "estimate": compute_value(root), "model_estimate": r.get("answer"),
                    "formula": tree_formula(root, r["tree"]["root"]), "leaves": leaves})
    return out


# button callbacks: change the analysis and log the change
def remove_runs(nums, what="run"):
    st.session_state.setdefault("deselected_runs", set()).update(nums)
    log_event(f"remove_{what}", runs=sorted(nums), removed=describe_runs(set(nums)))


def restore_runs(nums, what="run"):
    st.session_state.setdefault("deselected_runs", set()).difference_update(nums)
    log_event(f"restore_{what}", runs=sorted(nums))


def restore_all_runs():
    nums = sorted(st.session_state.get("deselected_runs", set()))
    st.session_state["deselected_runs"] = set()
    log_event("restore_all", runs=nums)


# wrap text into lines of at most max_chars characters
def wrap_text(text, max_chars=30):
    words = text.split()
    lines, current = [], ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current = (current + " " + word).strip()
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)


# format a number: 4 significant digits below 1, at most 2 decimals below 100,
# thousands separators above
def smart_format(v):
    if v == 0:
        return "0"
    elif abs(v) < 1:
        return f"{v:.4g}"
    elif abs(v) < 100:
        formatted = f"{v:.2f}".rstrip('0').rstrip('.')
        return formatted
    else:
        return f"{v:,.0f}"


def build_graphviz_tree(tree: dict) -> graphviz.Digraph:
    # leaf border color by value source
    SOURCE_COLORS = {
        "fact":       "#34D399",
        "estimate":   "#FBBF24",
        "assumption": "#F87171",
        "missing":    "#EF4444",
    }
    dot = graphviz.Digraph(
        graph_attr={
            "rankdir":   "TB",
            "splines":   "line",
            "nodesep":   "0.6",
            "ranksep":   "0.5",
            "bgcolor":   "transparent",
            "fontname":  "Inter",
            "size":      "12,10",
        },
        node_attr={
            "fontname":  "Inter",
            "fontsize":  "11",
            "fixedsize": "false",
            "width":     "2.4",
            "height":    "0.8",
            "fontcolor": GC["font"],
        },
        edge_attr={
            "fontname":  "Inter",
            "fontsize":  "12",
            "fontcolor": GC["accent"],
            "color":     "#2A2A31",
        }
    )

    node_counter = [0]

    def add_node(node, parent_id=None):
        node_id = f"n{node_counter[0]}"
        node_counter[0] += 1
        is_leaf = not node.get("children")
        q = wrap_text(node.get("question", "?"))
        strat = node.get("strategy")
        strat_text = f"\n[{strat}]" if strat else ""
        # merged single-child chain: show the slot the value was originally placed in
        placed = node.get("placed_as")
        strat_text += f"\n(placed as: {wrap_text(placed, 34)})" if placed else ""

        if is_leaf:
            value = node.get("value")
            source = node.get("source", "estimate")
            border = SOURCE_COLORS.get(source, GC["accent"])
            val_str = f"{value:,}" if isinstance(value, (int, float)) and value is not None else "?"
            # leaf: question + value + source type
            label = f"{q}{strat_text}\n\n{val_str}\n{source}"
            dot.node(node_id, label=label, shape="box",
                     style="rounded,filled", fillcolor=GC["leaf"],
                     color=border, penwidth="2.5", fontcolor=GC["font"])
        else:
            computed = compute_value(node)
            # inner node: question + computed value
            computed_str = f"\n\n{smart_format(computed)}" if computed else ""
            label = f"{q}{strat_text}{computed_str}"
            dot.node(node_id, label=label, shape="box",
                     style="rounded,filled", fillcolor=GC["inner"],
                     color=GC["accent"], penwidth="1.5", fontcolor=GC["font"])

        # edge goes from center-bottom of parent to center-top of child
        if parent_id:
            dot.edge(f"{parent_id}:s", f"{node_id}:n", color=GC["edge"], penwidth="2")

        children = node.get("children", [])
        child_ids = []
        for child in children:
            cid = add_node(child, parent_id=node_id)
            child_ids.append((cid, child.get("operation")))

        # put operator symbols (×, +, etc.) between siblings on the same rank
        if len(child_ids) > 1:
            rank_nodes = [child_ids[0][0]]
            for i in range(1, len(child_ids)):
                op = child_ids[i][1]
                if op:
                    op_id = f"op{node_counter[0]}"
                    node_counter[0] += 1
                    dot.node(op_id, label=OP_SYMBOLS.get(str(op), str(op)), shape="plaintext",
                             fontcolor=GC["op"], fontsize="36", fontname="Inter",
                             width="0.4", height="0.4", **{"class": "tree-op"})
                    rank_nodes.append(op_id)
                rank_nodes.append(child_ids[i][0])

            # invisible edges inside rank=same keep everything on one horizontal line
            with dot.subgraph() as s:
                s.attr(rank='same')
                for i in range(len(rank_nodes) - 1):
                    s.edge(rank_nodes[i], rank_nodes[i + 1], style="invis")

        return node_id

    add_node(tree["root"])
    return dot


# step-by-step calculation trace shown in the expander
def build_calc_trace(node):
    lines = []
    if not node.get("children"):
        return lines
    parts = []
    for child in node["children"]:
        val = compute_value(child) if child.get("children") else child.get("value", 0)
        val_str = f"{val:,}" if isinstance(val, (int, float)) else "?"
        op = child.get("operation") or ""
        symbol = OP_SYMBOLS.get(op, op)
        label = child.get("question", "")
        entry = f"{symbol} {val_str} ({label})" if parts else f"{val_str} ({label})"
        parts.append(entry)
    result = compute_value(node)
    lines.append(" ".join(parts) + f" = **{result:,}**")
    for child in node["children"]:
        lines.extend(build_calc_trace(child))
    return lines


def build_summary_tree(node: dict) -> graphviz.Digraph:
    # same as build_graphviz_tree but leaves show the merged mean instead of one value
    dot = graphviz.Digraph(
        graph_attr={
            "rankdir":  "TB",
            "splines":  "line",
            "nodesep":  "0.6",
            "ranksep":  "0.5",
            "bgcolor":  "transparent",
            "fontname": "Inter",
            "size":     "12,10",
        },
        node_attr={"fontname": "Inter", "fontsize": "11", "fontcolor": GC["font"]},
        edge_attr={"fontname": "Inter", "fontsize": "12", "fontcolor": GC["accent"], "color": GC["accent"], "penwidth": "2"}
    )
    node_counter = [0]

    def add_node(n, parent_id=None):
        nid = f"n{node_counter[0]}"
        node_counter[0] += 1
        is_leaf = not n.get("children")
        q = wrap_text(n.get("question", "?"))
        strat = n.get("strategy")
        strat_text = f"\n[{strat}]" if strat else ""
        placed = n.get("placed_as")
        strat_text += f"\n(placed as: {wrap_text(placed, 34)})" if placed else ""

        if is_leaf:
            vr = n.get("value_range")
            if vr and vr["min"] != vr["max"]:
                # the runs used different values, which were averaged → accent border
                val_str = smart_format(vr['mean'])
                border = GC["accent"]
            elif vr:
                # all runs used the same value (also a single-run cluster) → green border
                val_str = smart_format(vr['mean'])
                border = "#34D399"
            else:
                # leaf without a numeric value → amber border
                val_str = smart_format(n.get('value')) if isinstance(n.get('value'), (int, float)) else "?"
                border = "#FBBF24"
            label = f"{q}{strat_text}\n\n{val_str}"
            dot.node(nid, label=label, shape="box", style="rounded,filled",
                     fillcolor=GC["leaf"], color=border, penwidth="2.5", fontcolor=GC["font"])
        else:
            computed = compute_value(n)
            computed_str = f"\n\n{smart_format(computed)}" if computed else ""
            label = f"{q}{strat_text}{computed_str}"
            dot.node(nid, label=label, shape="box", style="rounded,filled",
                     fillcolor=GC["inner"], color=GC["accent"], penwidth="1.5", fontcolor=GC["font"])

        if parent_id:
            dot.edge(f"{parent_id}:s", f"{nid}:n", color=GC["accent"], penwidth="2")

        children = n.get("children", [])
        child_ids = []
        for child in children:
            cid = add_node(child, parent_id=nid)
            child_ids.append((cid, child.get("operation")))

        if len(child_ids) > 1:
            rank_nodes = [child_ids[0][0]]
            for i in range(1, len(child_ids)):
                op = child_ids[i][1]
                if op:
                    op_id = f"op{node_counter[0]}"
                    node_counter[0] += 1
                    dot.node(op_id, label=OP_SYMBOLS.get(str(op), str(op)), shape="plaintext",
                             fontcolor=GC["op"], fontsize="36", fontname="Inter",
                             width="0.4", height="0.4", **{"class": "tree-op"})
                    rank_nodes.append(op_id)
                rank_nodes.append(child_ids[i][0])

            with dot.subgraph() as s:
                s.attr(rank='same')
                for i in range(len(rank_nodes) - 1):
                    s.edge(rank_nodes[i], rank_nodes[i + 1], style="invis")

        return nid

    # handle both full tree dict and bare root node
    add_node(node["root"] if "root" in node else node)
    return dot


def group_trees_by_approach(trees: list, model_name: str) -> dict:
    # group the trees by reasoning approach with one Claude call;
    # returns {group name: [tree indices]}
    summaries = []
    for i, t in enumerate(trees):
        root = t["root"]
        children = [c["question"] for c in root.get("children", [])]
        summaries.append(f"Tree {i}: strategy='{root.get('strategy', 'none')}', children={children}")

    prompt = f"""Group these {len(trees)} estimation trees by reasoning approach.

{chr(10).join(summaries)}

Reply with ONLY a JSON object, nothing else, no markdown, no explanation.
Example: {{"Top-down": [0, 1], "Base rate": [2]}}"""

    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=model_name if model_name.startswith("claude") else "claude-haiku-4-5",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}]
    )
    raw = resp.content[0].text.strip()

    # remove markdown code fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    return clean_grouping(json.loads(raw), len(trees))


def clean_grouping(groups: dict, n: int) -> dict:
    """The LLM's grouping can skip a tree or put one tree into two groups. Make sure every
    tree is in exactly one group: duplicates are kept only in their first group, and any
    tree the LLM left out goes into an extra group, so no valid run is ever missing."""
    seen, clean = set(), {}
    for name, idxs in (groups or {}).items():
        keep = []
        for i in idxs if isinstance(idxs, list) else []:
            try:
                i = int(i)
            except (TypeError, ValueError):
                continue
            if 0 <= i < n and i not in seen:
                seen.add(i)
                keep.append(i)
        if keep:
            clean[str(name)] = keep
    missing = [i for i in range(n) if i not in seen]
    if missing:
        clean["Other approaches"] = missing
    return clean


def strip_qualifiers(q: str) -> str:
    # mechanically remove parenthetical and bracket suffixes before semantic comparison
    # e.g. "Number of laureates (Proportion)" → "Number of laureates"
    q = re.sub(r'\s*\([^)]*\)', '', q)
    q = re.sub(r'\s*\[[^\]]*\]', '', q)
    return q.strip()


def merge_nodes(nodes, run_nums=None):
    # combine same-structure trees by averaging leaf values, store range + all raw values
    # run_nums: optional list of run numbers parallel to nodes, stored per leaf
    base = copy.deepcopy(nodes[0])
    if not base.get("children"):
        pairs = [
            (run_nums[i] if run_nums else None, n.get("value"))
            for i, n in enumerate(nodes)
            if isinstance(n.get("value"), (int, float))
        ]
        if pairs:
            values = [v for _, v in pairs]
            base["value"] = statistics.mean(values)
            base["value_range"] = {
                "min":        min(values),
                "max":        max(values),
                "mean":       statistics.mean(values),
                "values":     values,       # bare list for range arithmetic
                "run_values": pairs,        # [(run_num, value), …] for display
            }
    else:
        new_children = []
        for i in range(len(base.get("children", []))):
            siblings = [n["children"][i] for n in nodes
                        if n.get("children") and i < len(n["children"])]
            if siblings:
                new_children.append(merge_nodes(siblings, run_nums))
        base["children"] = new_children
    return base


def get_leaves_with_paths(node, path=()):
    """Return [(path, leaf)] in depth-first order; path = tuple of child indices from the root.
    Merged cluster trees are built position by position (merge_nodes), so the same path
    points to the corresponding leaf in every run of a cluster."""
    if not node.get("children"):
        return [(path, node)]
    out = []
    for i, child in enumerate(node.get("children", [])):
        out.extend(get_leaves_with_paths(child, path + (i,)))
    return out


def apply_leaf_overrides_by_path(node, overrides, path=()):
    """Deep copy of the tree with leaf values replaced by overrides {path: value}."""
    node = copy.deepcopy(node) if path == () else node
    if not node.get("children"):
        if path in overrides:
            node["value"] = overrides[path]
            if node.get("value_range"):
                node["value_range"]["mean"] = overrides[path]
        return node
    for i, child in enumerate(node.get("children", [])):
        apply_leaf_overrides_by_path(child, overrides, path + (i,))
    return node


def effective_answer(r):
    """The run's answer, recomputed if the user adjusted any of its leaves with a slider."""
    adj = st.session_state.get("leaf_adjustments", {}).get(r["run"])
    if not adj or not r.get("tree") or not r["tree"].get("root"):
        return r.get("answer")
    return compute_value(apply_leaf_overrides_by_path(r["tree"]["root"], adj))


def on_leaf_value_change(changed_key, slider_key, number_key, value_key, run_nums, path, centre,
                         leaf_question=None):
    """Callback of a leaf's slider OR number field (runs before the rerun): copy the new value
    to the other widget, remember it, and store it for every run in the cluster, so the tree,
    Statistics and Estimates per run are recomputed in the same rerun."""
    value = float(st.session_state[changed_key])
    previous = float(st.session_state.get(value_key, centre))
    st.session_state[value_key] = value
    st.session_state[slider_key] = value
    st.session_state[number_key] = value
    adj = st.session_state.setdefault("leaf_adjustments", {})
    for rn in run_nums:
        if abs(value - centre) <= 1e-9 * max(1.0, abs(centre)):
            adj.get(rn, {}).pop(path, None)          # back at the original value: no adjustment
        else:
            adj.setdefault(rn, {})[path] = value
    log_event("change_leaf", leaf=leaf_question, path=list(path), runs=list(run_nums),
              model_value=centre, previous_value=previous, new_value=value,
              widget="slider" if changed_key == slider_key else "number field")


def reset_cluster_sliders(cluster_key, run_nums):
    """Button callback: new slider keys for this cluster (so they start again at the original
    values) and no adjustments for its runs."""
    gens = st.session_state.setdefault("slider_gen", {})
    gens[cluster_key] = gens.get(cluster_key, 0) + 1
    adj = st.session_state.get("leaf_adjustments", {})
    for rn in run_nums:
        adj.pop(rn, None)
    log_event("reset_leaves", runs=list(run_nums))


def get_tree_shape(node):
    children = node.get("children", [])
    if not children:
        return ()
    return tuple(get_tree_shape(c) for c in children)

def get_ordered_leaf_questions(node):
    # return leaf questions in depth-first traversal order
    children = node.get("children", [])
    if not children:
        return [node.get("question", "?")]
    result = []
    for c in children:
        result.extend(get_ordered_leaf_questions(c))
    return result


def cluster_by_structure(results_in_group):
    # two-level grouping:
    #   1. tree shape (no-op leaves removed)
    #   2. canonical leaf questions within each shape group

    # level 1: group by tree shape
    shape_groups = {}
    for r in results_in_group:
        canonical_root = canonicalize_tree(r["tree"]["root"])
        shape = get_tree_shape(canonical_root)
        shape_groups.setdefault(shape, []).append(r)

    output = []
    for shape, group in shape_groups.items():

        # level 2: group by canonical leaf questions
        leaf_lists = [get_ordered_leaf_questions(canonicalize_tree(r["tree"]["root"])) for r in group]

        all_leaf_qs = list(dict.fromkeys(q for qs in leaf_lists for q in qs))
        stripped_map = {q: strip_qualifiers(q) for q in all_leaf_qs}
        unique_stripped = list(dict.fromkeys(stripped_map.values()))
        semantic_norm = semantic_leaf_grouping(unique_stripped)
        full_norm = {q: semantic_norm.get(stripped_map[q], stripped_map[q])
                     for q in all_leaf_qs}

        sub_clusters = {}
        for r, leaf_qs in zip(group, leaf_lists):
            canonical_fp = tuple(full_norm.get(q, strip_qualifiers(q)) for q in leaf_qs)
            sub_clusters.setdefault(canonical_fp, []).append(r)

        for sub_group in sub_clusters.values():
            merged_root = merge_nodes(
                [r["tree"]["root"] for r in sub_group],
                run_nums=[r["run"] for r in sub_group],
            )
            merged_tree = copy.deepcopy(sub_group[0]["tree"])
            merged_tree["root"] = merged_root
            run_nums = [r["run"] for r in sub_group]
            output.append((merged_tree, run_nums))
    return output


# run button pressed → generate trees, save everything to session state
if run_button:
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        # hide the previous results while the new runs are generated
        hide_old = st.empty()
        hide_old.markdown(
            "<style>[data-stale='true'], .sticky-stats,"
            " [data-testid='stLayoutWrapper']:has(> [data-testid='stExpander'] [data-stale='true']),"
            " [data-testid='stExpander']:has([data-stale='true']),"
            " [data-testid='stHorizontalBlock']:has([data-stale='true'])"
            " { display: none !important; }</style>",
            unsafe_allow_html=True)
        progress = st.progress(0, text="Starting runs...")

        with st.spinner(f"Running {n_runs} time(s) with **{model_choice}**..."):
            results = []
            batch_started = _now()
            for i in range(n_runs):
                progress.progress((i) / n_runs, text=f"Run {i+1} of {n_runs}...")
                batch = generate_trees(question, model_name=model_choice, n_runs=1)
                if batch:
                    batch[0]["run"] = i + 1
                    save_full_run(question, model_choice, batch_started, batch[0])
                results.extend(batch)
                progress.progress((i+1) / n_runs, text=f"Completed run {i+1} of {n_runs}")

        progress.empty()
        hide_old.empty()

        results = flag_outliers(results)

        # store the batch; grouping runs at the end of the display section
        st.session_state["results"]           = results
        st.session_state["model_choice"]      = model_choice
        st.session_state["question"]          = question
        st.session_state["tree_groups"]       = None
        st.session_state["grouped_results"]   = None
        st.session_state["grouping_error"]    = None
        st.session_state["_pending_group"]    = True
        st.session_state["deselected_runs"]   = set()   # reset on every new run
        st.session_state["leaf_adjustments"]  = {}      # slider changes belong to one batch only
        st.session_state["slider_gen"]        = {}
        st.session_state["cluster_cache"]     = {}      # clusters are computed once per batch
        for k in [k for k in st.session_state
                  if str(k).startswith("leaf_slider_") or k == "individual_run_tabs"]:
            del st.session_state[k]
        log_new_question(question, model_choice, results)


# ── user study log: file info and download (sidebar) ────────────────────────
# placeholder, filled by render_log_box() after the final estimate is updated
log_box = st.sidebar.container()


def render_log_box():
    _log = get_study_log()
    _info = (st.session_state.get("participant_id"), st.session_state.get("participant_gender"),
             st.session_state.get("participant_age"))
    if _log["questions"] and st.session_state.get("_saved_info") != _info:
        save_study_log()          # participant details changed: write them to the file
    st.session_state["_saved_info"] = _info
    with log_box:
        _n_events = sum(len(q["events"]) for q in _log["questions"])
        st.caption(f"Saving to `{_log_path().relative_to(Path(__file__).parent)}` · "
                   f"{len(_log['questions'])} question(s) · {_n_events} change(s)")
        st.download_button("⬇ Download log",
                           data=json.dumps(readable_log(), indent=2, ensure_ascii=False, default=str),
                           file_name=_log_path().name, mime="application/json",
                           disabled=not _log["questions"])


# ── display ──────────────────────────────────────────────────────────────────
# Outside the run_button block, so it persists across reruns.
# Sections: Statistics, Estimates per run, Summary Trees, Individual Runs.
# ─────────────────────────────────────────────────────────────────────────────

if not st.session_state.get("results"):
    render_log_box()

if st.session_state.get("results"):
    results      = st.session_state["results"]
    question     = st.session_state.get("question", question)
    model_choice = st.session_state.get("model_choice", model_choice)

    # deselected_runs: set of run-numbers the user has removed via ✕
    deselected   = st.session_state.get("deselected_runs", set())
    active_results = [r for r in results if r["run"] not in deselected]

    st.markdown(f'<div class="question-box">❓ {question}</div>', unsafe_allow_html=True)

    # valid answers: positive, not failed, not outliers, not removed;
    # effective_answer() includes leaf changes
    answers = [
        effective_answer(r) for r in active_results
        if r.get("answer") and r["answer"] > 0
           and not r.get("failed")
           and not r.get("outlier")
    ]
    answers = [a for a in answers if a is not None and a > 0]
    n_adjusted = sum(1 for r in active_results
                     if st.session_state.get("leaf_adjustments", {}).get(r["run"]))

    n_total   = len(results)
    n_active  = len(active_results)
    n_valid   = len(answers)
    n_failed  = sum(1 for r in active_results if r.get("failed"))
    n_outlier = sum(1 for r in active_results if r.get("outlier"))
    n_removed = len(deselected)

    status_msg = f"✅ {n_active}/{n_total} runs active · {n_valid} valid · {n_failed} failed · {n_outlier} outliers excluded"
    if n_removed:
        status_msg += f" · {n_removed} manually removed"
    if n_adjusted:
        status_msg += f" · {n_adjusted} with adjusted leaf values"
    st.success(status_msg)

    # always shown (disabled when nothing is removed), so the layout does not shift
    st.button("↩ Restore all removed runs", disabled=not n_removed, on_click=restore_all_runs)

    # keep the outcome of this question (estimate after all changes) up to date in the log
    update_final_state(results, deselected, answers)
    render_log_box()

    # ── 1. Statistics: compact bar pinned to the top right of the screen ─────
    with st.container():
        if answers:
            mean_val = statistics.mean(answers)
            items = [("Mean", mean_val), ("Median", statistics.median(answers))]
            if len(answers) > 1:
                items += [("Std dev", statistics.stdev(answers)),
                          ("Min", min(answers)), ("Max", max(answers))]
            cells = "".join(
                f'<div class="ss-item"><div class="ss-label">{lab}</div>'
                f'<div class="ss-value">{smart_format(val)}</div></div>'
                for lab, val in items
            )
            note = f"📊 {len(answers)} valid runs"
            if n_adjusted:
                original = [r["answer"] for r in active_results
                            if r.get("answer") and r["answer"] > 0
                            and not r.get("failed") and not r.get("outlier")]
                if original:
                    orig_mean = statistics.mean(original)
                    note += (f" · <span class='ss-adjusted'>{n_adjusted} runs with adjusted leaf values · "
                             f"original mean {orig_mean:,.0f} ({mean_val - orig_mean:+,.0f})</span>")
            if st.session_state.get("show_stats_bar", True):
                st.markdown(f'<div class="sticky-stats">{cells}<div class="ss-note">{note}</div></div>',
                            unsafe_allow_html=True)
        else:
            st.caption("No valid estimates to summarise.")

    # ── 2. Estimates per run ──────────────────────────────────────────────────
    with st.expander("🎯 Estimates per run", expanded=True):
        if not active_results:
            st.caption("All runs are removed. Restore a run or a tree to see its estimate.")
        run_tabs = st.tabs([f"Run {r['run']}" for r in active_results]) if active_results else []
        for tab, r in zip(run_tabs, active_results):
            with tab:
                if r.get("failed"):
                    st.metric("Failed", "-")
                    st.caption("No usable estimate")
                elif r.get("outlier"):
                    st.metric(r['strategy_name'], smart_format(r['answer']))
                    st.caption("⚠ flagged as outlier: excluded from statistics")
                elif r["answer"] is not None:
                    eff = effective_answer(r)
                    if eff is not None and abs(eff - r["answer"]) > 1e-9 * max(1.0, abs(r["answer"])):
                        st.metric(r['strategy_name'], f"{eff:,.0f}",
                                  delta=f"{eff - r['answer']:+,.0f} from leaf adjustments",
                                  delta_color="off")
                        st.caption(f"Original model estimate: {r['answer']:,.0f}")
                    else:
                        st.metric(r['strategy_name'], smart_format(r['answer']))
                else:
                    st.error("Error")

    # ── 3. Summary Trees (grouped by approach) ────────────────────────────────
    # while _pending_group is True, a loading message is shown; the grouping at the
    # end of the script fills this section in after a rerun
    with st.expander("🗂 Summary Trees grouped by Approach", expanded=True):
        if st.session_state.get("_pending_group"):
            st.info("⏳ Computing summary trees… see Individual Runs below while you wait.")
        elif st.session_state.get("grouping_error"):
            st.error(f"Grouping failed: {st.session_state['grouping_error']}")
        elif st.session_state.get("tree_groups"):
            groups        = st.session_state["tree_groups"]
            valid_results = st.session_state["grouped_results"]
            _n_in_trees = len({i for idxs in groups.values() for i in idxs})
            st.caption(f"The summary trees contain {_n_in_trees} runs: all valid runs, "
                       f"without outliers and failed runs.")
            group_tabs    = st.tabs(list(groups.keys()))
            for tab, (group_name, indices) in zip(group_tabs, groups.items()):
                with tab:
                    # cluster ALL runs of the group (removed ones too), so a removed tree
                    # keeps its place and can be restored with its ✓ button
                    results_in_group = [valid_results[i] for i in indices if i < len(valid_results)]
                    run_by_num = {r["run"]: r for r in results_in_group}
                    n_active_in_group = sum(1 for r in results_in_group if r["run"] not in deselected)
                    # cluster once per batch: the LLM labels can differ between calls,
                    # so re-clustering on a rerun could regroup the trees
                    _cache = st.session_state.setdefault("cluster_cache", {})
                    _ck = (group_name, tuple(r["run"] for r in results_in_group))
                    if _ck not in _cache:
                        _cache[_ck] = cluster_by_structure(results_in_group)
                    clusters = _cache[_ck]
                    st.caption(f"{n_active_in_group} of {len(results_in_group)} runs active → "
                               f"{len(clusters)} distinct structure(s)")
                    for merged_tree, all_run_nums in clusters:
                        # stable key for this cluster (based on its full run composition)
                        cluster_key = f"{group_name}__{'_'.join(str(n) for n in sorted(all_run_nums))}"
                        run_nums = [n for n in all_run_nums if n not in deselected]   # still active
                        is_removed = not run_nums

                        run_label = ", ".join(f"#{n}" for n in all_run_nums)
                        header_col, x_col, ok_col = st.columns([8, 1, 1])
                        with header_col:
                            if is_removed:
                                st.markdown(f"~~Runs: {run_label}~~ "
                                            f"<span style='color:#8E8E9A'>(removed from the statistics)</span>",
                                            unsafe_allow_html=True)
                            else:
                                n_off = len(all_run_nums) - len(run_nums)
                                extra = f" · {n_off} removed" if n_off else ""
                                st.markdown(f"**Runs: {run_label}** ({len(run_nums)} tree{'s' if len(run_nums) > 1 else ''}{extra})")
                        with x_col:
                            st.button("✕", key=f"remove_cluster_{cluster_key}",
                                      help="Remove this tree (all its runs) from the statistics",
                                      disabled=is_removed,
                                      on_click=remove_runs, args=(list(all_run_nums), "tree"))
                        with ok_col:
                            st.button("✓", key=f"restore_cluster_{cluster_key}",
                                      help="Restore this tree (its runs count in the statistics again)",
                                      disabled=len(run_nums) == len(all_run_nums),
                                      on_click=restore_runs, args=(list(all_run_nums), "tree"))
                        if is_removed:
                            st.markdown("<div style='margin-bottom:0.75rem'></div>", unsafe_allow_html=True)
                            continue
                        if len(run_nums) < len(all_run_nums):
                            # some runs were removed individually: merge only the active ones
                            merged_tree = {**merged_tree, "root": merge_nodes(
                                [run_by_num[n]["tree"]["root"] for n in run_nums], run_nums=run_nums)}

                        def _leaf_range(leaf):
                            """Return (lo, hi, centre, raw_values) for any numeric leaf."""
                            vr = leaf.get("value_range")
                            raw = vr.get("values", []) if vr else []
                            centre = float(vr["mean"] if vr else leaf.get("value", 0))
                            if raw and float(min(raw)) < float(max(raw)):
                                return float(min(raw)), float(max(raw)), centre, raw
                            # all runs agreed or single run → derive a range
                            if centre == 0:
                                lo2, hi2 = 0.0, 1.0
                            elif 0 < centre <= 1.0:
                                lo2, hi2 = 0.0, 1.0   # proportion / rate
                            else:
                                lo2 = max(0.0, centre * 0.25)
                                hi2 = centre * 3.0
                            return lo2, hi2, centre, raw

                        # leaves are addressed by their position (path) in the merged tree, so
                        # two leaves with the same question text never share a slider
                        leaf_specs = []          # (path, leaf, lo, hi, centre, raw, slider_key)
                        # generation counter: "Reset" creates fresh sliders instead of overwriting them
                        gen = st.session_state.setdefault("slider_gen", {}).get(cluster_key, 0)
                        for path, leaf in get_leaves_with_paths(merged_tree["root"]):
                            centre_val = (leaf.get("value_range") or {}).get("mean", leaf.get("value"))
                            if not isinstance(centre_val, (int, float)):
                                continue
                            lo, hi, centre, raw = _leaf_range(leaf)
                            sk = f"leaf_slider_{cluster_key}_g{gen}_{'-'.join(map(str, path))}"
                            leaf_specs.append((path, leaf, lo, hi, centre, raw, sk))

                        overrides = {path: float(st.session_state.get(f"{sk}_v", centre))
                                     for path, _leaf, _lo, _hi, centre, _raw, sk in leaf_specs}

                        # ── build display tree with overrides applied, then render ───────
                        display_root = apply_leaf_overrides_by_path(merged_tree["root"], overrides)
                        display_tree = {**merged_tree, "root": display_root}

                        # tree on the left, leaf adjustments on the right
                        tree_col, adj_col = st.columns([5, 3], gap="medium")
                        with tree_col:
                            st.graphviz_chart(build_summary_tree(display_tree).source,
                                              use_container_width=False)

                        # per-leaf sliders: a change applies to every run in the cluster
                        with adj_col:
                            if leaf_specs:
                                with st.expander("🎛 Adjust leaf values", expanded=False):
                                    st.markdown(
                                        "<div class='adj-hint'>Applies to all runs in this cluster; "
                                        "the statistics update accordingly.</div>",
                                        unsafe_allow_html=True,
                                    )
                                    st.button(
                                        "↺ Reset leaf values",
                                        key=f"reset_{cluster_key}",
                                        on_click=reset_cluster_sliders,
                                        args=(cluster_key, run_nums),
                                    )
                                    for path, leaf, lo, hi, centre, raw_vals, sk in leaf_specs:
                                        q = leaf.get("question", "?")

                                        # run values: "#n value" per run when available
                                        vr2 = leaf.get("value_range") or {}
                                        run_pairs = vr2.get("run_values", [])
                                        if run_pairs and len(run_pairs) > 1:
                                            chips = " ".join(
                                                f"<code>#{rn} {smart_format(v)}</code>"
                                                if rn is not None else f"<code>{smart_format(v)}</code>"
                                                for rn, v in run_pairs
                                            )
                                        elif run_pairs:
                                            rn, v = run_pairs[0]
                                            chips = f"<code>{'#' + str(rn) + ' ' if rn is not None else ''}{smart_format(v)}</code>"
                                        elif raw_vals:
                                            chips = f"<code>{smart_format(raw_vals[0])}</code>"
                                        else:
                                            chips = f"<code>{smart_format(centre)}</code>"

                                        st.markdown(
                                            f"<div class='adj-label'>{q}</div>"
                                            f"<div class='adj-runs'>{chips}</div>",
                                            unsafe_allow_html=True,
                                        )
                                        # the slider covers the values the runs used; the number field
                                        # accepts any value, and the slider range stretches to include it
                                        nk, vk = f"{sk}_n", f"{sk}_v"
                                        current = float(st.session_state.get(vk, centre))
                                        lo_eff, hi_eff = min(float(lo), current), max(float(hi), current)
                                        step = max((hi - lo) / 200, 1e-6)
                                        big = max(abs(lo_eff), abs(hi_eff)) >= 1000
                                        cb_args = (list(run_nums), path, float(centre), q)
                                        s_col, n_col = st.columns([3, 2], vertical_alignment="center")
                                        with s_col:
                                            st.slider(
                                                q,
                                                min_value=lo_eff,
                                                max_value=hi_eff,
                                                step=step,
                                                format="%.0f" if big else "%.2f",
                                                key=sk,
                                                label_visibility="collapsed",
                                                on_change=on_leaf_value_change,
                                                args=(sk, sk, nk, vk) + cb_args,
                                                **({} if sk in st.session_state else {"value": current}),
                                            )
                                        with n_col:
                                            st.number_input(
                                                q,
                                                step=step,
                                                format="%.0f" if big else "%.4f",
                                                key=nk,
                                                label_visibility="collapsed",
                                                on_change=on_leaf_value_change,
                                                args=(nk, sk, nk, vk) + cb_args,
                                                **({} if nk in st.session_state else {"value": current}),
                                            )
        else:
            st.caption("Run the experiment to see grouped summary trees.")

    # ── 4. Individual Runs ────────────────────────────────────────────────────
    with st.expander("🌳 Individual Runs", expanded=True):
        if not results:
            st.caption("No runs yet.")
        else:
            # tab labels stay fixed (a renamed tab resets the selection),
            # so the removed status is shown inside the tab
            tabs = st.tabs([f"Run {r['run']} · {r['strategy_name']}" for r in results],
                           key="individual_run_tabs")
            for tab, r in zip(tabs, results):
                with tab:
                    is_removed = r["run"] in deselected
                    # ✕ remove / ✓ restore buttons, top-right corner of the tab content
                    note_col, x_col, ok_col = st.columns([8, 1, 1])
                    with note_col:
                        if is_removed:
                            st.markdown("<span style='color:#F87171;font-weight:600'>Removed</span> "
                                        "<span style='color:#8E8E9A'>· this run does not count in the "
                                        "statistics. ✓ restores it.</span>", unsafe_allow_html=True)
                    with x_col:
                        st.button("✕", key=f"remove_run_{r['run']}",
                                  help="Remove this run from the statistics",
                                  disabled=is_removed,
                                  on_click=remove_runs, args=([r["run"]], "run"))
                    with ok_col:
                        st.button("✓", key=f"restore_run_{r['run']}",
                                  help="Restore this run (it counts in the statistics again)",
                                  disabled=not is_removed,
                                  on_click=restore_runs, args=([r["run"]], "run"))

                    if r["tree"] and r["tree"].get("root"):
                        st.graphviz_chart(build_graphviz_tree(r["tree"]).source,
                                          use_container_width=False)
                        trace = build_calc_trace(r["tree"]["root"])
                        if trace:
                            with st.expander("🧮 Calculation trace"):
                                for line in trace:
                                    st.markdown(line)
                        if r["tree"].get("thinking"):
                            with st.expander("💭 Model thinking"):
                                st.text(r["tree"]["thinking"])
                        if r["tree"].get("attempts"):
                            with st.expander("🔁 Attempts"):
                                for a in r["tree"]["attempts"]:
                                    st.write(a)
                    else:
                        st.error(r.get("error", "Unknown error in this run"))

    # ── deferred grouping ─────────────────────────────────────────────────────
    # Runs after the Individual Runs section is rendered, so the trees appear first.
    # st.rerun() then fills in the Summary Trees section. No st.spinner here: it
    # duplicates the sections.
    if st.session_state.get("_pending_group"):
        st.session_state["_pending_group"] = False
        # the runs that count in the statistics: no outliers, no failed runs
        _valid = [r for r in active_results if r.get("tree") and r["tree"].get("root")
                  and r.get("answer") and r["answer"] > 0
                  and not r.get("outlier") and not r.get("failed")]
        if _valid:
            try:
                _groups = group_trees_by_approach(
                    [r["tree"] for r in _valid],
                    model_choice
                )
                st.session_state["tree_groups"]     = _groups
                st.session_state["grouped_results"] = _valid
                st.session_state["grouping_error"]  = None
            except Exception as _e:
                st.session_state["grouping_error"] = str(_e)
        st.rerun()
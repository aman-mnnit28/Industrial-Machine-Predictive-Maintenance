"""Industrial Machine Predictive Maintenance Platform (Streamlit)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import math
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "machine_failure_model.joblib"
VIDEO_PATH = BASE_DIR / "static" / "industrial_factory.webm"
VIDEO_STATIC_URL = "/app/static/industrial_factory.webm"
EXPECTED_THRESHOLD = 0.4

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURE_COLUMNS = FEATURE_COLUMNS[1:]

STATUS_NORMAL = "Normal"
STATUS_FAILURE_RISK = "Failure Risk"

PAGES = [
    "Dashboard",
    "Single Machine Prediction",
    "Batch Analysis",
    "How to Use",
    "About Model",
]

PRODUCT_TYPE_LABELS = {
    "L": "L — Low Quality Variant",
    "M": "M — Medium Quality Variant",
    "H": "H — High Quality Variant",
}

PRESET_NORMAL = {
    "product_type": "M",
    "air_temp": 298.1,
    "process_temp": 308.6,
    "rotational_speed": 1551,
    "torque": 42.8,
    "tool_wear": 0,
}

PRESET_HIGH_RISK = {
    "product_type": "L",
    "air_temp": 302.5,
    "process_temp": 311.2,
    "rotational_speed": 1320,
    "torque": 64.5,
    "tool_wear": 215,
}

BRAND_LOGO_SVG = (
    '<svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="36" height="36" rx="8" fill="#0F1E36"/>'
    '<rect x="0.75" y="0.75" width="34.5" height="34.5" rx="7.25" stroke="#3B82F6" stroke-opacity="0.45" stroke-width="1.5"/>'
    '<circle cx="18" cy="18" r="8.5" stroke="#93C5FD" stroke-width="2.2"/>'
    '<circle cx="18" cy="18" r="3" fill="#FFFFFF"/>'
    '<path d="M18 5.5V9M18 27V30.5M5.5 18H9M27 18H30.5M9.16 9.16L11.64 11.64M24.36 24.36L26.84 26.84M26.84 9.16L24.36 11.64M11.64 24.36L9.16 26.84" stroke="#93C5FD" stroke-width="2" stroke-linecap="round"/>'
    "</svg>"
)


def render_html(html: str) -> None:
    """Render HTML via st.markdown after stripping indentation to prevent code-block parsing."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page Setup & Enterprise Design System CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Industrial Machine Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_shared_css() -> None:
    """Apply shared enterprise typography and control styles."""
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --brand-navy: #0F1E36;
            --brand-navy-dark: #091324;
            --brand-blue: #005EB8;
            --brand-blue-hover: #004990;
            --surface-bg: #F4F6F9;
            --surface-card: #FFFFFF;
            --border-subtle: #DCE3EC;
            --text-dark: #0F172A;
            --text-muted: #475569;
            --status-green: #15803D;
            --status-green-bg: #F0FDF4;
            --status-green-border: #BBF7D0;
            --status-amber: #B45309;
            --status-amber-bg: #FFFBEB;
            --status-amber-border: #FDE68A;
            --status-red: #B91C1C;
            --status-red-bg: #FEF2F2;
            --status-red-border: #FECACA;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        /* Clean, consistent enterprise buttons */
        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {
            border-radius: 6px !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            transition: background-color 0.18s ease, border-color 0.18s ease, color 0.18s ease, transform 0.16s ease !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        .stFormSubmitButton > button:hover {
            transform: translateY(-1px);
        }

        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background-color: var(--brand-blue) !important;
            border: 1px solid var(--brand-blue) !important;
            color: #FFFFFF !important;
        }

        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {
            background-color: var(--brand-blue-hover) !important;
            border-color: var(--brand-blue-hover) !important;
        }

        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            color: #1E293B !important;
        }

        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button[kind="secondary"]:hover {
            background-color: #F8FAFC !important;
            border-color: var(--brand-blue) !important;
            color: var(--brand-blue) !important;
        }
        </style>
        """
    )


def inject_landing_css() -> None:
    """Apply clean corporate full-screen welcome styling with dark navy/charcoal overlay."""
    render_html(
        """
        <style>
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stHeader"],
        footer {
            display: none !important;
        }

        .stApp {
            background-color: #0B1320 !important;
        }

        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        .block-container,
        [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"] {
            position: relative !important;
            z-index: 10 !important;
        }

        [data-testid="stMainBlockContainer"],
        .block-container {
            max-width: 1140px !important;
            padding: 1.5rem 2rem 2rem 2rem !important;
        }

        .landing-fallback-bg {
            position: fixed;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            background: linear-gradient(160deg, #0A1322 0%, #111C2E 55%, #0B1320 100%);
        }

        .landing-video-bg {
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            object-fit: cover;
            z-index: 1;
            pointer-events: none;
        }

        .landing-navy-overlay {
            position: fixed;
            inset: 0;
            z-index: 2;
            pointer-events: none;
            background: linear-gradient(
                180deg,
                rgba(10, 17, 30, 0.82) 0%,
                rgba(17, 24, 39, 0.72) 55%,
                rgba(10, 15, 24, 0.90) 100%
            );
        }

        .landing-topbar {
            position: relative;
            z-index: 5;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            padding: 0.75rem 0 1rem 0;
            border-bottom: 1px solid rgba(255, 255, 255, 0.16);
        }

        .landing-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            color: #FFFFFF;
        }

        .landing-brand-name {
            font-size: 0.98rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            color: #FFFFFF;
            line-height: 1.25;
        }

        .landing-brand-sub {
            font-size: 0.76rem;
            color: #CBD5E1;
        }

        .landing-nav-links {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 1.35rem;
            font-size: 0.82rem;
            font-weight: 500;
            color: #CBD5E1;
        }

        .landing-nav-badge {
            padding: 0.3rem 0.75rem;
            border: 1px solid rgba(255, 255, 255, 0.24);
            border-radius: 4px;
            background-color: rgba(15, 30, 54, 0.65);
            color: #E2E8F0;
            font-size: 0.76rem;
            font-weight: 600;
        }

        .landing-hero {
            position: relative;
            z-index: 5;
            max-width: 780px;
            margin: 3.5rem auto 1.65rem auto;
            text-align: center;
        }

        .landing-kicker {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #93C5FD;
            margin-bottom: 0.9rem;
        }

        .landing-title {
            margin: 0 0 0.9rem 0;
            font-size: clamp(1.9rem, 3.6vw, 2.75rem);
            font-weight: 700;
            line-height: 1.18;
            letter-spacing: -0.015em;
            color: #FFFFFF;
        }

        .landing-subtitle {
            margin: 0 auto;
            max-width: 640px;
            font-size: clamp(1rem, 1.35vw, 1.14rem);
            font-weight: 400;
            line-height: 1.55;
            color: #E2E8F0;
        }

        .landing-pillars {
            margin: 1.1rem 0 0.5rem 0;
            font-size: 0.82rem;
            font-weight: 500;
            letter-spacing: 0.05em;
            color: #CBD5E1;
            text-align: center;
        }

        .platform-grid {
            position: relative;
            z-index: 5;
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin: 1.25rem 0 0.75rem 0;
        }

        .platform-card {
            background-color: rgba(15, 27, 46, 0.84);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 6px;
            padding: 1rem 1.1rem;
            transition: border-color 0.18s ease, background-color 0.18s ease;
        }

        .platform-card:hover {
            border-color: rgba(147, 197, 253, 0.45);
            background-color: rgba(15, 30, 54, 0.94);
        }

        .platform-card-title {
            font-size: 0.9rem;
            font-weight: 600;
            color: #FFFFFF;
            margin-bottom: 0.35rem;
        }

        .platform-card-text {
            font-size: 0.81rem;
            line-height: 1.48;
            color: #CBD5E1;
            margin: 0;
        }

        .landing-footer {
            position: relative;
            z-index: 5;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-top: 2.25rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(255, 255, 255, 0.16);
            font-size: 0.78rem;
            color: #94A3B8;
        }

        .stButton > button[kind="primary"] {
            padding: 0.78rem 1.4rem !important;
            font-size: 0.92rem !important;
            letter-spacing: 0.05em !important;
        }

        .stButton > button[kind="secondary"] {
            padding: 0.78rem 1.4rem !important;
            background-color: rgba(15, 30, 54, 0.78) !important;
            border: 1px solid rgba(255, 255, 255, 0.32) !important;
            color: #F1F5F9 !important;
        }

        .stButton > button[kind="secondary"]:hover {
            background-color: rgba(15, 30, 54, 0.95) !important;
            border-color: #93C5FD !important;
            color: #FFFFFF !important;
        }

        @media (max-width: 768px) {
            .platform-grid { grid-template-columns: 1fr; }
            .landing-hero { margin: 2rem auto 1.25rem auto; }
        }
        </style>
        """
    )


def inject_dashboard_css(theme_mode: str = "Light") -> None:
    """Apply enterprise light or dark industrial monitoring styles."""
    is_dark = theme_mode == "Dark"
    bg_app = "#0B1120" if is_dark else "#F4F6F9"
    bg_card = "#111827" if is_dark else "#FFFFFF"
    bg_subtle = "#1E293B" if is_dark else "#F8FAFC"
    bg_chip = "#1E293B" if is_dark else "#F1F5F9"
    border_col = "#263248" if is_dark else "#DCE3EC"
    border_chip = "#334155" if is_dark else "#CBD5E1"
    text_main = "#F1F5F9" if is_dark else "#0F172A"
    text_heading = "#F8FAFC" if is_dark else "#0F1E36"
    text_muted = "#CBD5E1" if is_dark else "#475569"
    text_sub = "#94A3B8" if is_dark else "#64748B"
    bar_track_bg = "#1E293B" if is_dark else "#E2E8F0"
    tick_bg = "#F8FAFC" if is_dark else "#0F172A"
    sidebar_bg = "#070D1A" if is_dark else "#0F1E36"
    sec_btn_bg = "#1E293B" if is_dark else "#FFFFFF"
    sec_btn_text = "#F1F5F9" if is_dark else "#1E293B"

    render_html(
        f"""
        <style>
        .stApp {{
            background-color: {bg_app} !important;
            color: {text_main} !important;
        }}

        [data-testid="stHeader"] {{
            background-color: {bg_app} !important;
        }}

        .block-container {{
            padding-top: 1.15rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1320px !important;
        }}

        /* Secondary buttons adapt cleanly to Light & Dark mode */
        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {{
            background-color: {sec_btn_bg} !important;
            border: 1px solid {border_chip} !important;
            color: {sec_btn_text} !important;
        }}

        /* Dark Navy Enterprise Sidebar */
        [data-testid="stSidebar"] {{
            background-color: {sidebar_bg} !important;
            border-right: 1px solid #1E293B;
        }}
        [data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4,
        [data-testid="stSidebar"] strong {{
            color: #FFFFFF !important;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: rgba(255, 255, 255, 0.14) !important;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: rgba(255, 255, 255, 0.08) !important;
            border: 1px solid rgba(255, 255, 255, 0.20) !important;
            color: #F1F5F9 !important;
            text-align: left !important;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: rgba(255, 255, 255, 0.16) !important;
            border-color: #60A5FA !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: var(--brand-blue) !important;
            border-color: #2563EB !important;
            color: #FFFFFF !important;
        }}
        .sidebar-meta-box code {{
            background-color: rgba(15, 23, 42, 0.85) !important;
            color: #93C5FD !important;
            padding: 0.12rem 0.38rem !important;
            border-radius: 4px !important;
            border: 1px solid rgba(147, 197, 253, 0.28) !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0.78rem !important;
        }}

        /* Top Enterprise Header */
        .enterprise-header {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 8px;
            padding: 0.95rem 1.25rem;
            margin-bottom: 0.95rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
        }}

        .enterprise-brand {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}

        .enterprise-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {text_heading};
            margin: 0;
            line-height: 1.2;
        }}

        .enterprise-subtitle {{
            font-size: 0.8rem;
            color: {text_muted};
            margin: 0;
        }}

        .enterprise-status-strip {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
        }}

        .status-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.65rem;
            border-radius: 4px;
            font-size: 0.76rem;
            font-weight: 600;
            font-family: 'IBM Plex Mono', monospace;
            background-color: {bg_chip};
            border: 1px solid {border_chip};
            color: {text_main};
        }}

        .status-dot-green {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: #16A34A;
        }}

        /* Simple enterprise cards */
        .metric-card {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 8px;
            padding: 1rem 1.15rem;
            height: 100%;
        }}

        .metric-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {text_muted};
            margin-bottom: 0.35rem;
        }}

        .metric-value {{
            font-size: 1.55rem;
            font-weight: 700;
            font-family: 'IBM Plex Mono', monospace;
            color: {text_main};
            line-height: 1.2;
        }}

        .metric-sub {{
            font-size: 0.78rem;
            color: {text_sub};
            margin-top: 0.3rem;
        }}

        .val-green {{ color: #16A34A; }}
        .val-amber {{ color: #D97706; }}
        .val-red {{ color: #DC2626; }}
        .val-blue {{ color: #2563EB; }}

        .section-card {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 8px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }}

        .section-heading {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {text_heading};
            margin: 0 0 0.25rem 0;
        }}

        .section-caption {{
            font-size: 0.84rem;
            color: {text_muted};
            margin: 0;
            line-height: 1.5;
        }}

        /* Form & container overrides */
        [data-testid="stForm"] {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 8px;
            padding: 1.2rem 1.25rem;
        }}

        [data-testid="stExpander"] {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 8px;
        }}

        [data-testid="stFileUploader"] section {{
            background-color: {bg_card};
            border: 1.5px dashed {border_chip};
            border-radius: 8px;
        }}

        /* Status Alert Banners */
        .alert-banner {{
            padding: 1rem 1.2rem;
            border-radius: 8px;
            margin-bottom: 1rem;
            border: 1px solid;
        }}
        .alert-normal {{
            background-color: var(--status-green-bg);
            border-color: var(--status-green-border);
            border-left: 5px solid #16A34A;
            color: #14532D;
        }}
        .alert-risk {{
            background-color: var(--status-red-bg);
            border-color: var(--status-red-border);
            border-left: 5px solid #DC2626;
            color: #7F1D1D;
        }}
        .alert-title {{
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }}
        .alert-body {{
            font-size: 0.88rem;
            margin: 0;
            line-height: 1.48;
        }}

        /* Threshold Progress Bar */
        .threshold-box {{
            background-color: {bg_card};
            border: 1px solid {border_col};
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            margin: 0.85rem 0 1rem 0;
        }}
        .bar-track {{
            position: relative;
            width: 100%;
            height: 14px;
            background-color: {bar_track_bg};
            border-radius: 4px;
            margin: 0.6rem 0 0.4rem 0;
        }}
        .bar-fill {{
            height: 100%;
            border-radius: 4px;
        }}
        .threshold-tick {{
            position: absolute;
            top: -4px;
            bottom: -4px;
            width: 2.5px;
            background-color: {tick_bg};
        }}
        .bar-scale {{
            display: flex;
            justify-content: space-between;
            font-size: 0.76rem;
            font-family: 'IBM Plex Mono', monospace;
            color: {text_muted};
        }}

        .derived-strip {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.45rem 0 0.85rem 0;
        }}
        .derived-item {{
            background-color: {bg_subtle};
            border: 1px solid {border_col};
            border-radius: 6px;
            padding: 0.55rem 0.75rem;
        }}
        .derived-label {{
            font-size: 0.72rem;
            color: {text_muted};
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .derived-val {{
            font-size: 0.96rem;
            font-weight: 600;
            font-family: 'IBM Plex Mono', monospace;
            color: {text_heading};
        }}

        .sidebar-meta-box {{
            background-color: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 6px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.85rem;
            font-size: 0.8rem;
            line-height: 1.6;
        }}

        @media (max-width: 768px) {{
            .derived-strip {{ grid-template-columns: 1fr; }}
        }}
        </style>
        """
    )


# ---------------------------------------------------------------------------
# Model Loading & Inference Logic (Preserved Unchanged)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading predictive maintenance model...")
def load_model_package(model_path: str) -> tuple[Any, float]:
    """Load the serialized model package and extract the pipeline and threshold."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path}")

    package = joblib.load(path)
    if not isinstance(package, dict) or "model" not in package:
        raise ValueError(
            "Invalid model package format. Expected a dictionary containing 'model' and 'threshold'."
        )

    model = package["model"]
    if not hasattr(model, "predict_proba"):
        raise TypeError("Loaded 'model' object does not implement predict_proba().")

    threshold = float(package.get("threshold", EXPECTED_THRESHOLD))
    return model, threshold


def validate_inputs(
    product_type: str,
    air_temp: float,
    process_temp: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
) -> tuple[list[str], list[str]]:
    """Validate operator inputs and return (blocking_errors, advisory_warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if product_type not in PRODUCT_TYPE_LABELS:
        errors.append("Product Type must be one of L, M, or H.")

    numeric_fields = {
        "Air Temperature (K)": air_temp,
        "Process Temperature (K)": process_temp,
        "Rotational Speed (RPM)": rotational_speed,
        "Torque (Nm)": torque,
        "Tool Wear (minutes)": tool_wear,
    }
    for label, val in numeric_fields.items():
        if val is None or not math.isfinite(float(val)):
            errors.append(f"{label} must be a valid finite number.")

    if errors:
        return errors, warnings

    if air_temp <= 0:
        errors.append("Air Temperature (K) must be greater than 0 K.")
    elif not (250.0 <= air_temp <= 350.0):
        warnings.append("Air Temperature is outside typical operating range (250–350 K).")

    if process_temp <= 0:
        errors.append("Process Temperature (K) must be greater than 0 K.")
    elif not (250.0 <= process_temp <= 400.0):
        warnings.append("Process Temperature is outside typical operating range (250–400 K).")

    if process_temp < air_temp:
        warnings.append(
            "Process Temperature is lower than Air Temperature; verify sensor calibration."
        )

    if rotational_speed < 0:
        errors.append("Rotational Speed (RPM) cannot be negative.")
    elif rotational_speed > 5000:
        warnings.append("Rotational Speed exceeds typical operating range (0–5,000 RPM).")

    if torque < 0:
        errors.append("Torque (Nm) cannot be negative.")
    elif torque > 150.0:
        warnings.append("Torque exceeds typical operating range (0–150 Nm).")

    if tool_wear < 0:
        errors.append("Tool Wear (minutes) cannot be negative.")
    elif tool_wear > 350:
        warnings.append("Tool Wear exceeds typical tool lifecycle range (0–350 minutes).")

    return errors, warnings


def build_input_dataframe(
    product_type: str,
    air_temp: float,
    process_temp: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
) -> pd.DataFrame:
    """Create a single-row DataFrame matching the pipeline's six expected columns."""
    record = {
        "Type": str(product_type),
        "Air temperature [K]": float(air_temp),
        "Process temperature [K]": float(process_temp),
        "Rotational speed [rpm]": float(rotational_speed),
        "Torque [Nm]": float(torque),
        "Tool wear [min]": float(tool_wear),
    }
    return pd.DataFrame([record], columns=FEATURE_COLUMNS)


def get_failure_class_index(model: Any, num_classes: int) -> int:
    """Resolve the probability column index corresponding to failure class 1."""
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 in classes:
        return classes.index(1)
    return max(0, num_classes - 1)


def predict_machine_failure(
    model: Any,
    threshold: float,
    input_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run inference with the saved pipeline and apply the preserved threshold."""
    probabilities = model.predict_proba(input_df)[0]
    failure_idx = get_failure_class_index(model, len(probabilities))

    failure_prob = float(probabilities[failure_idx])
    predicted_class = 1 if failure_prob >= threshold else 0
    status = STATUS_FAILURE_RISK if predicted_class == 1 else STATUS_NORMAL

    return {
        "failure_probability": failure_prob,
        "failure_probability_pct": failure_prob * 100.0,
        "predicted_class": predicted_class,
        "status": status,
        "threshold": threshold,
    }


def validate_batch_dataframe(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """Validate uploaded CSV data for batch inference and return (clean_input_df, errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if raw_df is None or len(raw_df.columns) == 0:
        errors.append("The uploaded CSV file has no columns or is empty.")
        return None, errors, warnings

    if raw_df.empty:
        errors.append("The uploaded CSV file contains headers but no machine data rows.")
        return None, errors, warnings

    missing_cols = [col for col in FEATURE_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        missing_list = ", ".join(f"`{col}`" for col in missing_cols)
        errors.append(f"Missing required column(s): {missing_list}.")
        return None, errors, warnings

    # Extract strictly the six model input columns (ignoring any ID or failure-mode columns)
    model_df = raw_df[FEATURE_COLUMNS].copy()

    type_series = model_df["Type"]
    missing_type_mask = type_series.isna()
    if missing_type_mask.any():
        bad_count = int(missing_type_mask.sum())
        errors.append(f"Column `Type` contains {bad_count} missing value(s).")
    else:
        normalized_types = type_series.astype(str).str.strip()
        invalid_type_mask = ~normalized_types.isin(PRODUCT_TYPE_LABELS.keys())
        if invalid_type_mask.any():
            invalid_vals = ", ".join(
                sorted({repr(val) for val in normalized_types[invalid_type_mask].head(5)})
            )
            errors.append(
                f"Column `Type` contains {int(invalid_type_mask.sum())} invalid value(s) "
                f"(expected L, M, or H; found {invalid_vals})."
            )
        else:
            model_df["Type"] = normalized_types

    for col in NUMERIC_FEATURE_COLUMNS:
        raw_col = model_df[col]
        if raw_col.isna().any():
            errors.append(f"Column `{col}` contains {int(raw_col.isna().sum())} missing value(s).")
            continue

        numeric_col = pd.to_numeric(raw_col, errors="coerce")
        if numeric_col.isna().any():
            errors.append(
                f"Column `{col}` contains {int(numeric_col.isna().sum())} non-numeric value(s)."
            )
            continue

        if not np.isfinite(numeric_col.to_numpy(dtype=float)).all():
            errors.append(f"Column `{col}` contains infinite (Inf / -Inf) values.")
            continue

        model_df[col] = numeric_col.astype(float)

    if errors:
        return None, errors, warnings

    if (model_df["Air temperature [K]"] <= 0).any():
        errors.append("Column `Air temperature [K]` must be greater than 0 K in all rows.")
    if (model_df["Process temperature [K]"] <= 0).any():
        errors.append("Column `Process temperature [K]` must be greater than 0 K in all rows.")
    if (model_df["Rotational speed [rpm]"] < 0).any():
        errors.append("Column `Rotational speed [rpm]` cannot contain negative values.")
    if (model_df["Torque [Nm]"] < 0).any():
        errors.append("Column `Torque [Nm]` cannot contain negative values.")
    if (model_df["Tool wear [min]"] < 0).any():
        errors.append("Column `Tool wear [min]` cannot contain negative values.")

    if errors:
        return None, errors, warnings

    if (model_df["Process temperature [K]"] < model_df["Air temperature [K]"]).any():
        count = int((model_df["Process temperature [K]"] < model_df["Air temperature [K]"]).sum())
        warnings.append(
            f"{count} row(s) have Process temperature [K] lower than Air temperature [K]; "
            "verify sensor calibration."
        )

    return model_df, errors, warnings


def predict_batch_failures(
    model: Any,
    threshold: float,
    raw_df: pd.DataFrame,
    model_input_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run batch inference with the saved pipeline and append probability and status columns."""
    probabilities = model.predict_proba(model_input_df)
    failure_idx = get_failure_class_index(model, probabilities.shape[1])
    failure_probs = probabilities[:, failure_idx]

    is_failure_risk = failure_probs >= threshold
    statuses = np.where(is_failure_risk, STATUS_FAILURE_RISK, STATUS_NORMAL)

    results_df = raw_df.copy()
    results_df["Failure Probability (%)"] = np.round(failure_probs * 100.0, 2)
    results_df["Machine Status"] = statuses

    total_count = len(results_df)
    risk_count = int(is_failure_risk.sum())
    normal_count = total_count - risk_count

    summary = {
        "total": total_count,
        "normal": normal_count,
        "failure_risk": risk_count,
    }
    return results_df, summary


@st.cache_data
def build_sample_batch_csv() -> bytes:
    """Generate a sample CSV template matching the six required input columns."""
    sample_rows = [
        {
            "Type": PRESET_NORMAL["product_type"],
            "Air temperature [K]": PRESET_NORMAL["air_temp"],
            "Process temperature [K]": PRESET_NORMAL["process_temp"],
            "Rotational speed [rpm]": PRESET_NORMAL["rotational_speed"],
            "Torque [Nm]": PRESET_NORMAL["torque"],
            "Tool wear [min]": PRESET_NORMAL["tool_wear"],
        },
        {
            "Type": PRESET_HIGH_RISK["product_type"],
            "Air temperature [K]": PRESET_HIGH_RISK["air_temp"],
            "Process temperature [K]": PRESET_HIGH_RISK["process_temp"],
            "Rotational speed [rpm]": PRESET_HIGH_RISK["rotational_speed"],
            "Torque [Nm]": PRESET_HIGH_RISK["torque"],
            "Tool wear [min]": PRESET_HIGH_RISK["tool_wear"],
        },
    ]
    return pd.DataFrame(sample_rows, columns=FEATURE_COLUMNS).to_csv(index=False).encode("utf-8")


@st.cache_data
def extract_feature_importances(_model: Any) -> pd.DataFrame | None:
    """Safely extract read-only feature importances from the loaded Random Forest pipeline."""
    named_steps = getattr(_model, "named_steps", None)
    if not named_steps or "classifier" not in named_steps:
        return None
    clf = named_steps["classifier"]
    importances = getattr(clf, "feature_importances_", None)
    if importances is None:
        return None

    preprocessor = named_steps.get("preprocessor")
    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        raw_names = list(preprocessor.get_feature_names_out())
        labels = [
            name.replace("categorical__", "").replace("numerical__", "").replace("Type_", "Type: ")
            for name in raw_names
        ]
    else:
        labels = [f"Feature {i + 1}" for i in range(len(importances))]

    df_imp = pd.DataFrame(
        {"Feature": labels, "Importance (%)": np.round(np.asarray(importances) * 100.0, 2)}
    )
    return df_imp.sort_values("Importance (%)", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Session State & Telemetry History Helpers
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize navigation, presets, and live session monitoring state."""
    if "entered_dashboard" not in st.session_state:
        st.session_state["entered_dashboard"] = False
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"
    if "show_platform_overview" not in st.session_state:
        st.session_state["show_platform_overview"] = False
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Light"

    for key, value in PRESET_NORMAL.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_input_df" not in st.session_state:
        st.session_state["last_input_df"] = None
    if "last_warnings" not in st.session_state:
        st.session_state["last_warnings"] = []

    # Monitoring statistics accumulated from real predictions in this session
    if "monitor_total" not in st.session_state:
        st.session_state["monitor_total"] = 0
    if "monitor_normal" not in st.session_state:
        st.session_state["monitor_normal"] = 0
    if "monitor_risk" not in st.session_state:
        st.session_state["monitor_risk"] = 0
    if "monitor_prob_sum" not in st.session_state:
        st.session_state["monitor_prob_sum"] = 0.0
    if "activity_log" not in st.session_state:
        st.session_state["activity_log"] = []
    if "logged_batch_tokens" not in st.session_state:
        st.session_state["logged_batch_tokens"] = set()


def apply_preset(preset: dict[str, Any]) -> None:
    """Load a telemetry preset into session state."""
    for key, value in preset.items():
        st.session_state[key] = value


def record_single_prediction(input_df: pd.DataFrame, result: dict[str, Any]) -> None:
    """Append a real single-machine prediction to session monitoring metrics."""
    st.session_state["monitor_total"] += 1
    if result["predicted_class"] == 1:
        st.session_state["monitor_risk"] += 1
    else:
        st.session_state["monitor_normal"] += 1
    st.session_state["monitor_prob_sum"] += float(result["failure_probability_pct"])

    row = input_df.iloc[0]
    entry = {
        "Timestamp": datetime.now().strftime("%H:%M:%S"),
        "Source": "Single Machine",
        "Type": str(row["Type"]),
        "Air temperature [K]": float(row["Air temperature [K]"]),
        "Process temperature [K]": float(row["Process temperature [K]"]),
        "Rotational speed [rpm]": float(row["Rotational speed [rpm]"]),
        "Torque [Nm]": float(row["Torque [Nm]"]),
        "Tool wear [min]": float(row["Tool wear [min]"]),
        "Failure Probability (%)": round(float(result["failure_probability_pct"]), 2),
        "Predicted Class": int(result["predicted_class"]),
        "Machine Status": str(result["status"]),
    }
    st.session_state["activity_log"].insert(0, entry)
    st.session_state["activity_log"] = st.session_state["activity_log"][:200]


def record_batch_predictions(
    file_token: str,
    model_input_df: pd.DataFrame,
    results_df: pd.DataFrame,
    summary: dict[str, int],
) -> None:
    """Record a batch CSV prediction run once per distinct file upload."""
    if file_token in st.session_state["logged_batch_tokens"]:
        return

    st.session_state["logged_batch_tokens"].add(file_token)
    st.session_state["monitor_total"] += int(summary["total"])
    st.session_state["monitor_normal"] += int(summary["normal"])
    st.session_state["monitor_risk"] += int(summary["failure_risk"])
    st.session_state["monitor_prob_sum"] += float(results_df["Failure Probability (%)"].sum())

    ts = datetime.now().strftime("%H:%M:%S")
    new_entries = []
    # Keep up to the most recent 100 rows from the batch in the activity log
    limit = min(len(results_df), 100)
    for i in range(limit):
        inp_row = model_input_df.iloc[i]
        prob = float(results_df["Failure Probability (%)"].iloc[i])
        status = str(results_df["Machine Status"].iloc[i])
        new_entries.append(
            {
                "Timestamp": ts,
                "Source": "Batch CSV",
                "Type": str(inp_row["Type"]),
                "Air temperature [K]": float(inp_row["Air temperature [K]"]),
                "Process temperature [K]": float(inp_row["Process temperature [K]"]),
                "Rotational speed [rpm]": float(inp_row["Rotational speed [rpm]"]),
                "Torque [Nm]": float(inp_row["Torque [Nm]"]),
                "Tool wear [min]": float(inp_row["Tool wear [min]"]),
                "Failure Probability (%)": round(prob, 2),
                "Predicted Class": 1 if status == STATUS_FAILURE_RISK else 0,
                "Machine Status": status,
            }
        )
    st.session_state["activity_log"] = (new_entries + st.session_state["activity_log"])[:200]


# ---------------------------------------------------------------------------
# Altair Enterprise Visualizations
# ---------------------------------------------------------------------------
def _chart_theme_tokens(theme_mode: str) -> dict[str, str]:
    """Return consistent Altair color tokens for Light or Dark mode."""
    if theme_mode == "Dark":
        return {
            "bg": "#111827",
            "label": "#E2E8F0",
            "axis_title": "#CBD5E1",
            "grid": "#263248",
            "title": "#F8FAFC",
            "rule": "#F8FAFC",
        }
    return {
        "bg": "#FFFFFF",
        "label": "#334155",
        "axis_title": "#475569",
        "grid": "#E2E8F0",
        "title": "#0F1E36",
        "rule": "#0F172A",
    }


def build_single_probability_chart(
    prob_pct: float,
    threshold_pct: float,
    theme_mode: str = "Light",
) -> alt.Chart:
    """Create a clean enterprise horizontal bar chart comparing probability vs threshold."""
    t = _chart_theme_tokens(theme_mode)
    safe_pct = max(0.0, 100.0 - prob_pct)
    chart_df = pd.DataFrame(
        [
            {
                "Metric": "Failure Probability",
                "Probability (%)": round(prob_pct, 1),
                "Label": f"{prob_pct:.1f}%",
                "Color": "#DC2626" if prob_pct >= threshold_pct else "#005EB8",
            },
            {
                "Metric": "Normal Margin",
                "Probability (%)": round(safe_pct, 1),
                "Label": f"{safe_pct:.1f}%",
                "Color": "#16A34A",
            },
        ]
    )

    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=3, height=22)
        .encode(
            x=alt.X(
                "Probability (%):Q",
                scale=alt.Scale(domain=[0, 115]),
                title="Probability (%)",
                axis=alt.Axis(values=[0, 20, 40, 60, 80, 100]),
            ),
            y=alt.Y(
                "Metric:N",
                title=None,
                sort=["Failure Probability", "Normal Margin"],
                axis=alt.Axis(labelLimit=160, labelPadding=8),
            ),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Metric:N", "Probability (%):Q"],
        )
    )
    labels = (
        alt.Chart(chart_df)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=12, fontWeight=600)
        .encode(
            x="Probability (%):Q",
            y=alt.Y("Metric:N", sort=["Failure Probability", "Normal Margin"]),
            text="Label:N",
            color=alt.value(t["label"]),
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"Threshold": [threshold_pct]}))
        .mark_rule(color=t["rule"], strokeDash=[4, 4], strokeWidth=2)
        .encode(x="Threshold:Q")
    )
    return (
        (bars + labels + rule)
        .properties(
            height=145,
            padding={"top": 12, "bottom": 10, "left": 8, "right": 18},
            title=alt.TitleParams(
                f"Failure Probability vs. Decision Threshold ({threshold_pct:.0f}%)",
                anchor="start",
                offset=12,
            ),
        )
        .configure(background=t["bg"])
        .configure_axis(labelColor=t["label"], titleColor=t["axis_title"], gridColor=t["grid"], titlePadding=10)
        .configure_title(color=t["title"], fontSize=13)
        .configure_view(strokeWidth=0)
    )


def build_feature_importance_chart(
    imp_df: pd.DataFrame,
    theme_mode: str = "Light",
) -> alt.Chart:
    """Create an enterprise horizontal bar chart of Random Forest feature weights."""
    t = _chart_theme_tokens(theme_mode)
    plot_df = imp_df.copy()
    plot_df["Label"] = plot_df["Importance (%)"].map(lambda v: f"{v:.1f}%")
    max_imp = float(plot_df["Importance (%)"].max()) if not plot_df.empty else 40.0

    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=3, height=18, color="#005EB8")
        .encode(
            x=alt.X(
                "Importance (%):Q",
                scale=alt.Scale(domain=[0, max(45.0, max_imp * 1.18)]),
                title="Relative Model Weight (%)",
            ),
            y=alt.Y(
                "Feature:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelLimit=210, labelPadding=8),
            ),
            tooltip=["Feature:N", "Importance (%):Q"],
        )
    )
    labels = (
        alt.Chart(plot_df)
        .mark_text(align="left", baseline="middle", dx=5, fontSize=11, fontWeight=600)
        .encode(
            x="Importance (%):Q",
            y=alt.Y("Feature:N", sort="-x"),
            text="Label:N",
            color=alt.value(t["label"]),
        )
    )
    return (
        (bars + labels)
        .properties(
            height=245,
            padding={"top": 12, "bottom": 10, "left": 8, "right": 20},
            title=alt.TitleParams("Random Forest Feature Importance", anchor="start", offset=12),
        )
        .configure(background=t["bg"])
        .configure_axis(labelColor=t["label"], titleColor=t["axis_title"], gridColor=t["grid"], titlePadding=10)
        .configure_title(color=t["title"], fontSize=13)
        .configure_view(strokeWidth=0)
    )


def build_activity_risk_chart(
    activity_log: list[dict[str, Any]],
    threshold: float,
    theme_mode: str = "Light",
) -> alt.Chart:
    """Build a failure risk trend chart from recorded monitoring predictions."""
    t = _chart_theme_tokens(theme_mode)
    df_log = pd.DataFrame(activity_log[:30][::-1])
    df_log["Assessment #"] = np.arange(1, len(df_log) + 1)
    df_log["Color"] = df_log["Machine Status"].map(
        {STATUS_NORMAL: "#16A34A", STATUS_FAILURE_RISK: "#DC2626"}
    )

    bars = (
        alt.Chart(df_log)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "Assessment #:O",
                title="Recent Assessment Sequence",
                axis=alt.Axis(labelAngle=0, labelOverlap=True),
            ),
            y=alt.Y("Failure Probability (%):Q", scale=alt.Scale(domain=[0, 105]), title="Failure Prob (%)"),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Timestamp:N", "Source:N", "Type:N", "Failure Probability (%):Q", "Machine Status:N"],
        )
    )
    thresh_rule = (
        alt.Chart(pd.DataFrame({"Threshold": [threshold * 100.0]}))
        .mark_rule(color=t["rule"], strokeDash=[4, 4], strokeWidth=2)
        .encode(y="Threshold:Q")
    )
    return (
        (bars + thresh_rule)
        .properties(
            height=260,
            padding={"top": 12, "bottom": 10, "left": 8, "right": 14},
            title=alt.TitleParams("Machine Failure Risk Monitor (vs. 40% Threshold)", anchor="start", offset=12),
        )
        .configure(background=t["bg"])
        .configure_axis(labelColor=t["label"], titleColor=t["axis_title"], gridColor=t["grid"], titlePadding=10)
        .configure_title(color=t["title"], fontSize=13)
        .configure_view(strokeWidth=0)
    )


def build_batch_charts(
    results_df: pd.DataFrame,
    threshold: float,
    theme_mode: str = "Light",
) -> tuple[alt.Chart, alt.Chart]:
    """Create status breakdown and per-machine probability charts for batch CSV results."""
    t = _chart_theme_tokens(theme_mode)
    status_counts = (
        results_df["Machine Status"]
        .value_counts()
        .reindex([STATUS_NORMAL, STATUS_FAILURE_RISK], fill_value=0)
        .reset_index()
    )
    status_counts.columns = ["Machine Status", "Count"]
    status_counts["Color"] = status_counts["Machine Status"].map(
        {STATUS_NORMAL: "#16A34A", STATUS_FAILURE_RISK: "#DC2626"}
    )

    status_bars = (
        alt.Chart(status_counts)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, width=48)
        .encode(
            x=alt.X("Machine Status:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Count:Q", title="Machines"),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Machine Status:N", "Count:Q"],
        )
    )
    status_labels = (
        alt.Chart(status_counts)
        .mark_text(dy=-8, fontSize=12, fontWeight=600)
        .encode(
            x="Machine Status:N",
            y="Count:Q",
            text="Count:Q",
            color=alt.value(t["label"]),
        )
    )
    status_chart = (
        (status_bars + status_labels)
        .properties(
            height=235,
            padding={"top": 14, "bottom": 10, "left": 8, "right": 14},
            title=alt.TitleParams("Machine Status Summary", anchor="start", offset=12),
        )
        .configure(background=t["bg"])
        .configure_axis(labelColor=t["label"], titleColor=t["axis_title"], gridColor=t["grid"], titlePadding=10)
        .configure_title(color=t["title"], fontSize=13)
        .configure_view(strokeWidth=0)
    )

    prob_plot_df = results_df[["Failure Probability (%)", "Machine Status"]].copy()
    prob_plot_df["Machine #"] = np.arange(1, len(prob_plot_df) + 1)
    prob_plot_df["Color"] = prob_plot_df["Machine Status"].map(
        {STATUS_NORMAL: "#005EB8", STATUS_FAILURE_RISK: "#DC2626"}
    )

    bars = (
        alt.Chart(prob_plot_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "Machine #:O",
                title="Machine Row Index",
                axis=alt.Axis(labelAngle=0, labelOverlap=True),
            ),
            y=alt.Y("Failure Probability (%):Q", scale=alt.Scale(domain=[0, 105]), title="Failure Prob (%)"),
            color=alt.Color("Color:N", scale=None, legend=None),
            tooltip=["Machine #:O", "Failure Probability (%):Q", "Machine Status:N"],
        )
    )
    thresh_line = (
        alt.Chart(pd.DataFrame({"Threshold": [threshold * 100.0]}))
        .mark_rule(color=t["rule"], strokeDash=[4, 4], strokeWidth=2)
        .encode(y="Threshold:Q")
    )
    prob_chart = (
        (bars + thresh_line)
        .properties(
            height=235,
            padding={"top": 14, "bottom": 10, "left": 8, "right": 14},
            title=alt.TitleParams("Failure Probability per Machine vs. 40% Threshold", anchor="start", offset=12),
        )
        .configure(background=t["bg"])
        .configure_axis(labelColor=t["label"], titleColor=t["axis_title"], gridColor=t["grid"], titlePadding=10)
        .configure_title(color=t["title"], fontSize=13)
        .configure_view(strokeWidth=0)
    )
    return status_chart, prob_chart


# ---------------------------------------------------------------------------
# Welcome / Landing Page
# ---------------------------------------------------------------------------
def enter_dashboard_cb() -> None:
    """Callback to enter the main dashboard without an extra rerun."""
    st.session_state["entered_dashboard"] = True
    st.session_state["active_page"] = "Dashboard"


def toggle_platform_overview_cb() -> None:
    """Callback to toggle the landing page platform overview cards."""
    st.session_state["show_platform_overview"] = not st.session_state["show_platform_overview"]


def return_to_welcome_cb() -> None:
    """Callback to return to the landing page."""
    st.session_state["entered_dashboard"] = False


def render_landing_page() -> None:
    """Render clean, corporate full-screen landing page with genuine industrial video."""
    inject_landing_css()

    has_video = VIDEO_PATH.exists()

    render_html('<div class="landing-fallback-bg"></div>')

    if has_video:
        render_html(
            f"""
            <video id="factory-bg-video" class="landing-video-bg" autoplay loop muted playsinline preload="auto">
                <source src="{VIDEO_STATIC_URL}" type="video/webm">
            </video>
            """
        )

    render_html(
        f"""
        <div class="landing-navy-overlay"></div>
        <header class="landing-topbar">
            <div class="landing-brand">
                {BRAND_LOGO_SVG}
                <div>
                    <div class="landing-brand-name">Industrial Predictive Maintenance</div>
                    <div class="landing-brand-sub">Condition Monitoring &amp; Diagnostics</div>
                </div>
            </div>
            <div class="landing-nav-links">
                <span>Condition Monitoring</span>
                <span>Predictive Analytics</span>
                <span class="landing-nav-badge">Threshold 0.40</span>
            </div>
        </header>
        <section class="landing-hero">
            <div class="landing-kicker">Enterprise Industrial Reliability Platform</div>
            <h1 class="landing-title">Industrial Machine Predictive Maintenance</h1>
            <p class="landing-subtitle">
                Intelligent Machine Failure Detection and Condition Monitoring
            </p>
        </section>
        """
    )

    _, cta_left, cta_right, _ = st.columns([1.0, 1.35, 1.35, 1.0], gap="medium")
    with cta_left:
        st.button(
            "ENTER DASHBOARD",
            type="primary",
            width="stretch",
            key="enter_dashboard_btn",
            on_click=enter_dashboard_cb,
        )
    with cta_right:
        st.button(
            "EXPLORE PLATFORM",
            type="secondary",
            width="stretch",
            key="explore_platform_btn",
            on_click=toggle_platform_overview_cb,
        )

    if st.session_state["show_platform_overview"]:
        render_html(
            """
            <div class="platform-grid">
                <div class="platform-card">
                    <div class="platform-card-title">Condition Monitoring</div>
                    <p class="platform-card-text">
                        Track thermal differential, rotational speed, torque load, and cumulative tool wear across production assets.
                    </p>
                </div>
                <div class="platform-card">
                    <div class="platform-card-title">Random Forest Diagnostics</div>
                    <p class="platform-card-text">
                        Evaluates failure probability in real time using the validated preprocessing pipeline and preserved 0.40 threshold.
                    </p>
                </div>
                <div class="platform-card">
                    <div class="platform-card-title">Batch Fleet CSV Analysis</div>
                    <p class="platform-card-text">
                        Score uploaded telemetry datasets, inspect failure-risk distributions, and export maintenance-ready CSV reports.
                    </p>
                </div>
            </div>
            """
        )

    render_html(
        """
        <p class="landing-pillars">
            Intelligent Monitoring &nbsp;|&nbsp; Predictive Analytics &nbsp;|&nbsp; Machine Reliability
        </p>
        <footer class="landing-footer">
            <span>&copy; 2026 Industrial Machine Predictive Maintenance</span>
            <span>Enterprise Condition Monitoring &amp; ML Failure Diagnostics</span>
        </footer>
        """
    )


# ---------------------------------------------------------------------------
# Enterprise Dashboard Navigation & Sidebar
# ---------------------------------------------------------------------------
def navigate_to(page_name: str) -> None:
    """Update active page in session state."""
    st.session_state["active_page"] = page_name


def render_top_navigation(threshold: float) -> None:
    """Render top brand header and navigation bar."""
    render_html(
        f"""
        <div class="enterprise-header">
            <div class="enterprise-brand">
                {BRAND_LOGO_SVG}
                <div>
                    <div class="enterprise-title">Industrial Predictive Maintenance</div>
                    <div class="enterprise-subtitle">Condition Monitoring &amp; Machine Failure Analytics</div>
                </div>
            </div>
            <div class="enterprise-status-strip">
                <span class="status-chip"><span class="status-dot-green"></span>PIPELINE ACTIVE</span>
                <span class="status-chip">THRESHOLD: {threshold:.2f}</span>
                <span class="status-chip">RANDOM FOREST</span>
            </div>
        </div>
        """
    )

    nav_cols = st.columns(len(PAGES), gap="small")
    active_page = st.session_state["active_page"]
    for col, page_name in zip(nav_cols, PAGES):
        btn_type = "primary" if active_page == page_name else "secondary"
        with col:
            st.button(
                page_name,
                type=btn_type,
                width="stretch",
                key=f"top_nav_{page_name}",
                on_click=navigate_to,
                args=(page_name,),
            )

    render_html("<div style='height: 0.75rem;'></div>")


def render_sidebar(threshold: float) -> None:
    """Render dark navy enterprise sidebar navigation and system overview."""
    with st.sidebar:
        render_html(
            f"""
            <div style="display:flex; align-items:center; gap:0.65rem; margin-bottom:0.85rem;">
                {BRAND_LOGO_SVG}
                <div>
                    <div style="font-weight:700; font-size:0.95rem; color:#FFFFFF;">Predictive Maintenance</div>
                    <div style="font-size:0.74rem; color:#94A3B8;">Condition Monitoring</div>
                </div>
            </div>
            """
        )

        st.markdown("#### System Overview")
        render_html(
            f"""
            <div class="sidebar-meta-box">
                <strong>Model:</strong> RandomForestClassifier<br>
                <strong>File:</strong> <code>machine_failure_model.joblib</code><br>
                <strong>Threshold:</strong> <code>{threshold:.2f}</code> ({threshold * 100:.0f}%)<br>
                <strong>Inputs:</strong> 6 Telemetry Features
            </div>
            """
        )

        st.markdown("#### Appearance")
        st.radio(
            "Theme Mode",
            options=["Light", "Dark"],
            horizontal=True,
            key="theme_mode",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("#### Navigation")
        sidebar_items = [
            ("Machine Monitoring", "Dashboard"),
            ("Single Prediction", "Single Machine Prediction"),
            ("Batch Prediction", "Batch Analysis"),
            ("How to Use", "How to Use"),
            ("Model Information", "About Model"),
        ]
        active_page = st.session_state["active_page"]
        for label, target_page in sidebar_items:
            btn_type = "primary" if active_page == target_page else "secondary"
            st.button(
                label,
                type=btn_type,
                width="stretch",
                key=f"side_nav_{target_page}",
                on_click=navigate_to,
                args=(target_page,),
            )

        st.divider()
        st.button(
            "← Return to Welcome Page",
            type="secondary",
            width="stretch",
            key="back_to_welcome_btn",
            on_click=return_to_welcome_cb,
        )


# ---------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------
def render_dashboard_page(model: Any, threshold: float) -> None:
    """Render main monitoring dashboard with live KPIs, risk chart, telemetry, and activity log."""
    total = int(st.session_state["monitor_total"])
    normal = int(st.session_state["monitor_normal"])
    risk = int(st.session_state["monitor_risk"])
    prob_sum = float(st.session_state["monitor_prob_sum"])
    avg_prob_str = f"{(prob_sum / total):.1f}%" if total > 0 else "—"
    activity_log: list[dict[str, Any]] = st.session_state["activity_log"]

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Machines Analyzed</div>
                <div class="metric-value val-blue">{total}</div>
                <div class="metric-sub">Session single &amp; batch assessments</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Normal Machines</div>
                <div class="metric-value val-green">{normal}</div>
                <div class="metric-sub">Below {threshold * 100:.0f}% risk threshold</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        risk_cls = "val-red" if risk > 0 else "val-green"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Machines at Failure Risk</div>
                <div class="metric-value {risk_cls}">{risk}</div>
                <div class="metric-sub">At or above {threshold * 100:.0f}% risk threshold</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        avg_cls = "val-amber" if (total > 0 and (prob_sum / total) >= threshold * 100) else "metric-value"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Avg. Predicted Failure Prob.</div>
                <div class="metric-value {avg_cls}">{avg_prob_str}</div>
                <div class="metric-sub">Mean failure probability</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.25, 1.0], gap="medium")

    with left_col:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-heading">Machine Failure Risk Chart</div>
                <div class="section-caption">Predicted failure probability across recent machine assessments relative to the 40% decision threshold.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if activity_log:
            st.altair_chart(
                build_activity_risk_chart(activity_log, threshold, st.session_state["theme_mode"]),
                width="stretch",
            )
        else:
            st.info(
                "No machine predictions have been recorded in this session yet. "
                "Run a Single Machine Prediction or upload a Batch CSV to populate the failure risk monitor."
            )
            imp_df = extract_feature_importances(model)
            if imp_df is not None:
                st.altair_chart(
                    build_feature_importance_chart(imp_df, st.session_state["theme_mode"]),
                    width="stretch",
                )

    with right_col:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-heading">Sensor Readings &amp; Telemetry Overview</div>
                <div class="section-caption">Latest monitored machine telemetry channels and calculated operating parameters.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if activity_log:
            latest = activity_log[0]
            air_t = latest["Air temperature [K]"]
            proc_t = latest["Process temperature [K]"]
            rpm = latest["Rotational speed [rpm]"]
            trq = latest["Torque [Nm]"]
            wear = latest["Tool wear [min]"]
            m_type = latest["Type"]
            status_badge = latest["Machine Status"]
        else:
            air_t = float(st.session_state["air_temp"])
            proc_t = float(st.session_state["process_temp"])
            rpm = float(st.session_state["rotational_speed"])
            trq = float(st.session_state["torque"])
            wear = float(st.session_state["tool_wear"])
            m_type = str(st.session_state["product_type"])
            status_badge = "Standby (Default Baseline)"

        telemetry_rows = pd.DataFrame(
            [
                {"Telemetry Channel": "Product Variant (Type)", "Reading": m_type, "Unit": "L / M / H"},
                {"Telemetry Channel": "Air Temperature", "Reading": f"{air_t:.1f}", "Unit": "K"},
                {"Telemetry Channel": "Process Temperature", "Reading": f"{proc_t:.1f}", "Unit": "K"},
                {"Telemetry Channel": "Rotational Speed", "Reading": f"{rpm:.0f}", "Unit": "RPM"},
                {"Telemetry Channel": "Torque", "Reading": f"{trq:.1f}", "Unit": "Nm"},
                {"Telemetry Channel": "Tool Wear", "Reading": f"{wear:.0f}", "Unit": "min"},
                {"Telemetry Channel": "Thermal Differential (ΔT)", "Reading": f"{(proc_t - air_t):.1f}", "Unit": "K"},
            ]
        )
        st.caption(f"Reference Machine State: **{status_badge}**")
        st.dataframe(telemetry_rows, width="stretch", hide_index=True)

        action_c1, action_c2 = st.columns(2)
        with action_c1:
            st.button(
                "Open Single Prediction",
                type="primary",
                width="stretch",
                key="dash_to_single",
                on_click=navigate_to,
                args=("Single Machine Prediction",),
            )
        with action_c2:
            st.button(
                "Open Batch Analysis",
                type="secondary",
                width="stretch",
                key="dash_to_batch",
                on_click=navigate_to,
                args=("Batch Analysis",),
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">Recent Prediction Activity</div>
            <div class="section-caption">Chronological log of recent single-machine and batch CSV assessments.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if activity_log:
        log_df = pd.DataFrame(activity_log)
        st.dataframe(log_df, width="stretch", hide_index=True)
    else:
        st.info("Recent prediction activity will appear here once predictions are executed.")


def render_single_prediction_results(
    result: dict[str, Any],
    input_df: pd.DataFrame,
    warnings: list[str],
) -> None:
    """Display single-machine prediction metrics, recommendation, and chart."""
    prob_pct = result["failure_probability_pct"]
    pred_class = result["predicted_class"]
    status = result["status"]
    threshold_val = result["threshold"]
    threshold_pct = threshold_val * 100.0

    for warning_msg in warnings:
        st.warning(warning_msg)

    if pred_class == 1:
        recommendation = (
            "Recommended Action: Schedule immediate preventive maintenance inspection. "
            "Check tool wear condition, shaft torque load, and cooling/thermal balance before resuming full production."
        )
        st.markdown(
            f"""
            <div class="alert-banner alert-risk">
                <div class="alert-title">Failure Risk Detected &mdash; Preventive Maintenance Recommended</div>
                <p class="alert-body">
                    Predicted failure probability is <strong>{prob_pct:.1f}%</strong>, exceeding or meeting
                    the <strong>{threshold_pct:.0f}%</strong> ({threshold_val:.2f}) decision threshold.<br>
                    {recommendation}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        recommendation = (
            "Recommended Action: Continue standard scheduled monitoring. "
            "Current sensor readings indicate normal operating reliability."
        )
        st.markdown(
            f"""
            <div class="alert-banner alert-normal">
                <div class="alert-title">Normal Operation &mdash; Machine Within Safe Threshold</div>
                <p class="alert-body">
                    Predicted failure probability is <strong>{prob_pct:.1f}%</strong>, below
                    the <strong>{threshold_pct:.0f}%</strong> ({threshold_val:.2f}) decision threshold.<br>
                    {recommendation}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    status_cls = "val-red" if pred_class == 1 else "val-green"
    with m1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Failure Probability</div>
                <div class="metric-value {status_cls}">{prob_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Predicted Class</div>
                <div class="metric-value">{pred_class}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Machine Status</div>
                <div class="metric-value {status_cls}" style="font-size:1.25rem;">{status}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Decision Threshold</div>
                <div class="metric-value val-blue">{threshold_val:.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    bar_color = "#DC2626" if pred_class == 1 else "#16A34A"
    clamped_prob = max(0.0, min(100.0, prob_pct))
    st.markdown(
        f"""
        <div class="threshold-box">
            <div style="font-size: 0.84rem; font-weight: 600; color: #0F1E36;">
                Failure Probability vs. Decision Threshold ({threshold_pct:.0f}%)
            </div>
            <div class="bar-track">
                <div class="bar-fill" style="width: {clamped_prob:.1f}%; background-color: {bar_color};"></div>
                <div class="threshold-tick" style="left: {threshold_pct:.1f}%;" title="Threshold {threshold_pct:.0f}%"></div>
            </div>
            <div class="bar-scale">
                <span>0%</span>
                <span>Threshold: {threshold_pct:.0f}%</span>
                <span>100%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.altair_chart(
        build_single_probability_chart(prob_pct, threshold_pct, st.session_state["theme_mode"]),
        width="stretch",
    )

    with st.expander("Submitted Machine Telemetry", expanded=False):
        st.dataframe(input_df, width="stretch", hide_index=True)


def render_single_prediction_page(model: Any, threshold: float) -> None:
    """Render the single-machine engineering prediction interface."""
    st.subheader("Single Machine Prediction")
    st.caption(
        "Enter the six machine operating parameters below to evaluate failure probability "
        f"against the saved decision threshold ({threshold:.2f})."
    )

    left_col, right_col = st.columns([1.0, 1.2], gap="large")

    with left_col:
        preset_c1, preset_c2 = st.columns(2)
        with preset_c1:
            st.button(
                "Load Normal Sample",
                type="secondary",
                width="stretch",
                key="single_load_normal",
                on_click=apply_preset,
                args=(PRESET_NORMAL,),
            )
        with preset_c2:
            st.button(
                "Load High-Risk Sample",
                type="secondary",
                width="stretch",
                key="single_load_risk",
                on_click=apply_preset,
                args=(PRESET_HIGH_RISK,),
            )

        with st.form("single_machine_form", clear_on_submit=False):
            product_type = st.selectbox(
                "Product Type",
                options=list(PRODUCT_TYPE_LABELS.keys()),
                format_func=lambda code: PRODUCT_TYPE_LABELS[code],
                help="Machine quality variant category (L: Low, M: Medium, H: High).",
                key="product_type",
            )

            t_col1, t_col2 = st.columns(2)
            with t_col1:
                air_temp = st.number_input(
                    "Air Temperature (K)",
                    min_value=0.0,
                    max_value=1000.0,
                    step=0.1,
                    format="%.1f",
                    help="Ambient air temperature in Kelvin (typical ~295–305 K).",
                    key="air_temp",
                )
            with t_col2:
                process_temp = st.number_input(
                    "Process Temperature (K)",
                    min_value=0.0,
                    max_value=1000.0,
                    step=0.1,
                    format="%.1f",
                    help="Internal machining process temperature in Kelvin (typical ~305–315 K).",
                    key="process_temp",
                )

            m_col1, m_col2 = st.columns(2)
            with m_col1:
                rotational_speed = st.number_input(
                    "Rotational Speed (RPM)",
                    min_value=0,
                    max_value=20000,
                    step=10,
                    help="Spindle rotational speed in revolutions per minute.",
                    key="rotational_speed",
                )
            with m_col2:
                torque = st.number_input(
                    "Torque (Nm)",
                    min_value=0.0,
                    max_value=1000.0,
                    step=0.5,
                    format="%.1f",
                    help="Applied shaft torque in Newton-meters.",
                    key="torque",
                )

            tool_wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0,
                max_value=2000,
                step=1,
                help="Cumulative cutting tool wear duration in minutes.",
                key="tool_wear",
            )

            temp_diff = process_temp - air_temp
            power_watts = torque * (rotational_speed * 2.0 * math.pi / 60.0)
            st.markdown(
                f"""
                <div class="derived-strip">
                    <div class="derived-item">
                        <div class="derived-label">Thermal Delta (&Delta;T)</div>
                        <div class="derived-val">{temp_diff:.1f} K</div>
                    </div>
                    <div class="derived-item">
                        <div class="derived-label">Estimated Shaft Power</div>
                        <div class="derived-val">{power_watts:,.0f} W</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            submitted = st.form_submit_button(
                "Predict Machine Failure",
                type="primary",
                width="stretch",
            )

        if submitted:
            errors, warnings = validate_inputs(
                product_type=product_type,
                air_temp=float(air_temp),
                process_temp=float(process_temp),
                rotational_speed=int(rotational_speed),
                torque=float(torque),
                tool_wear=int(tool_wear),
            )
            if errors:
                for err in errors:
                    st.error(err)
            else:
                try:
                    with st.spinner("Evaluating telemetry with Random Forest pipeline..."):
                        input_df = build_input_dataframe(
                            product_type=product_type,
                            air_temp=float(air_temp),
                            process_temp=float(process_temp),
                            rotational_speed=int(rotational_speed),
                            torque=float(torque),
                            tool_wear=int(tool_wear),
                        )
                        result = predict_machine_failure(model, threshold, input_df)
                    st.session_state["last_result"] = result
                    st.session_state["last_input_df"] = input_df
                    st.session_state["last_warnings"] = warnings
                    record_single_prediction(input_df, result)
                except Exception as exc:
                    st.error(f"Prediction failed due to an unexpected error: {exc}")

    with right_col:
        if st.session_state["last_result"] is None:
            st.markdown(
                """
                <div class="section-card">
                    <div class="section-heading">Prediction Results</div>
                    <p style="margin:0; color:#475569; font-size:0.9rem; line-height:1.55;">
                        Enter machine telemetry parameters on the left (or load a sample preset) and click
                        <strong>Predict Machine Failure</strong> to display the failure probability,
                        predicted class, machine status, decision threshold, and inspection guidance.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_single_prediction_results(
                result=st.session_state["last_result"],
                input_df=st.session_state["last_input_df"],
                warnings=st.session_state["last_warnings"],
            )


def render_batch_analysis_page(model: Any, threshold: float) -> None:
    """Render the Batch CSV analysis workflow."""
    st.subheader("Batch CSV Analysis")
    st.caption(
        "Upload a CSV file of machine telemetry records to predict failure probability and status across all rows "
        f"using the preserved threshold ({threshold:.2f})."
    )

    info_col, dl_col = st.columns([3.2, 1.3], vertical_alignment="center")
    with info_col:
        with st.expander("Required CSV Input Columns", expanded=False):
            st.markdown(
                "The uploaded CSV must include these six columns "
                "(any identifier or failure-mode columns present in the file are ignored by the model):\n"
                "- `Type` (`L`, `M`, or `H`)\n"
                "- `Air temperature [K]`\n"
                "- `Process temperature [K]`\n"
                "- `Rotational speed [rpm]`\n"
                "- `Torque [Nm]`\n"
                "- `Tool wear [min]`"
            )
    with dl_col:
        st.download_button(
            label="Download Sample CSV",
            data=build_sample_batch_csv(),
            file_name="sample_machines.csv",
            mime="text/csv",
            type="secondary",
            width="stretch",
        )

    uploaded_file = st.file_uploader(
        "Upload Machine Telemetry CSV",
        type=["csv"],
        help="CSV file must contain the 6 required telemetry columns.",
        key="batch_csv_uploader",
    )

    if uploaded_file is None:
        st.info("Upload a CSV file above to run batch failure prediction.")
        return

    if uploaded_file.size == 0:
        st.error("The uploaded CSV file is empty (0 bytes). Please upload a valid CSV file.")
        return

    raw_bytes = uploaded_file.getvalue()
    file_token = hashlib.sha256(raw_bytes).hexdigest()

    try:
        raw_df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty and contains no columns or rows.")
        return
    except UnicodeDecodeError:
        st.error("Unable to decode the CSV file. Please save it with UTF-8 encoding and retry.")
        return
    except pd.errors.ParserError as exc:
        st.error(f"Could not parse the CSV file: {exc}")
        return
    except Exception as exc:
        st.error(f"Failed to read the uploaded CSV file: {exc}")
        return

    model_input_df, errors, warnings = validate_batch_dataframe(raw_df)
    if errors:
        for err in errors:
            st.error(err)
        return

    for warning_msg in warnings:
        st.warning(warning_msg)

    try:
        with st.spinner("Processing batch predictions..."):
            results_df, summary = predict_batch_failures(
                model=model,
                threshold=threshold,
                raw_df=raw_df,
                model_input_df=model_input_df,
            )
    except Exception as exc:
        st.error(f"Batch prediction failed due to an unexpected error: {exc}")
        return

    record_batch_predictions(file_token, model_input_df, results_df, summary)

    total_machines = summary["total"]
    normal_machines = summary["normal"]
    risk_machines = summary["failure_risk"]
    avg_prob = float(results_df["Failure Probability (%)"].mean()) if total_machines > 0 else 0.0

    if risk_machines > 0:
        st.markdown(
            f"""
            <div class="alert-banner alert-risk">
                <div class="alert-title">Batch Diagnostic Alert: {risk_machines} Machine(s) Flagged at Failure Risk</div>
                <p class="alert-body">
                    Out of <strong>{total_machines}</strong> machines evaluated, <strong>{risk_machines}</strong>
                    met or exceeded the <strong>{threshold * 100:.0f}%</strong> ({threshold:.2f}) failure threshold.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alert-banner alert-normal">
                <div class="alert-title">Batch Status: All {total_machines} Machine(s) Operating Normally</div>
                <p class="alert-body">
                    No machines met or exceeded the <strong>{threshold * 100:.0f}%</strong> ({threshold:.2f}) failure threshold.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Machines</div>
                <div class="metric-value val-blue">{total_machines}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Normal Machines</div>
                <div class="metric-value val-green">{normal_machines}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b3:
        risk_cls = "val-red" if risk_machines > 0 else "val-green"
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Failure Risk Machines</div>
                <div class="metric-value {risk_cls}">{risk_machines}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Average Failure Prob.</div>
                <div class="metric-value">{avg_prob:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)
    c_left, c_right = st.columns(2, gap="medium")
    status_chart, prob_chart = build_batch_charts(
        results_df, threshold, st.session_state["theme_mode"]
    )
    with c_left:
        st.altair_chart(status_chart, width="stretch")
    with c_right:
        st.altair_chart(prob_chart, width="stretch")

    st.markdown("#### Prediction Results Table")
    st.dataframe(results_df, width="stretch", hide_index=True)

    csv_output = results_df.to_csv(index=False).encode("utf-8")
    source_stem = Path(uploaded_file.name).stem
    st.download_button(
        label="Download Prediction Results",
        data=csv_output,
        file_name=f"{source_stem}_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def render_about_model_page(model: Any, threshold: float) -> None:
    """Render technical specification and feature influence of the loaded ML pipeline."""
    st.subheader("About Model")
    st.caption("Technical overview of the serialized scikit-learn predictive maintenance pipeline.")

    named_steps = getattr(model, "named_steps", {})
    clf = named_steps.get("classifier")
    n_estimators = getattr(clf, "n_estimators", "—")
    sklearn_ver = getattr(model, "_sklearn_version", "1.6.1")

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">Estimator</div>
                <div class="metric-value" style="font-size:1.1rem;">RandomForestClassifier</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Decision Trees</div>
                <div class="metric-value val-blue">{n_estimators}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Decision Threshold</div>
                <div class="metric-value val-blue">{threshold:.2f} ({threshold * 100:.0f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Serialized Version</div>
                <div class="metric-value" style="font-size:1.1rem;">scikit-learn {sklearn_ver}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    col_schema, col_imp = st.columns([1.05, 1.15], gap="large")
    with col_schema:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-heading">Preprocessing &amp; Input Schema</div>
                <div class="section-caption">
                    The pipeline uses a <code>ColumnTransformer</code> with <code>OneHotEncoder</code> for
                    <code>Type</code> and direct numerical passthrough for the five sensor channels.
                    Identifier and failure-mode columns are strictly excluded from inference.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        schema_df = pd.DataFrame(
            [
                {"Column Name": "Type", "Data Type": "Categorical (L, M, H)", "Preprocessing": "OneHotEncoder"},
                {"Column Name": "Air temperature [K]", "Data Type": "Float (Kelvin)", "Preprocessing": "Passthrough"},
                {"Column Name": "Process temperature [K]", "Data Type": "Float (Kelvin)", "Preprocessing": "Passthrough"},
                {"Column Name": "Rotational speed [rpm]", "Data Type": "Numeric (RPM)", "Preprocessing": "Passthrough"},
                {"Column Name": "Torque [Nm]", "Data Type": "Float (Nm)", "Preprocessing": "Passthrough"},
                {"Column Name": "Tool wear [min]", "Data Type": "Numeric (minutes)", "Preprocessing": "Passthrough"},
            ]
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)

    with col_imp:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-heading">Feature Influence</div>
                <div class="section-caption">
                    Relative Gini importance weights extracted directly from the saved Random Forest classifier.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        imp_df = extract_feature_importances(model)
        if imp_df is not None:
            st.altair_chart(
                build_feature_importance_chart(imp_df, st.session_state["theme_mode"]),
                width="stretch",
            )


def render_how_to_use_page() -> None:
    """Render educational guide for inputs, product types, workflow, threshold, and batch CSV."""
    st.subheader("How to Use & Input Reference Guide")
    st.caption(
        "Complete operator guide covering telemetry inputs, product quality categories, "
        "the 0.40 decision threshold, and batch CSV analysis."
    )

    # Feature 5: 9-Step Workflow
    render_html(
        """
        <div class="section-card">
            <div class="section-heading">Step-by-Step Workflow</div>
            <p class="section-caption">Follow these steps to evaluate individual machines or a full CSV fleet:</p>
            <ol style="margin:0.65rem 0 0.5rem 1.25rem; line-height:1.65; font-size:0.9rem;">
                <li><strong>Open the dashboard:</strong> Click <em>ENTER DASHBOARD</em> from the welcome page.</li>
                <li><strong>Select the product type:</strong> Choose <code>L</code>, <code>M</code>, or <code>H</code> in Single Machine Prediction.</li>
                <li><strong>Enter all five operating parameters:</strong> Air Temperature, Process Temperature, Rotational Speed, Torque, and Tool Wear.</li>
                <li><strong>Click Predict Machine Failure:</strong> Run the saved Random Forest pipeline on your inputs.</li>
                <li><strong>Understand the predicted failure probability:</strong> Review the percentage estimate (0% to 100%).</li>
                <li><strong>Understand Normal vs. Failure Risk:</strong> Compare the status banner and KPIs.</li>
                <li><strong>Understand the 0.40 decision threshold:</strong> Probabilities &ge; 40% are flagged as <em>Failure Risk</em>; &lt; 40% are <em>Normal</em>.</li>
                <li><strong>Review recommended actions:</strong> Follow the inspection or routine monitoring guidance shown.</li>
                <li><strong>Use Batch Analysis:</strong> Upload a CSV file with the six required columns to score multiple machines and download the report.</li>
            </ol>
            <p style="margin:0.5rem 0 0 0; font-size:0.86rem;">
                <strong>Quick Example:</strong> Select <code>Type = M</code>, <code>Air temperature = 298.1 K</code>,
                <code>Process temperature = 308.6 K</code>, <code>Rotational speed = 1551 RPM</code>,
                <code>Torque = 42.8 Nm</code>, <code>Tool wear = 0 min</code> &rarr; click <em>Predict Machine Failure</em>
                to see <code>0.0%</code> (<em>Normal</em>).
            </p>
        </div>
        """
    )

    # Feature 3: Complete Input Guide
    st.markdown("#### Input Parameter Guide (AI4I 2020 Dataset Reference)")
    st.info(
        "Important: The minimum and maximum values below are **AI4I 2020 dataset ranges**, "
        "**not** guaranteed safe operating limits or engineering safety limits."
    )
    input_guide_df = pd.DataFrame(
        [
            {
                "Input Feature": "Product Type",
                "Unit": "Category (L, M, H)",
                "Dataset Range": "L, M, H",
                "Meaning & Why It Matters": "Product quality variant in the dataset; captures manufacturing grade differences.",
                "Example": "M",
            },
            {
                "Input Feature": "Air Temperature",
                "Unit": "Kelvin (K)",
                "Dataset Range": "295.3 – 304.5 K",
                "Meaning & Why It Matters": "Ambient air temperature around the machine; affects heat dissipation.",
                "Example": "298.1 K",
            },
            {
                "Input Feature": "Process Temperature",
                "Unit": "Kelvin (K)",
                "Dataset Range": "305.7 – 313.8 K",
                "Meaning & Why It Matters": "Internal machining temperature; small or abnormal thermal deltas can signal heat-dissipation failure.",
                "Example": "308.6 K",
            },
            {
                "Input Feature": "Rotational Speed",
                "Unit": "RPM",
                "Dataset Range": "1168 – 2886 RPM",
                "Meaning & Why It Matters": "Spindle speed; combined with torque, determines mechanical power and stress.",
                "Example": "1551 RPM",
            },
            {
                "Input Feature": "Torque",
                "Unit": "Newton-meters (Nm)",
                "Dataset Range": "3.8 – 76.6 Nm",
                "Meaning & Why It Matters": "Applied shaft torque; high torque under high tool wear increases overstrain failure risk.",
                "Example": "42.8 Nm",
            },
            {
                "Input Feature": "Tool Wear",
                "Unit": "Minutes (min)",
                "Dataset Range": "0 – 253 min",
                "Meaning & Why It Matters": "Cumulative cutting-tool usage time; higher wear strongly increases tool-wear failure risk.",
                "Example": "0 min",
            },
        ]
    )
    st.dataframe(input_guide_df, width="stretch", hide_index=True)

    # Feature 4 & Feature 6 side by side
    col_types, col_thresh = st.columns(2, gap="medium")
    with col_types:
        render_html(
            """
            <div class="section-card">
                <div class="section-heading">Product Types Explained (L, M, H)</div>
                <p class="section-caption">
                    Product types are quality categories from the dataset. They are <strong>not</strong> failure levels,
                    do <strong>not</strong> directly determine the prediction, and should <strong>not</strong> be confused
                    with the 0.40 decision threshold.
                </p>
            </div>
            """
        )
        type_df = pd.DataFrame(
            [
                {"Code": "L", "Category": "Low quality variant", "Notes": "Standard/low-grade product variant in the dataset."},
                {"Code": "M", "Category": "Medium quality variant", "Notes": "Mid-grade product variant in the dataset."},
                {"Code": "H", "Category": "High quality variant", "Notes": "High-grade product variant in the dataset."},
            ]
        )
        st.dataframe(type_df, width="stretch", hide_index=True)

    with col_thresh:
        render_html(
            """
            <div class="section-card">
                <div class="section-heading">Failure Probability &amp; 0.40 Decision Threshold</div>
                <ul style="margin:0.5rem 0 0.5rem 1.2rem; line-height:1.6; font-size:0.88rem;">
                    <li><strong>Failure Probability:</strong> The Random Forest model's estimated probability of the positive failure class (0%–100%).</li>
                    <li><strong>Decision Threshold (0.40 / 40%):</strong> Preserved classification cutoff used to convert probability into a status.</li>
                    <li><strong>Failure Risk:</strong> Assigned when predicted probability is <strong>&ge; 0.40 (40%)</strong>.</li>
                    <li><strong>Normal:</strong> Assigned when predicted probability is <strong>&lt; 0.40 (40%)</strong>.</li>
                </ul>
                <p style="margin:0.5rem 0 0 0; font-size:0.82rem;">
                    <strong>Disclaimer:</strong> Model predictions are statistical estimates, not guaranteed real-world outcomes.
                </p>
            </div>
            """
        )

    # Feature 7: Batch CSV Guidance
    render_html(
        """
        <div class="section-card">
            <div class="section-heading">Batch CSV Analysis Guide</div>
            <p class="section-caption">
                A <strong>CSV (Comma-Separated Values)</strong> file stores tabular machine records where each row is one machine
                and each column is a sensor reading.
            </p>
            <ul style="margin:0.65rem 0 0 1.2rem; line-height:1.62; font-size:0.88rem;">
                <li><strong>Exact 6 Required Columns:</strong> <code>Type</code>, <code>Air temperature [K]</code>, <code>Process temperature [K]</code>, <code>Rotational speed [rpm]</code>, <code>Torque [Nm]</code>, <code>Tool wear [min]</code>.</li>
                <li><strong>Prepare &amp; Upload:</strong> Download the sample template on the <em>Batch Analysis</em> page, populate your rows in UTF-8 CSV format, and upload it via the file uploader.</li>
                <li><strong>Interpret Results:</strong> The app appends <code>Failure Probability (%)</code> and <code>Machine Status</code> (<code>Normal</code> or <code>Failure Risk</code> at the 0.40 threshold) and summarizes counts.</li>
                <li><strong>Download Report:</strong> Click <em>Download Prediction Results</em> to export the scored CSV for maintenance teams.</li>
            </ul>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def render_dashboard(model: Any, threshold: float) -> None:
    """Render the active enterprise dashboard view."""
    inject_dashboard_css(st.session_state["theme_mode"])
    render_sidebar(threshold)
    render_top_navigation(threshold)

    active_page = st.session_state["active_page"]
    if active_page == "Dashboard":
        render_dashboard_page(model, threshold)
    elif active_page == "Single Machine Prediction":
        render_single_prediction_page(model, threshold)
    elif active_page == "Batch Analysis":
        render_batch_analysis_page(model, threshold)
    elif active_page == "How to Use":
        render_how_to_use_page()
    elif active_page == "About Model":
        render_about_model_page(model, threshold)
    else:
        render_dashboard_page(model, threshold)


def main() -> None:
    """Main Streamlit application entry point."""
    inject_shared_css()
    init_session_state()

    if not st.session_state["entered_dashboard"]:
        render_landing_page()
        return

    try:
        model, threshold = load_model_package(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Failed to load saved model package: {exc}")
        st.stop()

    render_dashboard(model, threshold)


if __name__ == "__main__":
    main()

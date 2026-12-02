"""Streamlit UI for Shift Happens.

Provides a web interface for:
  1. Entering natural-language scheduling requests
  2. Viewing generated schedules as tables and charts
  3. Running what-if simulations with side-by-side comparison

Requires GEMINI_API_KEY environment variable for live LLM parsing.
Falls back to a direct Scenario builder if no key is available.
"""

from __future__ import annotations

import contextlib
import html
import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shift_happens.models.scenario import (
    ConstraintPriority,
    Employee,
    Scenario,
    ShiftRequirement,
    ShiftType,
    WorkloadLimits,
)
from shift_happens.models.solution import ScheduleSolution, SolverStatus
from shift_happens.explanation.explainer import (
    describe_change,
    explain_schedule,
    explain_simulation,
)
from shift_happens.simulation.engine import (
    ChangeStaffingRequirement,
    ChangeWorkloadLimit,
    SetEmployeeUnavailable,
    SimulationStatus,
    simulate,
)
from shift_happens.solver.scheduler import solve


# ==================================================================
# Design tokens & navigation constants
# ==================================================================

_BG = "#F9FAFB"
_CARD_BG = "#FFFFFF"
_BORDER = "#E5E7EB"
_TEXT = "#111827"
_TEXT_MUTED = "#6B7280"
_PRIMARY = "#6366F1"
_PRIMARY_HOVER = "#4F46E5"
_PRIMARY_DARK = "#5C2D91"
_PRIMARY_TINT = "#EEF2FF"
_PRIMARY_BORDER = "#C7D2FE"
_CORAL = "#F87171"
_CORAL_ALERT = "#EF4444"
_CORAL_TINT = "#FEF2F2"
_CORAL_BORDER = "#FECACA"
_SLATE_LIGHT = "#F3F4F6"
_SLATE_MID = "#9CA3AF"

_NAV_ITEMS = [
    ("Create Scenario", ":material/add_circle:"),
    ("Schedule Dashboard", ":material/calendar_view_week:"),
    ("Analytics & Explanation", ":material/monitoring:"),
    ("What-If Simulation", ":material/science:"),
]


# ==================================================================
# Page configuration
# ==================================================================

st.set_page_config(
    page_title="Shift Happens",
    page_icon=":material/calendar_view_week:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==================================================================
# Global CSS injection
# ==================================================================


def _inject_css() -> None:
    """Inject global CSS for the Light SaaS visual theme."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        /* ---- Hide default Streamlit chrome ---- */
        section[data-testid="stSidebar"] { display: none !important; }
        button[data-testid="stSidebarCollapsedControl"] { display: none !important; }
        [data-testid="stStatusWidget"] { display: none !important; visibility: hidden !important; }
        [data-testid="stToolbar"] { display: none !important; }
        #MainMenu { visibility: hidden; display: none !important; }
        footer { visibility: hidden; display: none !important; }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
            overflow: hidden !important;
            pointer-events: none;
        }

        /* ---- Global typography & canvas ---- */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #111827;
        }
        .stApp {
            background-color: #F9FAFB;
            color: #111827;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        h1, h2, h3, h4 {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            color: #111827;
            letter-spacing: -0.02em;
        }

        /* ---- Full-width Top Header ---- */
        .sh-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 14px 28px;
            margin: -1rem -1rem 1.75rem -1rem;
            background: #FFFFFF;
            border-bottom: 1px solid #E5E7EB;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }
        .sh-topbar-left {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .sh-topbar-logo {
            height: 38px;
            width: 38px;
            flex-shrink: 0;
        }
        .sh-topbar-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 19px;
            font-weight: 800;
            color: #111827;
            letter-spacing: 0.04em;
            line-height: 1.15;
        }
        .sh-topbar-subtitle {
            font-size: 12px;
            font-weight: 500;
            color: #6B7280;
            margin-top: 1px;
        }
        .sh-topbar-right {
            display: flex;
            align-items: center;
            gap: 10px;
            background: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-radius: 999px;
            padding: 5px 6px 5px 14px;
        }
        .sh-greeting {
            font-size: 13px;
            color: #111827;
            font-weight: 500;
        }
        .sh-avatar {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background: #6366F1;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 0.03em;
        }

        /* ---- Page Header inside workspace ---- */
        .sh-page-header {
            margin-bottom: 18px;
        }
        .sh-page-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 24px;
            font-weight: 700;
            color: #111827;
            margin: 0;
            line-height: 1.25;
        }
        .sh-page-desc {
            font-size: 14px;
            color: #6B7280;
            margin: 4px 0 0 0;
        }

        /* ---- SaaS Card Styling for st.container(border=True) ---- */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB !important;
            border-radius: 8px !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }

        /* ---- Section Headers ---- */
        .sh-section-label {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #6B7280;
            margin-bottom: 8px;
        }
        .sh-card-title {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 16px;
            font-weight: 700;
            color: #111827;
            margin: 0 0 4px 0;
        }
        .sh-card-subtitle {
            font-size: 13px;
            color: #6B7280;
            margin: 0 0 14px 0;
        }

        /* ---- Hero Banner ---- */
        .sh-hero {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-left: 4px solid #6366F1;
            border-radius: 8px;
            padding: 24px 28px;
            margin-bottom: 20px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }
        .sh-hero h2 {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 20px;
            font-weight: 700;
            color: #111827;
            margin: 0 0 6px 0;
        }
        .sh-hero p {
            font-size: 14px;
            color: #6B7280;
            margin: 0 0 14px 0;
            line-height: 1.55;
        }
        .sh-pipeline {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .sh-pipeline-step {
            background: #EEF2FF;
            border: 1px solid #C7D2FE;
            border-radius: 6px;
            padding: 4px 10px;
            font-size: 12px;
            font-weight: 600;
            color: #4F46E5;
        }
        .sh-pipeline-arrow {
            color: #9CA3AF;
            font-size: 12px;
            font-weight: 600;
        }

        /* ---- KPI Cards ---- */
        .sh-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 18px 20px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
            position: relative;
            overflow: hidden;
        }
        .sh-kpi-card::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: #6366F1;
        }
        .sh-kpi-card.sh-kpi-coral::before {
            background: #F87171;
        }
        .sh-kpi-label {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #6B7280;
            margin-bottom: 6px;
        }
        .sh-kpi-value {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 28px;
            font-weight: 700;
            color: #111827;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .sh-kpi-value-primary { color: #6366F1; }
        .sh-kpi-value-coral { color: #EF4444; }
        .sh-kpi-sub {
            font-size: 12px;
            color: #6B7280;
            margin-top: 6px;
        }

        /* ---- Modern Shift Block Grid ---- */
        .sh-board {
            display: flex;
            flex-direction: column;
            gap: 10px;
            margin-top: 8px;
            margin-bottom: 16px;
        }
        .sh-day-row {
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
            display: grid;
            grid-template-columns: 96px 1fr;
            gap: 16px;
            align-items: start;
        }
        .sh-day-badge {
            background: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-radius: 6px;
            padding: 8px 10px;
            text-align: center;
        }
        .sh-day-num {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 14px;
            font-weight: 700;
            color: #111827;
        }
        .sh-day-count {
            font-size: 11px;
            color: #6B7280;
            margin-top: 2px;
        }
        .sh-shift-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 10px;
        }
        .sh-shift-block {
            background: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-left: 3px solid #6366F1;
            border-radius: 6px;
            padding: 10px 12px;
        }
        .sh-shift-block-empty {
            background: #FEF2F2;
            border: 1px dashed #FECACA;
            border-left: 3px solid #F87171;
            border-radius: 6px;
            padding: 10px 12px;
        }
        .sh-shift-name {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6B7280;
            margin-bottom: 6px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .sh-shift-block-empty .sh-shift-name {
            color: #EF4444;
        }
        .sh-emp-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
        }
        .sh-emp-pill {
            background: #FFFFFF;
            border: 1px solid #C7D2FE;
            color: #111827;
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 12px;
            font-weight: 500;
        }
        .sh-unassigned-pill {
            background: #FFFFFF;
            border: 1px solid #FECACA;
            color: #EF4444;
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 12px;
            font-weight: 600;
        }

        /* ---- Status Card in Right Nav ---- */
        .sh-active-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
        }
        .sh-active-title {
            font-weight: 600;
            font-size: 14px;
            color: #111827;
            line-height: 1.3;
            word-break: break-word;
        }
        .sh-active-meta {
            font-size: 12px;
            color: #6B7280;
            margin-top: 3px;
            line-height: 1.4;
        }
        .sh-status-pill {
            display: inline-flex;
            align-items: center;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .sh-status-pill-active {
            background: #EEF2FF;
            color: #4F46E5;
            border: 1px solid #C7D2FE;
        }
        .sh-status-pill-empty {
            background: #FEF2F2;
            color: #EF4444;
            border: 1px solid #FECACA;
        }

        /* ---- Queued change item ---- */
        .sh-change-item {
            background: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-left: 3px solid #6366F1;
            border-radius: 6px;
            padding: 8px 12px;
            font-size: 13px;
            color: #111827;
            margin-bottom: 6px;
        }

        /* ---- Buttons ---- */
        .stButton > button[kind="primary"] {
            background-color: #6366F1;
            color: #FFFFFF;
            border: 1px solid #6366F1;
            border-radius: 8px;
            font-weight: 600;
            font-size: 14px;
            box-shadow: 0 1px 2px rgba(99, 102, 241, 0.2);
            transition: all 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #4F46E5;
            border-color: #4F46E5;
        }
        .stButton > button[kind="secondary"] {
            background-color: #FFFFFF;
            color: #111827;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            font-weight: 500;
            font-size: 14px;
            transition: all 0.15s ease;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: #EEF2FF;
            border-color: #6366F1;
            color: #4F46E5;
        }

        /* ---- Download Button ---- */
        .stDownloadButton > button {
            background-color: #FFFFFF;
            color: #4F46E5;
            border: 1px solid #C7D2FE;
            border-radius: 8px;
            font-weight: 600;
            font-size: 13px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
        }
        .stDownloadButton > button:hover {
            background-color: #EEF2FF;
            border-color: #6366F1;
            color: #4F46E5;
        }

        /* ---- Inputs & Expanders ---- */
        .stTextArea textarea,
        .stTextInput input,
        .stNumberInput input {
            background-color: #FFFFFF !important;
            border-color: #E5E7EB !important;
            border-radius: 8px !important;
            color: #111827 !important;
        }
        .stTextArea textarea:focus,
        .stTextInput input:focus,
        .stNumberInput input:focus {
            border-color: #6366F1 !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.15) !important;
        }
        div[data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
        }

        /* ---- Plotly transparent background ---- */
        .js-plotly-plot .plotly .main-svg {
            background: transparent !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==================================================================
# Global Header
# ==================================================================


def _render_header() -> None:
    """Render the full-width top header with SVG logo and mock auth badge."""
    logo_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" fill="none" class="sh-topbar-logo">'
        '<rect x="3" y="3" width="42" height="42" rx="10" fill="#EEF2FF" stroke="#6366F1" stroke-width="2"/>'
        '<rect x="10" y="11" width="16" height="6" rx="3" fill="#6366F1"/>'
        '<rect x="29" y="11" width="9" height="6" rx="3" fill="#C7D2FE"/>'
        '<rect x="10" y="21" width="9" height="6" rx="3" fill="#C7D2FE"/>'
        '<rect x="22" y="21" width="16" height="6" rx="3" fill="#6366F1"/>'
        '<rect x="10" y="31" width="14" height="6" rx="3" fill="#6366F1"/>'
        '<rect x="27" y="31" width="11" height="6" rx="3" fill="#F87171"/>'
        '</svg>'
    )
    st.markdown(
        '<div class="sh-topbar">'
        '  <div class="sh-topbar-left">'
        '    ' + logo_svg +
        '    <div>'
        '      <div class="sh-topbar-title">SHIFT HAPPENS</div>'
        '      <div class="sh-topbar-subtitle">AI-Powered Decision &amp; Simulation Engine</div>'
        '    </div>'
        '  </div>'
        '  <div class="sh-topbar-right">'
        '    <span class="sh-greeting">Hi, inte</span>'
        '    <div class="sh-avatar">AR</div>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ==================================================================
# Session state helpers
# ==================================================================


def _init_state() -> None:
    """Initialize session state keys on first run."""
    defaults = {
        "scenario": None,
        "solution": None,
        "pipeline_errors": [],
        "pipeline_warnings": [],
        "sim_result": None,
        "active_page": "Create Scenario",
        "_input_mode": "nl",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


# ==================================================================
# Demo names
# ==================================================================

_DEMO_NAMES = [
    "Amit",
    "Reena",
    "Rohan",
    "Ananya",
    "Vikram",
    "Neha",
    "Kartik",
    "Divya",
    "Arjun",
    "Nita",
]


def _format_ui_day_refs(text: str) -> str:
    """Convert 0-based 'day N' substrings to 1-based 'Day N+1' for display."""
    return re.sub(
        r"\bday (\d+)\b",
        lambda m: "Day {}".format(int(m.group(1)) + 1),
        text,
        flags=re.IGNORECASE,
    )


# ==================================================================
# Pipeline runners (logic unchanged)
# ==================================================================


def _run_pipeline(request: str, timeout: float, show_spinner: bool = True) -> None:
    """Run the full NL -> parse -> validate -> solve pipeline."""
    from shift_happens.llm.provider import GoogleGeminiProvider, ProviderError
    from shift_happens.pipeline import PipelineStatus, schedule

    st.session_state.scenario = None
    st.session_state.solution = None
    st.session_state.pipeline_errors = []
    st.session_state.pipeline_warnings = []
    st.session_state.sim_result = None

    spinner_ctx = (
        st.spinner("Parsing request and generating schedule...")
        if show_spinner
        else contextlib.nullcontext()
    )
    with spinner_ctx:
        try:
            provider = GoogleGeminiProvider()
        except ProviderError as exc:
            st.session_state.pipeline_errors = [
                "Provider setup failed: {}".format(exc)
            ]
            return

        result = schedule(request, provider, solver_timeout_s=timeout)

    st.session_state.pipeline_warnings = result.warnings

    if result.status == PipelineStatus.SUCCESS:
        st.session_state.scenario = result.scenario
        st.session_state.solution = result.solution
    elif result.status == PipelineStatus.INFEASIBLE:
        st.session_state.scenario = result.scenario
        st.session_state.solution = result.solution
        st.session_state.pipeline_errors = result.errors
    else:
        st.session_state.scenario = result.scenario
        st.session_state.pipeline_errors = result.errors


def _run_demo(
    num_employees: int,
    num_days: int,
    shift_names: list[str],
    min_per_shift: int,
    max_shifts: int | None,
    min_days_off: int | None,
    timeout: float,
    show_spinner: bool = True,
) -> None:
    """Build and solve a demo scenario."""
    st.session_state.scenario = None
    st.session_state.solution = None
    st.session_state.pipeline_errors = []
    st.session_state.pipeline_warnings = []
    st.session_state.sim_result = None

    employees = [
        Employee(id=_DEMO_NAMES[i].lower(), name=_DEMO_NAMES[i])
        for i in range(num_employees)
    ]
    shift_types = [ShiftType(name=n) for n in shift_names]
    reqs = [
        ShiftRequirement(day=d, shift_type=s, min_employees=min_per_shift)
        for d in range(num_days) for s in shift_names
    ]

    wl = WorkloadLimits()
    if max_shifts is not None:
        wl = WorkloadLimits(
            max_shifts_per_employee=max_shifts,
            min_days_off=min_days_off,
        )

    try:
        scenario = Scenario(
            name="Demo Scenario",
            num_days=num_days,
            employees=employees,
            shift_types=shift_types,
            shift_requirements=reqs,
            workload_limits=wl,
        )
    except Exception as exc:
        st.session_state.pipeline_errors = [
            "Invalid scenario: {}".format(exc)
        ]
        return

    from shift_happens.validation.validator import validate_scenario
    validation = validate_scenario(scenario)
    if not validation.valid:
        st.session_state.pipeline_errors = validation.errors
        st.session_state.pipeline_warnings = validation.warnings
        return

    st.session_state.pipeline_warnings = validation.warnings

    spinner_ctx = (
        st.spinner("Solving schedule...")
        if show_spinner
        else contextlib.nullcontext()
    )
    with spinner_ctx:
        try:
            solution = solve(scenario, timeout_s=timeout)
        except Exception as exc:
            st.session_state.pipeline_errors = [
                "Solver error: {}".format(exc)
            ]
            return

    st.session_state.scenario = scenario
    st.session_state.solution = solution

    if solution.status == SolverStatus.INFEASIBLE:
        reason = solution.infeasibility_reason or "No feasible schedule for these constraints."
        st.session_state.pipeline_errors = [reason]


def _maybe_redirect_to_dashboard() -> None:
    """Redirect to Schedule Dashboard when a feasible/optimal schedule is produced."""
    solution: ScheduleSolution | None = st.session_state.get("solution")
    if solution is not None and solution.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
        st.session_state.active_page = "Schedule Dashboard"
        st.rerun()


# ==================================================================
# Data transformation (tested — preserve signature & output exactly)
# ==================================================================


def _assignments_to_df(scenario: Scenario, solution: ScheduleSolution) -> pd.DataFrame:
    """Pivot assignments into a Day x Shift grid showing employee names."""
    shift_names = [s.name for s in scenario.shift_types]

    grid: dict[str, list[str]] = {}
    for day in range(scenario.num_days):
        row_key = "Day {}".format(day + 1)
        row: dict[str, str] = {}
        for shift in shift_names:
            names = sorted(
                a.employee_name
                for a in solution.assignments
                if a.day == day and a.shift_type == shift
            )
            row[shift] = ", ".join(names) if names else "\u2014"
        grid[row_key] = row

    df = pd.DataFrame.from_dict(grid, orient="index")
    df.columns.name = "Shift"
    return df


def _style_schedule_df(df: pd.DataFrame):
    """Apply Light SaaS visual styling to the schedule DataFrame."""
    def _highlight_cell(val: object) -> str:
        if val == "\u2014" or not str(val).strip():
            return "background-color: #FEF2F2; color: #EF4444; font-weight: 600;"
        return "background-color: #FFFFFF; color: #111827; font-weight: 500;"

    return df.style.map(_highlight_cell).set_properties(**{
        "border-color": "#E5E7EB",
        "font-size": "13px",
    })


# ==================================================================
# Plotly theme helpers (Purple / Coral / Slate-Grey palette)
# ==================================================================

_CHART_PALETTE = [
    _PRIMARY,       # #6366F1 Vibrant Purple
    _CORAL,         # #F87171 Soft Coral
    "#818CF8",      # Soft Indigo
    _SLATE_MID,     # #9CA3AF Muted Slate Grey
    _PRIMARY_DARK,  # #5C2D91 Deep Purple
    "#CBD5E1",      # Cool Light Grey
]

_CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(
        color=_TEXT,
        family="Inter, Plus Jakarta Sans, sans-serif",
        size=12,
    ),
    title_font=dict(
        color=_TEXT,
        family="Plus Jakarta Sans, Inter, sans-serif",
        size=15,
    ),
    margin=dict(l=36, r=16, t=48, b=36),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        bgcolor="rgba(0,0,0,0)",
        font=dict(size=11, color=_TEXT_MUTED),
    ),
    xaxis=dict(
        showgrid=False,
        linecolor=_BORDER,
        tickfont=dict(color=_TEXT_MUTED, size=11),
    ),
    yaxis=dict(
        gridcolor=_BORDER,
        gridwidth=1,
        zerolinecolor=_BORDER,
        tickfont=dict(color=_TEXT_MUTED, size=11),
    ),
)


# ==================================================================
# UI Helpers
# ==================================================================


def _page_header(title: str, subtitle: str) -> None:
    """Render a clean page header inside the main workspace."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.markdown(
        '<div class="sh-page-header">'
        '<h1 class="sh-page-title">{}</h1>'
        '<p class="sh-page-desc">{}</p>'
        '</div>'.format(safe_title, safe_sub),
        unsafe_allow_html=True,
    )


def _kpi_card(
    label: str,
    value: str,
    sub: str = "",
    variant: str = "primary",
) -> str:
    """Return HTML for a styled Light SaaS KPI card."""
    card_cls = "sh-kpi-card"
    val_cls = "sh-kpi-value"
    if variant == "coral":
        card_cls += " sh-kpi-coral"
        val_cls += " sh-kpi-value-coral"
    elif variant == "accent":
        val_cls += " sh-kpi-value-primary"

    sub_html = '<div class="sh-kpi-sub">{}</div>'.format(html.escape(sub)) if sub else ""
    return (
        '<div class="{card_cls}">'
        '<div class="sh-kpi-label">{label}</div>'
        '<div class="{val_cls}">{value}</div>'
        '{sub_html}'
        '</div>'
    ).format(
        card_cls=card_cls,
        label=html.escape(label),
        val_cls=val_cls,
        value=html.escape(value),
        sub_html=sub_html,
    )


def _render_shift_blocks(scenario: Scenario, solution: ScheduleSolution) -> None:
    """Render the schedule as modern SaaS shift block cards."""
    shift_names = [s.name for s in scenario.shift_types]
    req_map: dict[tuple[int, str], int] = {
        (r.day, r.shift_type): r.min_employees
        for r in scenario.shift_requirements
    }

    rows_html: list[str] = ['<div class="sh-board">']
    for day in range(scenario.num_days):
        day_assignments = [a for a in solution.assignments if a.day == day]
        total_day_staff = len(day_assignments)

        blocks_html: list[str] = []
        for shift in shift_names:
            names = sorted(
                a.employee_name for a in day_assignments if a.shift_type == shift
            )
            min_req = req_map.get((day, shift), 0)
            safe_shift = html.escape(shift)
            req_tag = "min {}".format(min_req) if min_req > 0 else "optional"

            if names:
                pills = "".join(
                    '<span class="sh-emp-pill">{}</span>'.format(html.escape(n))
                    for n in names
                )
                blocks_html.append(
                    '<div class="sh-shift-block">'
                    '<div class="sh-shift-name"><span>{}</span><span>{} &middot; {}</span></div>'
                    '<div class="sh-emp-pills">{}</div>'
                    '</div>'.format(safe_shift, len(names), req_tag, pills)
                )
            else:
                blocks_html.append(
                    '<div class="sh-shift-block-empty">'
                    '<div class="sh-shift-name"><span>{}</span><span>{}</span></div>'
                    '<div class="sh-emp-pills"><span class="sh-unassigned-pill">Unassigned</span></div>'
                    '</div>'.format(safe_shift, req_tag)
                )

        rows_html.append(
            '<div class="sh-day-row">'
            '  <div class="sh-day-badge">'
            '    <div class="sh-day-num">Day {day}</div>'
            '    <div class="sh-day-count">{cnt} assigned</div>'
            '  </div>'
            '  <div class="sh-shift-grid">{blocks}</div>'
            '</div>'.format(
                day=day + 1,
                cnt=total_day_staff,
                blocks="".join(blocks_html),
            )
        )
    rows_html.append("</div>")
    st.markdown("".join(rows_html), unsafe_allow_html=True)


# ==================================================================
# View 1: Create Scenario
# ==================================================================


def _create_scenario_view() -> None:
    """Render the scenario creation view inside a constrained readable container."""
    _page_header(
        "Create Scheduling Scenario",
        "Describe workforce constraints in plain English or configure parameters directly.",
    )

    _, center_col, _ = st.columns([0.6, 5.8, 0.6])

    with center_col:
        scenario = st.session_state.scenario
        errors = st.session_state.pipeline_errors

        if scenario is None and not errors:
            st.markdown(
                '<div class="sh-hero">'
                '<h2>Deterministic Shift Optimization</h2>'
                '<p>Natural-language constraints are parsed into a validated schema and '
                'solved mathematically by OR-Tools CP-SAT. Nothing is fabricated.</p>'
                '<div class="sh-pipeline">'
                '<span class="sh-pipeline-step">1. Request</span>'
                '<span class="sh-pipeline-arrow">&rarr;</span>'
                '<span class="sh-pipeline-step">2. LLM Parse</span>'
                '<span class="sh-pipeline-arrow">&rarr;</span>'
                '<span class="sh-pipeline-step">3. Pydantic Validate</span>'
                '<span class="sh-pipeline-arrow">&rarr;</span>'
                '<span class="sh-pipeline-step">4. OR-Tools Solve</span>'
                '<span class="sh-pipeline-arrow">&rarr;</span>'
                '<span class="sh-pipeline-step">5. Schedule Dashboard</span>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        solution = st.session_state.solution
        if errors and (
            solution is None
            or solution.status not in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
        ):
            if solution and solution.status == SolverStatus.INFEASIBLE:
                st.error(
                    "No feasible schedule exists for these constraints.",
                    icon=":material/error:",
                )
            else:
                st.error("Schedule generation failed.", icon=":material/error:")
            for e in errors:
                st.warning(e, icon=":material/warning:")

        warnings = st.session_state.pipeline_warnings
        if warnings:
            for w in warnings:
                st.info(w, icon=":material/info:")

        # Mode switch inside constrained card
        with st.container(border=True):
            st.markdown(
                '<div class="sh-section-label">Input Mode</div>',
                unsafe_allow_html=True,
            )
            current_mode = st.session_state.get("_input_mode", "nl")
            m1, m2 = st.columns(2)
            with m1:
                if st.button(
                    "Natural Language (LLM)",
                    icon=":material/psychology:",
                    use_container_width=True,
                    type="primary" if current_mode == "nl" else "secondary",
                    key="mode_btn_nl",
                ):
                    st.session_state["_input_mode"] = "nl"
                    st.rerun()
            with m2:
                if st.button(
                    "Quick Demo (No API Key)",
                    icon=":material/bolt:",
                    use_container_width=True,
                    type="primary" if current_mode == "demo" else "secondary",
                    key="mode_btn_demo",
                ):
                    st.session_state["_input_mode"] = "demo"
                    st.rerun()

            st.divider()

            if st.session_state.get("_input_mode", "nl") == "nl":
                _nl_input_form()
            else:
                _demo_input_form()


def _nl_input_form() -> None:
    """Natural-language input form constrained to readable proportions."""
    st.markdown(
        '<div class="sh-card-title">Natural Language Request</div>'
        '<div class="sh-card-subtitle">Specify staff count, shifts, horizon, days off, and individual restrictions.</div>',
        unsafe_allow_html=True,
    )

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        st.warning(
            "GEMINI_API_KEY is not set in the environment. Switch to Quick Demo mode "
            "above to run the solver without an API key.",
            icon=":material/key_off:",
        )

    request_text = st.text_area(
        "Scheduling request",
        placeholder=(
            "Schedule 6 employees (Reena, Amit, Rohan, Ananya, Vikram, Neha) "
            "across morning and night shifts for 7 days. Each shift needs 2 people. "
            "Everyone gets at least 2 days off. Reena cannot work night shifts."
        ),
        height=140,
        label_visibility="collapsed",
    )

    t_col, _ = st.columns([1, 1])
    with t_col:
        timeout = st.slider("Solver timeout (seconds)", 5, 120, 60)

    btn_col, _ = st.columns([1, 2])
    with btn_col:
        generate_clicked = st.button(
            "Generate Schedule",
            icon=":material/play_arrow:",
            type="primary",
            key="nl_generate_btn",
        )

    if generate_clicked:
        if not request_text.strip():
            st.error("Please enter a scheduling request.", icon=":material/error:")
            return
        if not api_key:
            st.error(
                "GEMINI_API_KEY is not set. Use Quick Demo mode or set the "
                "environment variable and restart the app.",
                icon=":material/key_off:",
            )
            return
        with st.status("Generating optimal schedule...", expanded=True) as status_box:
            st.write("Parsing constraints and running CP-SAT solver...")
            _run_pipeline(request_text.strip(), timeout, show_spinner=False)
            sol = st.session_state.get("solution")
            if sol is not None and sol.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
                status_box.update(
                    label="Schedule ready. Opening Schedule Dashboard...",
                    state="complete",
                    expanded=False,
                )
            else:
                status_box.update(
                    label="Schedule generation did not succeed.",
                    state="error",
                    expanded=True,
                )
        _maybe_redirect_to_dashboard()


def _demo_input_form() -> None:
    """Quick demo form grouped cleanly into Workforce, Shifts, and Limits."""
    st.markdown(
        '<div class="sh-card-title">Quick Demo Configuration</div>'
        '<div class="sh-card-subtitle">Build a structured scenario directly without requiring an LLM API key.</div>',
        unsafe_allow_html=True,
    )

    grp1, grp2, grp3 = st.columns(3, gap="medium")

    with grp1:
        st.markdown('<div class="sh-section-label">Workforce</div>', unsafe_allow_html=True)
        num_employees = st.slider("Employees", 3, 10, 5)
        num_days = st.slider("Days", 1, 14, 7)

    with grp2:
        st.markdown('<div class="sh-section-label">Shifts</div>', unsafe_allow_html=True)
        shift_options = st.multiselect(
            "Shift types",
            ["morning", "afternoon", "night"],
            default=["morning", "night"],
        )
        if not shift_options:
            shift_options = ["morning"]

        min_per_shift = st.number_input(
            "Min employees per shift", 1, num_employees, min(2, num_employees)
        )

    with grp3:
        st.markdown('<div class="sh-section-label">Limits</div>', unsafe_allow_html=True)
        use_workload = st.checkbox("Add workload limits", value=True)
        max_shifts = None
        min_days_off = None
        if use_workload:
            default_max = min(
                num_days,
                max(1, (num_days * len(shift_options) * min_per_shift) // num_employees + 1),
            )
            max_shifts = st.number_input(
                "Max shifts per employee", 1, num_days, default_max
            )
            min_days_off = st.number_input(
                "Min days off", 0, num_days - 1, min(2, num_days - 1)
            )

    t_col, _ = st.columns([1, 1])
    with t_col:
        timeout = st.slider("Solver timeout (seconds)", 5, 120, 60, key="demo_timeout")

    btn_col, _ = st.columns([1, 2])
    with btn_col:
        generate_clicked = st.button(
            "Generate Schedule",
            icon=":material/play_arrow:",
            type="primary",
            key="demo_generate_btn",
        )

    if generate_clicked:
        with st.status("Generating optimal schedule...", expanded=True) as status_box:
            st.write("Parsing constraints and running CP-SAT solver...")
            _run_demo(
                num_employees,
                num_days,
                shift_options,
                min_per_shift,
                max_shifts,
                min_days_off,
                timeout,
                show_spinner=False,
            )
            sol = st.session_state.get("solution")
            if sol is not None and sol.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
                status_box.update(
                    label="Schedule ready. Opening Schedule Dashboard...",
                    state="complete",
                    expanded=False,
                )
            else:
                status_box.update(
                    label="Schedule generation did not succeed.",
                    state="error",
                    expanded=True,
                )
        _maybe_redirect_to_dashboard()


# ==================================================================
# View 2: Schedule Dashboard
# ==================================================================


def _schedule_dashboard_view() -> None:
    """Display KPI cards, modern shift blocks, styled grid, and CSV export."""
    scenario: Scenario | None = st.session_state.scenario
    solution: ScheduleSolution | None = st.session_state.solution

    _page_header(
        "Schedule Dashboard",
        scenario.name if scenario is not None else "Solved shift roster and coverage metrics.",
    )

    if solution is None or solution.status not in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
        st.info(
            "No active schedule yet. Create one from the Create Scenario page.",
            icon=":material/info:",
        )
        return

    warnings = st.session_state.pipeline_warnings
    if warnings:
        for w in warnings:
            st.warning(w, icon=":material/warning:")

    m = solution.metrics
    if m:
        unfilled = sum(
            1
            for d in range(scenario.num_days)
            for s in scenario.shift_types
            if not any(a.day == d and a.shift_type == s.name for a in solution.assignments)
        )
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                _kpi_card(
                    "Solver Status",
                    solution.status.value.title(),
                    "{:.2f}s solve time".format(solution.solve_time_s)
                    if hasattr(solution, "solve_time_s") and solution.solve_time_s is not None
                    else "Verified feasible",
                    variant="accent",
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                _kpi_card(
                    "Assignments",
                    str(m.total_assignments),
                    "{} employees across {} days".format(len(scenario.employees), scenario.num_days),
                ),
                unsafe_allow_html=True,
            )
        with k3:
            cov_variant = "coral" if m.coverage_pct < 100.0 else "accent"
            st.markdown(
                _kpi_card(
                    "Shift Coverage",
                    "{:.1f}%".format(m.coverage_pct),
                    "{} unassigned slots".format(unfilled) if unfilled else "All shift slots covered",
                    variant=cov_variant,
                ),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                _kpi_card(
                    "Utilization",
                    "{:.1f}%".format(m.utilization_pct),
                    "Soft penalty: {}".format(m.soft_penalty_total),
                ),
                unsafe_allow_html=True,
            )

    st.markdown("")

    if not solution.assignments:
        st.info("No assignments to display.", icon=":material/info:")
        return

    df = _assignments_to_df(scenario, solution)
    csv_data = df.to_csv()

    # Action bar: title on left, view switch + CSV export positioned cleanly on right
    header_col, view_col, dl_col = st.columns([3, 1.5, 1.2], vertical_alignment="center")
    with header_col:
        st.markdown(
            '<div class="sh-card-title">Schedule Roster</div>'
            '<div class="sh-card-subtitle">Assigned shift blocks by day; coral blocks highlight unassigned slots.</div>',
            unsafe_allow_html=True,
        )
    with view_col:
        view_mode = st.segmented_control(
            "Display mode",
            ["Shift Blocks", "Table Grid"],
            default="Shift Blocks",
            label_visibility="collapsed",
            key="schedule_view_mode",
        )
    with dl_col:
        st.download_button(
            label="Export CSV",
            icon=":material/download:",
            data=csv_data,
            file_name="shift_schedule.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if view_mode == "Table Grid":
        with st.container(border=True):
            st.dataframe(_style_schedule_df(df), use_container_width=True, hide_index=False)
    else:
        _render_shift_blocks(scenario, solution)

    with st.expander("Detailed Assignment List", icon=":material/list_alt:"):
        detail_df = pd.DataFrame([
            {
                "Day": "Day {}".format(a.day + 1),
                "Shift": a.shift_type,
                "Employee": a.employee_name,
                "Employee ID": a.employee_id,
            }
            for a in sorted(
                solution.assignments,
                key=lambda x: (x.day, x.shift_type, x.employee_name),
            )
        ])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)


# ==================================================================
# View 3: Analytics & Explanation
# ==================================================================


def _analytics_view() -> None:
    """Analytics charts in Purple/Coral/Grey palette and grounded explanation."""
    scenario: Scenario | None = st.session_state.scenario
    solution: ScheduleSolution | None = st.session_state.solution

    _page_header(
        "Analytics & Explanation",
        "Coverage distribution, employee workload balance, and deterministic schedule rationale.",
    )

    if solution is None or solution.status not in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
        st.info(
            "Generate a schedule from the Create Scenario page to inspect analytics.",
            icon=":material/info:",
        )
        return

    if not solution.assignments:
        st.info("No assignment data available to visualize.", icon=":material/info:")
        return

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown(
                '<div class="sh-card-title">Staffing by Day &amp; Shift</div>'
                '<div class="sh-card-subtitle">Actual headcount compared against minimum slot targets.</div>',
                unsafe_allow_html=True,
            )
            _staffing_chart(scenario, solution)

    with col2:
        with st.container(border=True):
            st.markdown(
                '<div class="sh-card-title">Employee Workload Balance</div>'
                '<div class="sh-card-subtitle">Assigned shifts vs. rest days across the workforce.</div>',
                unsafe_allow_html=True,
            )
            _workload_chart(scenario, solution)

    with st.container(border=True):
        st.markdown(
            '<div class="sh-card-title">Employee Schedule Heatmap</div>'
            '<div class="sh-card-subtitle">Daily shift allocation matrix per team member.</div>',
            unsafe_allow_html=True,
        )
        _heatmap_chart(scenario, solution)

    with st.container(border=True):
        st.markdown(
            '<div class="sh-card-title">Schedule Explanation</div>'
            '<div class="sh-card-subtitle">Grounded summary derived strictly from validated constraints and solver output.</div>',
            unsafe_allow_html=True,
        )
        explanation = explain_schedule(scenario, solution)
        st.markdown(explanation)

        if solution.metrics and solution.metrics.employee_metrics:
            with st.expander("Per-Employee Details", icon=":material/group:"):
                for em in solution.metrics.employee_metrics:
                    parts = [
                        "**{}**: {} shifts, {} days off".format(
                            em.employee_name, em.total_shifts, em.days_off
                        )
                    ]
                    if em.shifts_by_type:
                        breakdown = ", ".join(
                            "{}: {}".format(k, v)
                            for k, v in sorted(em.shifts_by_type.items())
                        )
                        parts.append("({})".format(breakdown))
                    st.markdown(" ".join(parts))


def _staffing_chart(scenario: Scenario, solution: ScheduleSolution) -> None:
    """Bar chart: employee count per (day, shift) in Purple/Coral/Grey palette."""
    records = []
    for day in range(scenario.num_days):
        for shift in scenario.shift_types:
            count = sum(
                1 for a in solution.assignments
                if a.day == day and a.shift_type == shift.name
            )
            min_req = 0
            for req in scenario.shift_requirements:
                if req.day == day and req.shift_type == shift.name:
                    min_req = req.min_employees
                    break
            records.append({
                "Day": "Day {}".format(day + 1),
                "Shift": shift.name,
                "Employees": count,
                "Min Required": min_req,
            })

    df = pd.DataFrame(records)
    day_order = ["Day {}".format(d + 1) for d in range(scenario.num_days)]
    fig = px.bar(
        df,
        x="Day",
        y="Employees",
        color="Shift",
        barmode="group",
        category_orders={"Day": day_order},
        color_discrete_sequence=_CHART_PALETTE,
    )

    req_df = df[df["Min Required"] > 0].drop_duplicates(subset=["Day", "Min Required"])
    if not req_df.empty:
        fig.add_trace(
            go.Scatter(
                x=req_df["Day"],
                y=req_df["Min Required"],
                mode="markers",
                marker=dict(
                    symbol="line-ew-open",
                    size=16,
                    line=dict(width=2.5, color=_CORAL_ALERT),
                ),
                name="Min Required",
            )
        )

    fig.update_layout(height=360, **_CHART_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def _workload_chart(scenario: Scenario, solution: ScheduleSolution) -> None:
    """Stacked bar chart: shifts worked vs days off in Purple/Coral/Grey palette."""
    if not solution.metrics or not solution.metrics.employee_metrics:
        st.info("No employee metrics available.", icon=":material/info:")
        return

    em = solution.metrics.employee_metrics
    df = pd.DataFrame([
        {"Employee": e.employee_name, "Shifts": e.total_shifts, "Days Off": e.days_off}
        for e in em
    ])

    fig = px.bar(
        df,
        x="Employee",
        y=["Shifts", "Days Off"],
        barmode="stack",
        color_discrete_map={"Shifts": _PRIMARY, "Days Off": "#E5E7EB"},
    )
    fig.update_layout(height=360, yaxis_title="Days", **_CHART_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def _heatmap_chart(scenario: Scenario, solution: ScheduleSolution) -> None:
    """Heatmap: employee x day using Purple/Coral/Grey palette."""
    emp_names = [e.name for e in scenario.employees]
    days = list(range(scenario.num_days))

    shift_names = [s.name for s in scenario.shift_types]
    shift_map = {name: i + 1 for i, name in enumerate(shift_names)}

    matrix = []
    text_matrix = []
    for emp in scenario.employees:
        row = []
        text_row = []
        for day in days:
            assigned = [
                a.shift_type for a in solution.assignments
                if a.employee_id == emp.id and a.day == day
            ]
            if assigned:
                row.append(shift_map.get(assigned[0], 1))
                text_row.append(assigned[0])
            else:
                row.append(0)
                text_row.append("off")
        matrix.append(row)
        text_matrix.append(text_row)

    n_shifts = len(shift_names)
    colorscale = [[0, _SLATE_LIGHT]]
    heatmap_colors = [_PRIMARY, _CORAL, "#818CF8", "#A5B4FC", "#FCA5A5", _SLATE_MID]
    for i in range(n_shifts):
        ci = i % len(heatmap_colors)
        lo = (i + 1) / (n_shifts + 1)
        hi = (i + 2) / (n_shifts + 1)
        colorscale.append([lo, heatmap_colors[ci]])
        colorscale.append([hi, heatmap_colors[ci]])
    colorscale[-1][0] = 1.0

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Day {}".format(d + 1) for d in days],
            y=emp_names,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=12, color=_TEXT),
            xgap=3,
            ygap=3,
            colorscale=colorscale,
            showscale=False,
        )
    )
    fig.update_layout(
        height=max(220, 44 * len(emp_names) + 80),
        yaxis=dict(autorange="reversed", tickfont=dict(color=_TEXT, size=12)),
        xaxis=dict(tickfont=dict(color=_TEXT_MUTED, size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=_TEXT, family="Inter, sans-serif"),
        margin=dict(l=40, r=20, t=20, b=36),
    )
    st.plotly_chart(fig, use_container_width=True)


# ==================================================================
# View 4: What-If Simulation
# ==================================================================


def _whatif_view() -> None:
    """Constrained interface for configuring and comparing what-if simulations."""
    scenario: Scenario | None = st.session_state.scenario
    solution: ScheduleSolution | None = st.session_state.solution

    _page_header(
        "What-If Simulation",
        "Test absences, staffing adjustments, or workload changes against the baseline schedule.",
    )

    if solution is None or solution.status not in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE):
        st.info(
            "What-if simulation requires a feasible baseline schedule. "
            "Generate one from the Create Scenario page.",
            icon=":material/info:",
        )
        return

    _, wf_col, _ = st.columns([0.6, 5.8, 0.6])

    with wf_col:
        with st.container(border=True):
            st.markdown(
                '<div class="sh-card-title">Configure What-If Changes</div>'
                '<div class="sh-card-subtitle">Queue one or more constraint modifications to re-solve and compare.</div>',
                unsafe_allow_html=True,
            )

            emp_ids = [e.id for e in scenario.employees]
            emp_names = {e.id: e.name for e in scenario.employees}
            shift_names = [s.name for s in scenario.shift_types]

            with st.expander("Make Employee Unavailable", expanded=True, icon=":material/person_off:"):
                u1, u2 = st.columns(2)
                with u1:
                    c1_emp = st.selectbox(
                        "Employee", emp_ids, format_func=lambda x: emp_names[x], key="sim_emp"
                    )
                with u2:
                    c1_day = st.selectbox(
                        "Day",
                        list(range(1, scenario.num_days + 1)),
                        format_func=lambda d: "Day {}".format(d),
                        key="sim_day",
                    )
                c1_priority = st.radio(
                    "Priority", ["Hard", "Soft"], key="sim_priority", horizontal=True
                )
                c1_add = st.button(
                    "Add Unavailability",
                    icon=":material/add:",
                    key="add_unavail",
                )

                if c1_add:
                    priority = (
                        ConstraintPriority.HARD
                        if c1_priority == "Hard"
                        else ConstraintPriority.SOFT
                    )
                    change = SetEmployeeUnavailable(
                        employee_id=c1_emp,
                        day=c1_day - 1,
                        priority=priority,
                        penalty=10 if priority == ConstraintPriority.SOFT else 0,
                    )
                    if "sim_changes" not in st.session_state:
                        st.session_state.sim_changes = []
                    st.session_state.sim_changes.append(change)

            with st.expander("Change Staffing Requirement", icon=":material/group_add:"):
                s1, s2 = st.columns(2)
                with s1:
                    c2_day = st.selectbox(
                        "Day",
                        list(range(1, scenario.num_days + 1)),
                        format_func=lambda d: "Day {}".format(d),
                        key="sim_staff_day",
                    )
                with s2:
                    c2_shift = st.selectbox("Shift type", shift_names, key="sim_staff_shift")

                c2_min = st.number_input(
                    "Min employees", 0, len(scenario.employees), 1, key="sim_staff_min"
                )
                c2_max_enabled = st.checkbox("Set max employees", key="sim_staff_max_enabled")
                c2_max = None
                if c2_max_enabled:
                    c2_max = st.number_input(
                        "Max employees",
                        c2_min,
                        len(scenario.employees),
                        max(c2_min, 2),
                        key="sim_staff_max",
                    )
                c2_add = st.button(
                    "Add Staffing Change",
                    icon=":material/add:",
                    key="add_staffing",
                )

                if c2_add:
                    change = ChangeStaffingRequirement(
                        day=c2_day - 1,
                        shift_type=c2_shift,
                        min_employees=c2_min,
                        max_employees=c2_max,
                    )
                    if "sim_changes" not in st.session_state:
                        st.session_state.sim_changes = []
                    st.session_state.sim_changes.append(change)

            with st.expander("Change Workload Limits", icon=":material/balance:"):
                c3_fields: dict = {}
                c3_max_shifts = st.checkbox(
                    "Change max shifts/employee", key="sim_wl_max_enabled"
                )
                if c3_max_shifts:
                    c3_fields["max_shifts_per_employee"] = st.number_input(
                        "Max shifts/employee", 1, scenario.num_days, 3, key="sim_wl_max"
                    )
                c3_min_off = st.checkbox("Change min days off", key="sim_wl_off_enabled")
                if c3_min_off:
                    c3_fields["min_days_off"] = st.number_input(
                        "Min days off", 0, scenario.num_days - 1, 1, key="sim_wl_off"
                    )
                c3_add = st.button(
                    "Add Workload Change",
                    icon=":material/add:",
                    key="add_workload",
                )

                if c3_add and c3_fields:
                    change = ChangeWorkloadLimit(**c3_fields)
                    if "sim_changes" not in st.session_state:
                        st.session_state.sim_changes = []
                    st.session_state.sim_changes.append(change)

            sim_changes = st.session_state.get("sim_changes", [])
            if sim_changes:
                st.divider()
                st.markdown(
                    '<div class="sh-section-label">Queued Changes ({})</div>'.format(
                        len(sim_changes)
                    ),
                    unsafe_allow_html=True,
                )
                for i, ch in enumerate(sim_changes):
                    desc = html.escape(_format_ui_day_refs(describe_change(ch)))
                    st.markdown(
                        '<div class="sh-change-item">{}. {}</div>'.format(i + 1, desc),
                        unsafe_allow_html=True,
                    )

                st.markdown("")
                b1, b2, _ = st.columns([1.2, 1, 1.5])
                with b1:
                    if st.button(
                        "Run Simulation",
                        icon=":material/play_arrow:",
                        type="primary",
                        use_container_width=True,
                    ):
                        _run_simulation(scenario, solution, sim_changes)
                with b2:
                    if st.button(
                        "Clear",
                        icon=":material/delete_outline:",
                        use_container_width=True,
                    ):
                        st.session_state.sim_changes = []
                        st.session_state.sim_result = None
                        st.rerun()

    sim_result = st.session_state.get("sim_result")
    if sim_result is not None:
        _display_simulation_result(scenario, solution, sim_result)


def _run_simulation(
    scenario: Scenario, solution: ScheduleSolution, changes: list
) -> None:
    """Execute the simulation and store the result."""
    with st.spinner("Running what-if simulation..."):
        result = simulate(scenario, solution, changes)

    st.session_state.sim_result = result
    st.rerun()


def _display_simulation_result(
    baseline_scenario: Scenario,
    baseline_solution: ScheduleSolution,
    result,
) -> None:
    """Render the simulation comparison."""
    st.markdown("")
    st.markdown(
        '<div class="sh-card-title">Simulation Comparison</div>',
        unsafe_allow_html=True,
    )

    if result.status == SimulationStatus.SUCCESS:
        status_label = result.modified_solution.status.value.title()
        st.success(
            "Simulation succeeded: {} schedule found.".format(status_label),
            icon=":material/check_circle:",
        )

        if baseline_solution.metrics and result.modified_solution.metrics:
            bm = baseline_solution.metrics
            mm = result.modified_solution.metrics
            cols = st.columns(4)
            cols[0].metric(
                "Assignments",
                mm.total_assignments,
                delta=mm.total_assignments - bm.total_assignments,
            )
            cols[1].metric(
                "Coverage",
                "{:.1f}%".format(mm.coverage_pct),
                delta="{:+.1f}%".format(mm.coverage_pct - bm.coverage_pct),
            )
            cols[2].metric(
                "Utilization",
                "{:.1f}%".format(mm.utilization_pct),
                delta="{:+.1f}%".format(mm.utilization_pct - bm.utilization_pct),
            )
            cols[3].metric(
                "Soft Penalty",
                mm.soft_penalty_total,
                delta=mm.soft_penalty_total - bm.soft_penalty_total,
                delta_color="inverse",
            )

        col_base, col_mod = st.columns(2, gap="medium")
        with col_base:
            with st.container(border=True):
                st.markdown("**Baseline Schedule**")
                df_base = _assignments_to_df(baseline_scenario, baseline_solution)
                st.dataframe(_style_schedule_df(df_base), use_container_width=True, hide_index=False)

        with col_mod:
            with st.container(border=True):
                st.markdown("**Modified Schedule**")
                if result.modified_scenario and result.modified_solution:
                    df_mod = _assignments_to_df(
                        result.modified_scenario, result.modified_solution
                    )
                    st.dataframe(_style_schedule_df(df_mod), use_container_width=True, hide_index=False)

        if result.assignment_diff:
            diff = result.assignment_diff
            diff_label = "Assignment Diff: +{} / -{} / ={}".format(
                len(diff.added), len(diff.removed), diff.unchanged
            )
            with st.expander(diff_label, icon=":material/compare_arrows:"):
                if diff.added:
                    st.markdown("**Added:**")
                    for a in diff.added:
                        st.text(
                            "  + Day {}: {} -> {}".format(
                                a.day + 1, a.employee_name, a.shift_type
                            )
                        )
                if diff.removed:
                    st.markdown("**Removed:**")
                    for a in diff.removed:
                        st.text(
                            "  - Day {}: {} -> {}".format(
                                a.day + 1, a.employee_name, a.shift_type
                            )
                        )
                if diff.affected_employees:
                    affected = ", ".join(sorted(diff.affected_employees))
                    st.markdown("**Affected employees:** {}".format(affected))
                if diff.affected_days:
                    days_str = ", ".join("Day {}".format(d + 1) for d in sorted(diff.affected_days))
                    st.markdown("**Affected days:** {}".format(days_str))

        if result.modified_scenario and result.modified_solution:
            with st.expander("Simulation Explanation", icon=":material/summarize:"):
                changes_desc = [describe_change(c) for c in result.changes_applied]
                explanation = explain_simulation(
                    baseline_scenario,
                    baseline_solution,
                    result.modified_scenario,
                    result.modified_solution,
                    changes_desc,
                )
                st.markdown(explanation)

    elif result.status == SimulationStatus.INFEASIBLE:
        st.error(
            "The modified scenario is infeasible. No valid schedule exists.",
            icon=":material/error:",
        )
        for e in result.errors:
            st.warning(e, icon=":material/warning:")

    elif result.status == SimulationStatus.INVALID_CHANGE:
        st.error("Invalid change(s):", icon=":material/error:")
        for e in result.errors:
            st.warning(e, icon=":material/warning:")

    elif result.status == SimulationStatus.VALIDATION_FAILED:
        st.error("Modified scenario failed validation:", icon=":material/error:")
        for e in result.errors:
            st.warning(e, icon=":material/warning:")

    else:
        st.error(
            "Simulation error ({}):".format(result.status.value),
            icon=":material/error:",
        )
        for e in result.errors:
            st.warning(e, icon=":material/warning:")


# ==================================================================
# Right-navigation panel
# ==================================================================


def _render_right_nav() -> None:
    """Render the right-side SaaS navigation panel and active schedule card."""
    active_page = st.session_state.get("active_page", "Create Scenario")

    with st.container(border=True):
        st.markdown('<div class="sh-section-label">Workspace</div>', unsafe_allow_html=True)
        for page_name, icon_name in _NAV_ITEMS:
            btn_type = "primary" if active_page == page_name else "secondary"
            if st.button(
                page_name,
                icon=icon_name,
                key="nav_{}".format(page_name.lower().replace(" ", "_")),
                type=btn_type,
                use_container_width=True,
            ):
                st.session_state.active_page = page_name
                st.rerun()

    with st.container(border=True):
        scenario: Scenario | None = st.session_state.get("scenario")
        solution: ScheduleSolution | None = st.session_state.get("solution")
        if scenario is not None and solution is not None:
            safe_name = html.escape(scenario.name)
            status_str = html.escape(solution.status.value.title())
            meta_str = "{} staff &middot; {} days".format(
                len(scenario.employees), scenario.num_days
            )
            pill_cls = (
                "sh-status-pill sh-status-pill-active"
                if solution.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE)
                else "sh-status-pill sh-status-pill-empty"
            )
            st.markdown(
                '<div class="sh-active-header">'
                '  <span class="sh-section-label" style="margin-bottom:0;">Active Schedule</span>'
                '  <span class="{pill_cls}">{status}</span>'
                '</div>'
                '<div class="sh-active-title">{name}</div>'
                '<div class="sh-active-meta">{meta}</div>'.format(
                    pill_cls=pill_cls,
                    status=status_str,
                    name=safe_name,
                    meta=meta_str,
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="sh-active-header">'
                '  <span class="sh-section-label" style="margin-bottom:0;">Active Schedule</span>'
                '  <span class="sh-status-pill sh-status-pill-empty">Idle</span>'
                '</div>'
                '<div class="sh-active-title">No Active Roster</div>'
                '<div class="sh-active-meta">Generate a scenario to start</div>',
                unsafe_allow_html=True,
            )


# ==================================================================
# Main content — 2-column workspace + right navigation layout
# ==================================================================


def _main_content() -> None:
    """Render the 2-column workspace (left) and navigation panel (right)."""
    workspace_col, nav_col = st.columns([4, 1], gap="large")

    with nav_col:
        _render_right_nav()

    with workspace_col:
        active_page = st.session_state.get("active_page", "Create Scenario")
        if active_page == "Create Scenario":
            _create_scenario_view()
        elif active_page == "Schedule Dashboard":
            _schedule_dashboard_view()
        elif active_page == "Analytics & Explanation":
            _analytics_view()
        elif active_page == "What-If Simulation":
            _whatif_view()
        else:
            _create_scenario_view()


# ==================================================================
# Legacy sidebar stub (not rendered, kept for compatibility)
# ==================================================================


def _sidebar() -> None:
    """No-op. Sidebar has been replaced by right-hand navigation."""
    pass


# ==================================================================
# Entry point
# ==================================================================


def main() -> None:
    """Main Streamlit application."""
    _inject_css()
    _render_header()
    _main_content()


if __name__ == "__main__":
    main()

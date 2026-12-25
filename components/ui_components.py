"""Custom CSS, header, sidebar navigation, and visual badges for Streamlit."""

from __future__ import annotations

import streamlit as st

from vision.digit_recognition import get_tesseract_path


def inject_custom_css() -> None:
    """Inject modern, responsive styling for the Sudoku Solver interface."""
    st.markdown(
        """
        <style>
        /* Layout & typography */
        .block-container {
            max-width: 1120px;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            letter-spacing: -0.02em;
            color: #0f172a;
        }

        /* Hero header */
        .app-hero {
            background: linear-gradient(135deg, #eff6ff 0%, #f8fafc 55%, #eef2ff 100%);
            border: 1px solid #dbeafe;
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
        }
        .app-hero-title {
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.15;
        }
        .app-hero-subtitle {
            margin: 0.45rem 0 0 0;
            font-size: 1rem;
            color: #475569;
            font-weight: 400;
        }

        /* Section cards */
        .section-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        }
        .section-card h4 {
            margin: 0 0 0.35rem 0;
            color: #0f172a;
            font-size: 1rem;
            font-weight: 700;
        }
        .section-card p {
            margin: 0;
            color: #64748b;
            font-size: 0.9rem;
        }

        /* Rounded buttons */
        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1rem;
            border: 1px solid #cbd5e1;
            transition: all 0.15s ease-in-out;
        }
        div.stButton > button[kind="primary"] {
            background-color: #2563eb;
            border-color: #2563eb;
            color: #ffffff;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25);
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1d4ed8;
            border-color: #1d4ed8;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
        }

        /* Editable Sudoku grid cell styling */
        div[data-testid="stTextInput"] {
            margin-bottom: -0.55rem;
        }
        div[data-testid="stTextInput"] > div > div > input {
            text-align: center !important;
            font-size: 1.18rem !important;
            font-weight: 700 !important;
            color: #0f172a !important;
            background-color: #ffffff !important;
            border: 1.5px solid #cbd5e1 !important;
            border-radius: 8px !important;
            height: 44px !important;
            padding: 0 !important;
            caret-color: #2563eb;
        }
        div[data-testid="stTextInput"] > div > div > input:focus {
            border-color: #2563eb !important;
            box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.2) !important;
            background-color: #f8fbff !important;
        }

        /* Horizontal 3x3 subgrid divider inside the editable board */
        .box-row-divider {
            height: 3px;
            background: #1e293b;
            border-radius: 2px;
            margin: 10px 0 8px 0;
            opacity: 0.78;
        }
        .box-col-divider {
            width: 3px;
            height: 44px;
            background: #1e293b;
            border-radius: 2px;
            margin: 0 auto;
            opacity: 0.78;
        }

        /* Completed / Read-only HTML Sudoku board */
        .sudoku-wrapper {
            display: flex;
            justify-content: center;
            margin: 0.75rem 0 1rem 0;
        }
        .sudoku-table {
            border-collapse: collapse;
            border: 3.5px solid #0f172a;
            background: #ffffff;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
        }
        .sudoku-table td {
            width: 48px;
            height: 48px;
            text-align: center;
            vertical-align: middle;
            font-size: 1.25rem;
            border: 1px solid #cbd5e1;
            user-select: none;
            font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
        }
        .sudoku-table td.thick-right {
            border-right: 3px solid #0f172a;
        }
        .sudoku-table td.thick-bottom {
            border-bottom: 3px solid #0f172a;
        }
        .sudoku-table td.cell-original {
            background-color: #f8fafc;
            color: #0f172a;
            font-weight: 800;
        }
        .sudoku-table td.cell-solved {
            background-color: #eff6ff;
            color: #2563eb;
            font-weight: 700;
        }
        .sudoku-table td.cell-empty {
            background-color: #ffffff;
            color: transparent;
        }
        .sudoku-table td.cell-conflict {
            background-color: #fee2e2;
            color: #b91c1c;
            font-weight: 800;
        }
        .sudoku-table td.cell-low-conf {
            background-color: #fef3c7;
            color: #92400e;
            font-weight: 700;
        }

        /* Legend pills */
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            justify-content: center;
            margin: 0.4rem 0 0.9rem 0;
            font-size: 0.85rem;
            color: #334155;
        }
        .legend-item {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
        }
        .legend-swatch {
            width: 14px;
            height: 14px;
            border-radius: 4px;
            display: inline-block;
            border: 1px solid #cbd5e1;
        }

        /* Metric chips */
        .metric-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin: 0.5rem 0 1rem 0;
        }
        .metric-pill {
            flex: 1 1 130px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 0.65rem 0.9rem;
            text-align: center;
        }
        .metric-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            font-weight: 600;
        }
        .metric-value {
            font-size: 1.25rem;
            font-weight: 800;
            color: #0f172a;
            margin-top: 0.1rem;
        }

        /* Sidebar status pill */
        .status-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            margin-top: 0.25rem;
        }
        .status-ok {
            background: #dcfce7;
            color: #166534;
        }
        .status-warn {
            background: #fef3c7;
            color: #92400e;
        }

        /* Responsive adjustments */
        @media (max-width: 720px) {
            .sudoku-table td {
                width: 34px;
                height: 34px;
                font-size: 1rem;
            }
            div[data-testid="stTextInput"] > div > div > input {
                height: 36px !important;
                font-size: 0.98rem !important;
            }
            .box-col-divider {
                height: 36px;
            }
            .app-hero-title {
                font-size: 1.65rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the main application title and subtitle banner."""
    st.markdown(
        """
        <div class="app-hero">
            <h1 class="app-hero-title">Sudoku Solver</h1>
            <p class="app-hero-subtitle">
                Solve Sudoku puzzles instantly using algorithms and computer vision.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    """Render the navigation sidebar and return the selected mode."""
    with st.sidebar:
        st.markdown("### Navigation")
        mode = st.radio(
            "Select Mode",
            options=("Manual Mode", "Camera Mode"),
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### Quick Guide")
        if mode == "Manual Mode":
            st.caption(
                "1. Enter clues (1–9) into the empty grid.\n"
                "2. Click **Solve** to run the backtracking engine.\n"
                "3. Use **Reset** to return to your clues or **Clear Board** to start fresh."
            )
        else:
            st.caption(
                "1. Capture a Sudoku photo with your webcam or upload an image.\n"
                "2. Click **Process Image** to detect the board and run OCR.\n"
                "3. Fix any misread digits in the review grid.\n"
                "4. Click **Solve Extracted Puzzle**."
            )

        st.markdown("---")
        st.markdown("### System Status")
        tess_path = get_tesseract_path()
        if tess_path:
            st.markdown(
                '<span class="status-badge status-ok">Tesseract OCR Ready</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-badge status-warn">Tesseract OCR Not Found</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Camera Mode requires Tesseract OCR installed locally. "
                "Manual Mode works without it."
            )

    return mode


def render_legend(show_low_conf: bool = False) -> None:
    """Display color coding legend for Sudoku board cells."""
    items = [
        ('<span class="legend-swatch" style="background:#f8fafc;border-color:#0f172a;"></span>', "Original clue"),
        ('<span class="legend-swatch" style="background:#eff6ff;border-color:#2563eb;"></span>', "Solved digit"),
        ('<span class="legend-swatch" style="background:#fee2e2;border-color:#b91c1c;"></span>', "Conflict"),
    ]
    if show_low_conf:
        items.append(
            ('<span class="legend-swatch" style="background:#fef3c7;border-color:#d97706;"></span>', "Low OCR confidence")
        )
    html = "".join(f'<span class="legend-item">{swatch}{label}</span>' for swatch, label in items)
    st.markdown(f'<div class="legend-row">{html}</div>', unsafe_allow_html=True)


def render_metrics_bar(metrics: list[tuple[str, str]]) -> None:
    """Display a clean horizontal row of compact summary metrics."""
    cards = "".join(
        f'<div class="metric-pill"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>'
        for label, value in metrics
    )
    st.markdown(f'<div class="metric-strip">{cards}</div>', unsafe_allow_html=True)

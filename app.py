"""Streamlit entry point for the AI-Powered Sudoku Solver application."""

from __future__ import annotations

import time
from typing import List, Optional

import streamlit as st

from components import (
    clear_board_state,
    init_board_state,
    inject_custom_css,
    read_board_from_inputs,
    render_editable_board,
    render_header,
    render_legend,
    render_metrics_bar,
    render_sidebar,
    render_solution_board,
    set_board_values,
)
from solver import board_to_list, solve_puzzle, validate_board
from utils import (
    SUPPORTED_IMAGE_FORMATS,
    ImageLoadError,
    bgr_to_rgb,
    load_image_from_bytes,
)
from vision import GridExtractionResult, extract_sudoku_grid

# Optional sample puzzle used strictly when the user clicks "Load Sample"
SAMPLE_PUZZLE: List[List[int]] = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3],
    [4, 0, 0, 8, 0, 3, 0, 0, 1],
    [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0],
    [0, 0, 0, 4, 1, 9, 0, 0, 5],
    [0, 0, 0, 0, 8, 0, 0, 7, 9],
]


def _format_invalid_cells_message(invalid_entries: List[tuple[int, int, str]]) -> str:
    """Build a friendly error message describing invalid typed cell characters."""
    examples = ", ".join(
        f"({r + 1}, {c + 1}) = '{val}'" for r, c, val in invalid_entries[:4]
    )
    extra = f" and {len(invalid_entries) - 4} more" if len(invalid_entries) > 4 else ""
    return (
        f"Invalid cell input detected: {examples}{extra}. "
        "Please enter only digits from 1 to 9, or leave cells blank."
    )


def _init_session_state() -> None:
    """Initialize persistent session state keys for both solver modes."""
    init_board_state("manual")
    init_board_state("camera")

    defaults = {
        "manual_original": None,
        "manual_solution": None,
        "manual_message": None,
        "manual_status": None,
        "manual_conflicts": (),
        "manual_elapsed_ms": None,
        "camera_image_bytes": None,
        "camera_image_bgr": None,
        "camera_extraction": None,
        "camera_original": None,
        "camera_solution": None,
        "camera_message": None,
        "camera_status": None,
        "camera_conflicts": (),
        "camera_elapsed_ms": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _solve_and_store(prefix: str, board: List[List[int]]) -> None:
    """Validate and solve `board`, saving results under the mode's state prefix."""
    start = time.perf_counter()
    result = solve_puzzle(board, check_uniqueness=True, allow_empty=False)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    st.session_state[f"{prefix}_elapsed_ms"] = elapsed_ms
    st.session_state[f"{prefix}_conflicts"] = result.conflicts

    if result.solved and result.board is not None:
        st.session_state[f"{prefix}_original"] = board_to_list(board)
        st.session_state[f"{prefix}_solution"] = result.board
        st.session_state[f"{prefix}_message"] = result.message
        st.session_state[f"{prefix}_status"] = (
            "warning" if result.has_multiple_solutions else "success"
        )
    else:
        st.session_state[f"{prefix}_original"] = board_to_list(board)
        st.session_state[f"{prefix}_solution"] = None
        st.session_state[f"{prefix}_message"] = result.message
        st.session_state[f"{prefix}_status"] = "error"


def _clear_solve_feedback(prefix: str) -> None:
    """Clear previously displayed solve messages and conflict markers."""
    st.session_state[f"{prefix}_solution"] = None
    st.session_state[f"{prefix}_message"] = None
    st.session_state[f"{prefix}_status"] = None
    st.session_state[f"{prefix}_conflicts"] = ()
    st.session_state[f"{prefix}_elapsed_ms"] = None


def _render_status_message(prefix: str) -> None:
    """Show the stored success, warning, or error banner."""
    msg = st.session_state.get(f"{prefix}_message")
    status = st.session_state.get(f"{prefix}_status")
    if not msg:
        return
    if status == "success":
        st.success(msg)
    elif status == "warning":
        st.warning(msg)
    else:
        st.error(msg)


def _render_manual_mode() -> None:
    """Render Mode 1: Interactive Manual Sudoku Solver."""
    st.markdown(
        """
        <div class="section-card">
            <h4>Manual Sudoku Solver</h4>
            <p>Enter digits <strong>1–9</strong> into the 9×9 grid below and leave unknown cells blank.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action callbacks ensure widget state updates cleanly before Streamlit reruns
    def handle_clear() -> None:
        clear_board_state("manual")
        st.session_state["manual_original"] = None
        _clear_solve_feedback("manual")

    def handle_reset() -> None:
        saved = st.session_state.get("manual_original")
        if saved is not None:
            set_board_values("manual", saved)
        _clear_solve_feedback("manual")

    def handle_load_sample() -> None:
        set_board_values("manual", SAMPLE_PUZZLE)
        st.session_state["manual_original"] = board_to_list(SAMPLE_PUZZLE)
        _clear_solve_feedback("manual")

    render_editable_board("manual")

    st.write("")
    btn_solve, btn_reset, btn_clear, btn_sample = st.columns([1.2, 1, 1, 1.1])
    with btn_solve:
        solve_clicked = st.button("Solve", type="primary", use_container_width=True, key="manual_solve_btn")
    with btn_reset:
        st.button("Reset", use_container_width=True, key="manual_reset_btn", on_click=handle_reset)
    with btn_clear:
        st.button("Clear Board", use_container_width=True, key="manual_clear_btn", on_click=handle_clear)
    with btn_sample:
        st.button("Load Sample", use_container_width=True, key="manual_sample_btn", on_click=handle_load_sample)

    if solve_clicked:
        grid, invalid_entries = read_board_from_inputs("manual")
        if invalid_entries:
            _clear_solve_feedback("manual")
            st.session_state["manual_message"] = _format_invalid_cells_message(invalid_entries)
            st.session_state["manual_status"] = "error"
            st.session_state["manual_conflicts"] = tuple((r, c) for r, c, _ in invalid_entries)
            st.session_state["manual_original"] = grid
        else:
            _solve_and_store("manual", grid)

    _render_status_message("manual")

    solution = st.session_state.get("manual_solution")
    original = st.session_state.get("manual_original")
    conflicts = st.session_state.get("manual_conflicts") or ()
    elapsed_ms = st.session_state.get("manual_elapsed_ms")

    if solution is not None and original is not None:
        st.markdown("### Solved Board")
        clue_count = sum(1 for row in original for val in row if val != 0)
        filled_count = 81 - clue_count
        render_metrics_bar(
            [
                ("Original Clues", str(clue_count)),
                ("Cells Solved", str(filled_count)),
                ("Solve Time", f"{elapsed_ms:.1f} ms" if elapsed_ms is not None else "—"),
            ]
        )
        render_legend()
        render_solution_board(solution, original_board=original)
    elif conflicts and original is not None:
        st.markdown("### Highlighted Conflicts")
        render_legend()
        render_solution_board(original, original_board=original, conflicts=conflicts)


def _render_camera_mode() -> None:
    """Render Mode 2: Camera & Image-Based Sudoku Solver using OpenCV + OCR."""
    st.markdown(
        """
        <div class="section-card">
            <h4>Camera-Based Sudoku Solver</h4>
            <p>Capture a Sudoku puzzle using your webcam or upload an image. The computer vision pipeline will detect the grid, warp it flat, extract all 81 cells, and recognize digits for your review.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_source = st.radio(
        "Image Source",
        options=("Upload Image", "Capture with Webcam"),
        horizontal=True,
        key="camera_input_source",
    )

    raw_bytes: Optional[bytes] = None
    if input_source == "Capture with Webcam":
        st.caption(
            "If your webcam is unavailable or permission is denied in your browser, "
            "switch to **Upload Image** above."
        )
        camera_photo = st.camera_input(
            "Capture Sudoku puzzle",
            key="sudoku_camera_input",
        )
        if camera_photo is not None:
            raw_bytes = camera_photo.getvalue()
    else:
        uploaded_file = st.file_uploader(
            "Upload a clear image of an unsolved Sudoku puzzle",
            type=list(SUPPORTED_IMAGE_FORMATS),
            key="sudoku_file_uploader",
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()

    if raw_bytes is not None:
        try:
            decoded_bgr = load_image_from_bytes(raw_bytes)
            # Clear previous extraction if the user picked a different image
            if raw_bytes != st.session_state.get("camera_image_bytes"):
                st.session_state["camera_image_bytes"] = raw_bytes
                st.session_state["camera_image_bgr"] = decoded_bgr
                st.session_state["camera_extraction"] = None
                _clear_solve_feedback("camera")
        except ImageLoadError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Unexpected error while loading image: {exc}")
            return

    image_bgr = st.session_state.get("camera_image_bgr")
    if image_bgr is None:
        st.info("Capture a photo or upload a Sudoku image above to begin.")
        return

    preview_col, action_col = st.columns([1.2, 1])
    with preview_col:
        st.image(
            bgr_to_rgb(image_bgr),
            caption="Input Image Preview",
            use_container_width=True,
        )
    with action_col:
        st.markdown("#### Tips for Best Accuracy")
        st.markdown(
            "- Ensure all **four outer borders** of the grid are visible.\n"
            "- Keep lighting even and avoid heavy shadows or glare.\n"
            "- Hold the camera roughly parallel to the puzzle.\n"
            "- Review and correct OCR output before clicking **Solve**."
        )
        process_clicked = st.button(
            "Process Image",
            type="primary",
            use_container_width=True,
            key="camera_process_btn",
        )
        if st.button("Reset Camera Mode", use_container_width=True, key="camera_reset_all_btn"):
            st.session_state["camera_image_bytes"] = None
            st.session_state["camera_image_bgr"] = None
            st.session_state["camera_extraction"] = None
            st.session_state["camera_original"] = None
            clear_board_state("camera")
            _clear_solve_feedback("camera")
            st.rerun()

    if process_clicked:
        with st.spinner("Detecting Sudoku board and recognizing digits..."):
            extraction = extract_sudoku_grid(image_bgr)
        st.session_state["camera_extraction"] = extraction
        _clear_solve_feedback("camera")
        if extraction.grid is not None:
            set_board_values("camera", extraction.grid)
            st.session_state["camera_original"] = board_to_list(extraction.grid)

    extraction: Optional[GridExtractionResult] = st.session_state.get("camera_extraction")
    if extraction is None:
        return

    if extraction.success and extraction.recognized_count > 0:
        if extraction.low_confidence_cells:
            st.warning(extraction.message)
        else:
            st.success(extraction.message)
    elif extraction.success and extraction.recognized_count == 0:
        st.warning(extraction.message)
    else:
        st.error(extraction.message)

    # Display computer vision pipeline visual outputs
    if extraction.overlay_image is not None or extraction.warped_image is not None:
        st.markdown("### Computer Vision Pipeline")
        vis_cols = st.columns(3)
        with vis_cols[0]:
            if extraction.overlay_image is not None:
                st.image(
                    bgr_to_rgb(extraction.overlay_image),
                    caption="1. Detected Grid Boundary",
                    use_container_width=True,
                )
        with vis_cols[1]:
            if extraction.warped_image is not None:
                st.image(
                    bgr_to_rgb(extraction.warped_image),
                    caption="2. Perspective-Warped Board",
                    use_container_width=True,
                )
        with vis_cols[2]:
            if extraction.preprocessed_image is not None:
                st.image(
                    bgr_to_rgb(extraction.preprocessed_image),
                    caption="3. Adaptive Threshold View",
                    use_container_width=True,
                )

    if extraction.grid is None:
        return

    # Mandatory manual review & correction grid
    st.markdown("### Extracted Grid — Review & Correct")
    st.caption(
        "OCR may misread occasional digits. Edit any cell below before solving "
        "(leave empty cells blank)."
    )

    if extraction.low_confidence_cells:
        flagged = ", ".join(
            f"R{r + 1}C{c + 1}" for r, c in extraction.low_confidence_cells[:12]
        )
        more = (
            f" (+{len(extraction.low_confidence_cells) - 12} more)"
            if len(extraction.low_confidence_cells) > 12
            else ""
        )
        st.caption(f"Cells worth checking first: **{flagged}{more}**")

    def handle_camera_clear() -> None:
        clear_board_state("camera")
        _clear_solve_feedback("camera")

    def handle_camera_restore_ocr() -> None:
        if extraction.grid is not None:
            set_board_values("camera", extraction.grid)
            st.session_state["camera_original"] = board_to_list(extraction.grid)
        _clear_solve_feedback("camera")

    render_editable_board("camera")

    st.write("")
    c_solve, c_restore, c_clear = st.columns([1.4, 1.1, 1])
    with c_solve:
        solve_cam_clicked = st.button(
            "Solve Extracted Puzzle",
            type="primary",
            use_container_width=True,
            key="camera_solve_btn",
        )
    with c_restore:
        st.button(
            "Restore OCR Output",
            use_container_width=True,
            key="camera_restore_btn",
            on_click=handle_camera_restore_ocr,
        )
    with c_clear:
        st.button(
            "Clear Grid",
            use_container_width=True,
            key="camera_clear_btn",
            on_click=handle_camera_clear,
        )

    if solve_cam_clicked:
        grid, invalid_entries = read_board_from_inputs("camera")
        if invalid_entries:
            _clear_solve_feedback("camera")
            st.session_state["camera_message"] = _format_invalid_cells_message(invalid_entries)
            st.session_state["camera_status"] = "error"
            st.session_state["camera_conflicts"] = tuple((r, c) for r, c, _ in invalid_entries)
            st.session_state["camera_original"] = grid
        else:
            _solve_and_store("camera", grid)

    _render_status_message("camera")

    cam_solution = st.session_state.get("camera_solution")
    cam_original = st.session_state.get("camera_original")
    cam_conflicts = st.session_state.get("camera_conflicts") or ()
    cam_elapsed_ms = st.session_state.get("camera_elapsed_ms")

    if cam_solution is not None and cam_original is not None:
        st.markdown("### Solved Puzzle Comparison")
        clue_count = sum(1 for row in cam_original for val in row if val != 0)
        render_metrics_bar(
            [
                ("OCR / Reviewed Clues", str(clue_count)),
                ("Cells Solved", str(81 - clue_count)),
                ("Solve Time", f"{cam_elapsed_ms:.1f} ms" if cam_elapsed_ms is not None else "—"),
            ]
        )
        show_side_by_side = st.checkbox(
            "Show original image alongside solved board",
            value=True,
            key="camera_side_by_side",
        )
        if show_side_by_side:
            left_col, right_col = st.columns([1, 1.35])
            with left_col:
                st.image(
                    bgr_to_rgb(image_bgr),
                    caption="Original Input Image",
                    use_container_width=True,
                )
            with right_col:
                render_legend()
                render_solution_board(cam_solution, original_board=cam_original)
        else:
            render_legend()
            render_solution_board(cam_solution, original_board=cam_original)
    elif cam_conflicts and cam_original is not None:
        validation = validate_board(cam_original, allow_empty=True)
        st.markdown("### Detected Rule Conflicts")
        render_legend(show_low_conf=bool(extraction.low_confidence_cells))
        render_solution_board(
            cam_original,
            original_board=cam_original,
            conflicts=cam_conflicts or validation.conflicts,
            low_confidence_cells=extraction.low_confidence_cells,
        )


def main() -> None:
    """Configure the Streamlit page and route between Manual and Camera modes."""
    st.set_page_config(
        page_title="Sudoku Solver",
        page_icon="🧩",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    _init_session_state()

    mode = render_sidebar()
    render_header()

    if mode == "Manual Mode":
        _render_manual_mode()
    else:
        _render_camera_mode()


if __name__ == "__main__":
    main()

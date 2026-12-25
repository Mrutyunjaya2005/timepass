"""Interactive editable 9x9 Sudoku board and styled solution renderer."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Set, Tuple

import streamlit as st

BOARD_SIZE = 9
Position = Tuple[int, int]


def _cell_key(prefix: str, row: int, col: int) -> str:
    """Build a unique Streamlit session state key for a cell."""
    return f"{prefix}_cell_{row}_{col}"


def init_board_state(prefix: str) -> None:
    """Ensure all 81 session state keys exist for an editable board."""
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            key = _cell_key(prefix, r, c)
            if key not in st.session_state:
                st.session_state[key] = ""


def set_board_values(prefix: str, board: Sequence[Sequence[int]]) -> None:
    """Populate all 81 widget values from a 9x9 integer matrix (0 -> blank)."""
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            val = int(board[r][c])
            st.session_state[_cell_key(prefix, r, c)] = str(val) if 1 <= val <= 9 else ""


def clear_board_state(prefix: str) -> None:
    """Reset all 81 widget cells to empty strings."""
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            st.session_state[_cell_key(prefix, r, c)] = ""


def read_board_from_inputs(
    prefix: str,
) -> Tuple[List[List[int]], List[Tuple[int, int, str]]]:
    """Read and validate the 81 text inputs for a board.

    Returns:
        Tuple `(grid, invalid_entries)` where `grid` is a 9x9 integer matrix
        (with 0 for empty/invalid cells) and `invalid_entries` lists any cells
        containing characters other than blank or digits 1–9.
    """
    grid: List[List[int]] = []
    invalid_entries: List[Tuple[int, int, str]] = []

    for r in range(BOARD_SIZE):
        row_vals: List[int] = []
        for c in range(BOARD_SIZE):
            raw = str(st.session_state.get(_cell_key(prefix, r, c), "")).strip()
            if raw == "":
                row_vals.append(0)
            elif len(raw) == 1 and raw in "123456789":
                row_vals.append(int(raw))
            else:
                row_vals.append(0)
                invalid_entries.append((r, c, raw))
        grid.append(row_vals)

    return grid, invalid_entries


def render_editable_board(prefix: str) -> None:
    """Render an interactive 9x9 Sudoku grid with visible 3x3 subgrid boundaries."""
    init_board_state(prefix)

    # Column ratios insert crisp vertical divider gaps between 3x3 subgrids
    col_ratios = [1, 1, 1, 0.22, 1, 1, 1, 0.22, 1, 1, 1]

    with st.container():
        for r in range(BOARD_SIZE):
            cols = st.columns(col_ratios, gap="small")
            col_cursor = 0
            for c in range(BOARD_SIZE):
                if c in (3, 6):
                    with cols[col_cursor]:
                        st.markdown('<div class="box-col-divider"></div>', unsafe_allow_html=True)
                    col_cursor += 1

                with cols[col_cursor]:
                    key = _cell_key(prefix, r, c)
                    st.text_input(
                        label=f"Row {r + 1}, Column {c + 1}",
                        key=key,
                        max_chars=1,
                        label_visibility="collapsed",
                        placeholder="",
                    )
                col_cursor += 1

            if r in (2, 5):
                st.markdown('<div class="box-row-divider"></div>', unsafe_allow_html=True)


def render_solution_board(
    board: Sequence[Sequence[int]],
    original_board: Optional[Sequence[Sequence[int]]] = None,
    conflicts: Optional[Iterable[Position]] = None,
    low_confidence_cells: Optional[Iterable[Position]] = None,
) -> None:
    """Render a crisp 9x9 Sudoku board distinguishing clues, solved digits, and issues."""
    conflict_set: Set[Position] = set(conflicts or ())
    low_conf_set: Set[Position] = set(low_confidence_cells or ())

    rows_html: List[str] = []
    for r in range(BOARD_SIZE):
        cells_html: List[str] = []
        for c in range(BOARD_SIZE):
            val = int(board[r][c])
            orig_val = int(original_board[r][c]) if original_board is not None else val

            classes: List[str] = []
            if c in (2, 5):
                classes.append("thick-right")
            if r in (2, 5):
                classes.append("thick-bottom")

            if (r, c) in conflict_set:
                classes.append("cell-conflict")
            elif (r, c) in low_conf_set and val != 0:
                classes.append("cell-low-conf")
            elif val == 0:
                classes.append("cell-empty")
            elif orig_val != 0:
                classes.append("cell-original")
            else:
                classes.append("cell-solved")

            display = str(val) if 1 <= val <= 9 else "&nbsp;"
            class_attr = " ".join(classes)
            cells_html.append(f'<td class="{class_attr}">{display}</td>')

        rows_html.append(f"<tr>{''.join(cells_html)}</tr>")

    table_html = f'<div class="sudoku-wrapper"><table class="sudoku-table">{"".join(rows_html)}</table></div>'
    st.markdown(table_html, unsafe_allow_html=True)

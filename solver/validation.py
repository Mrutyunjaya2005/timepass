"""Validation utilities for 9x9 Sudoku boards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

BOARD_SIZE = 9
BOX_SIZE = 3


@dataclass(frozen=True)
class ValidationResult:
    """Structured result returned by board validation."""

    is_valid: bool
    message: str
    conflicts: tuple[tuple[int, int], ...] = ()
    is_empty: bool = False
    is_complete: bool = False


def board_to_list(board: Sequence[Sequence[int]]) -> List[List[int]]:
    """Return a clean deep copy of a 9x9 board as nested Python ints."""
    return [[int(cell) for cell in row] for row in board]


def validate_board_structure(board: Sequence[Sequence[int]]) -> ValidationResult:
    """Verify the board is a 9x9 matrix containing only integers from 0 to 9."""
    if board is None:
        return ValidationResult(False, "Sudoku board is missing.")

    try:
        rows = list(board)
    except TypeError:
        return ValidationResult(False, "Sudoku board must be a 9x9 grid.")

    if len(rows) != BOARD_SIZE:
        return ValidationResult(
            False,
            f"Expected {BOARD_SIZE} rows, but found {len(rows)}.",
        )

    for r_idx, row in enumerate(rows):
        if isinstance(row, (str, bytes)):
            return ValidationResult(
                False,
                f"Row {r_idx + 1} is invalid; expected {BOARD_SIZE} cell values.",
            )
        try:
            cells = list(row)
        except TypeError:
            return ValidationResult(
                False,
                f"Row {r_idx + 1} must be a sequence of {BOARD_SIZE} integers.",
            )

        if len(cells) != BOARD_SIZE:
            return ValidationResult(
                False,
                f"Row {r_idx + 1} has {len(cells)} columns; expected {BOARD_SIZE}.",
            )

        for c_idx, val in enumerate(cells):
            if isinstance(val, bool) or not isinstance(val, int):
                # Allow numpy integer scalars without importing numpy here
                if type(val).__module__ == "numpy" and hasattr(val, "item"):
                    item = val.item()
                    if isinstance(item, bool) or not isinstance(item, int):
                        return ValidationResult(
                            False,
                            f"Invalid value {val!r} at row {r_idx + 1}, column {c_idx + 1}. "
                            "Use integers from 0 to 9.",
                        )
                    val = item
                else:
                    return ValidationResult(
                        False,
                        f"Invalid value {val!r} at row {r_idx + 1}, column {c_idx + 1}. "
                        "Use integers from 0 to 9.",
                    )

            if not (0 <= val <= 9):
                return ValidationResult(
                    False,
                    f"Value {val} at row {r_idx + 1}, column {c_idx + 1} is out of range (0–9).",
                )

    return ValidationResult(True, "Board structure is valid.")


def is_board_empty(board: Sequence[Sequence[int]]) -> bool:
    """Return True if every cell in the board is 0."""
    return all(int(cell) == 0 for row in board for cell in row)


def is_board_solved(board: Sequence[Sequence[int]]) -> bool:
    """Return True if the board is completely filled and satisfies all Sudoku rules."""
    result = validate_board(board, allow_empty=False)
    return result.is_valid and result.is_complete


def _find_duplicate_positions(
    coords: Iterable[tuple[int, int]],
    grid: list[list[int]],
) -> tuple[bool, list[tuple[int, int]], int | None]:
    """Find duplicate non-zero values within a row, column, or 3x3 subgrid."""
    seen: dict[int, list[tuple[int, int]]] = {}
    for r, c in coords:
        val = grid[r][c]
        if val != 0:
            seen.setdefault(val, []).append((r, c))

    conflicts: list[tuple[int, int]] = []
    first_dup_value: int | None = None
    for val, positions in seen.items():
        if len(positions) > 1:
            if first_dup_value is None:
                first_dup_value = val
            conflicts.extend(positions)

    return bool(conflicts), conflicts, first_dup_value


def validate_board(
    board: Sequence[Sequence[int]],
    allow_empty: bool = False,
) -> ValidationResult:
    """Validate Sudoku rules across rows, columns, and 3x3 subgrids.

    Args:
        board: 9x9 matrix where 0 represents an empty cell.
        allow_empty: When False, a completely empty board is flagged as invalid
            with a helpful message for UI display.

    Returns:
        ValidationResult containing validity, human-readable message, conflicting
        cell coordinates, and completeness flags.
    """
    structure = validate_board_structure(board)
    if not structure.is_valid:
        return structure

    grid = board_to_list(board)
    empty = is_board_empty(grid)
    complete = all(cell != 0 for row in grid for cell in row)

    if empty and not allow_empty:
        return ValidationResult(
            is_valid=False,
            message="The board is empty. Please enter some clues (1–9) before solving.",
            is_empty=True,
            is_complete=False,
        )

    conflicts: set[tuple[int, int]] = set()
    messages: list[str] = []

    # Check rows
    for r in range(BOARD_SIZE):
        has_dup, dup_coords, dup_val = _find_duplicate_positions(
            ((r, c) for c in range(BOARD_SIZE)),
            grid,
        )
        if has_dup:
            conflicts.update(dup_coords)
            messages.append(f"Duplicate {dup_val} in row {r + 1}.")

    # Check columns
    for c in range(BOARD_SIZE):
        has_dup, dup_coords, dup_val = _find_duplicate_positions(
            ((r, c) for r in range(BOARD_SIZE)),
            grid,
        )
        if has_dup:
            conflicts.update(dup_coords)
            messages.append(f"Duplicate {dup_val} in column {c + 1}.")

    # Check 3x3 subgrids
    for box_r in range(0, BOARD_SIZE, BOX_SIZE):
        for box_c in range(0, BOARD_SIZE, BOX_SIZE):
            coords = (
                (r, c)
                for r in range(box_r, box_r + BOX_SIZE)
                for c in range(box_c, box_c + BOX_SIZE)
            )
            has_dup, dup_coords, dup_val = _find_duplicate_positions(coords, grid)
            if has_dup:
                conflicts.update(dup_coords)
                box_num = (box_r // BOX_SIZE) * BOX_SIZE + (box_c // BOX_SIZE) + 1
                messages.append(f"Duplicate {dup_val} in 3×3 subgrid {box_num}.")

    if conflicts:
        # Keep the message concise while still reporting the primary violations
        summary = " ".join(messages[:3])
        if len(messages) > 3:
            summary += f" (and {len(messages) - 3} more conflict(s).)"
        return ValidationResult(
            is_valid=False,
            message=f"Invalid Sudoku puzzle: {summary}",
            conflicts=tuple(sorted(conflicts)),
            is_empty=empty,
            is_complete=complete,
        )

    if complete:
        return ValidationResult(
            is_valid=True,
            message="The Sudoku board is complete and valid.",
            is_empty=False,
            is_complete=True,
        )

    return ValidationResult(
        is_valid=True,
        message="The Sudoku board is valid.",
        is_empty=empty,
        is_complete=False,
    )

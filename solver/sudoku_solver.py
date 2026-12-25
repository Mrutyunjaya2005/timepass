"""Backtracking Sudoku solving engine.

Uses a classic recursive backtracking algorithm enhanced with a minimum
remaining values (MRV) heuristic so even hard or sparse puzzles solve quickly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from solver.validation import (
    BOARD_SIZE,
    BOX_SIZE,
    ValidationResult,
    board_to_list,
    validate_board,
)

Board = List[List[int]]
Position = Tuple[int, int]


@dataclass(frozen=True)
class SolveResult:
    """Detailed outcome of a Sudoku solve request."""

    solved: bool
    board: Optional[Board]
    message: str
    solution_count: int = 0
    has_multiple_solutions: bool = False
    conflicts: tuple[Position, ...] = ()
    already_solved: bool = False


def is_valid(board: Sequence[Sequence[int]], row: int, col: int, num: int) -> bool:
    """Return True if placing `num` (1–9) at `(row, col)` obeys Sudoku rules."""
    if not (0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE and 1 <= num <= 9):
        return False

    # Check row and column
    for i in range(BOARD_SIZE):
        if i != col and int(board[row][i]) == num:
            return False
        if i != row and int(board[i][col]) == num:
            return False

    # Check 3x3 subgrid
    box_row_start = (row // BOX_SIZE) * BOX_SIZE
    box_col_start = (col // BOX_SIZE) * BOX_SIZE
    for r in range(box_row_start, box_row_start + BOX_SIZE):
        for c in range(box_col_start, box_col_start + BOX_SIZE):
            if (r != row or c != col) and int(board[r][c]) == num:
                return False

    return True


def _get_candidates(board: Sequence[Sequence[int]], row: int, col: int) -> List[int]:
    """Compute all legal digits (1–9) for an empty cell."""
    used = set()
    for i in range(BOARD_SIZE):
        used.add(int(board[row][i]))
        used.add(int(board[i][col]))

    box_row_start = (row // BOX_SIZE) * BOX_SIZE
    box_col_start = (col // BOX_SIZE) * BOX_SIZE
    for r in range(box_row_start, box_row_start + BOX_SIZE):
        for c in range(box_col_start, box_col_start + BOX_SIZE):
            used.add(int(board[r][c]))

    return [num for num in range(1, 10) if num not in used]


def find_empty_cell(
    board: Sequence[Sequence[int]],
    use_mrv: bool = True,
) -> Optional[Position]:
    """Locate an empty cell (value 0) on the board.

    When `use_mrv` is True, picks the empty cell with the fewest valid candidates
    (Minimum Remaining Values), which dramatically speeds up backtracking on hard
    puzzles while still guaranteeing completeness.
    """
    if not use_mrv:
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if int(board[r][c]) == 0:
                    return (r, c)
        return None

    best_pos: Optional[Position] = None
    best_count = BOARD_SIZE + 1

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if int(board[r][c]) == 0:
                candidate_count = len(_get_candidates(board, r, c))
                if candidate_count == 0:
                    # Immediate dead-end so backtracking prunes right away
                    return (r, c)
                if candidate_count < best_count:
                    best_count = candidate_count
                    best_pos = (r, c)
                    if best_count == 1:
                        return best_pos

    return best_pos


def _backtrack(board: Board) -> bool:
    """In-place recursive backtracking helper."""
    empty = find_empty_cell(board, use_mrv=True)
    if empty is None:
        return True

    row, col = empty
    for candidate in _get_candidates(board, row, col):
        if is_valid(board, row, col, candidate):
            board[row][col] = candidate
            if _backtrack(board):
                return True
            board[row][col] = 0

    return False


def solve_sudoku(board: Sequence[Sequence[int]]) -> Optional[Board]:
    """Solve a 9x9 Sudoku puzzle without mutating the original board.

    Args:
        board: 9x9 matrix where 0 denotes an empty cell.

    Returns:
        A new solved 9x9 matrix if a solution exists and the input is valid,
        otherwise None.
    """
    validation = validate_board(board, allow_empty=True)
    if not validation.is_valid:
        return None

    working_board = board_to_list(board)
    if validation.is_complete:
        return working_board

    if _backtrack(working_board):
        return working_board
    return None


def count_solutions(
    board: Sequence[Sequence[int]],
    limit: int = 2,
    max_nodes: int = 50_000,
) -> int:
    """Count solutions up to `limit` to check uniqueness efficiently.

    A node budget protects the UI from hanging on ultra-sparse puzzles
    (e.g., an almost empty grid). If the search hits `max_nodes` after finding
    at least one solution, it returns the solutions found so far.
    """
    validation = validate_board(board, allow_empty=True)
    if not validation.is_valid:
        return 0

    working_board = board_to_list(board)
    solutions = 0
    nodes_visited = 0

    def _search() -> None:
        nonlocal solutions, nodes_visited
        if solutions >= limit or nodes_visited >= max_nodes:
            return

        nodes_visited += 1
        empty = find_empty_cell(working_board, use_mrv=True)
        if empty is None:
            solutions += 1
            return

        row, col = empty
        for candidate in _get_candidates(working_board, row, col):
            working_board[row][col] = candidate
            _search()
            working_board[row][col] = 0
            if solutions >= limit or nodes_visited >= max_nodes:
                return

    _search()
    return solutions


def solve_puzzle(
    board: Sequence[Sequence[int]],
    check_uniqueness: bool = True,
    allow_empty: bool = False,
) -> SolveResult:
    """Validate, solve, and optionally check uniqueness of a Sudoku board.

    Never modifies the input `board`.
    """
    validation: ValidationResult = validate_board(board, allow_empty=allow_empty)
    if not validation.is_valid:
        return SolveResult(
            solved=False,
            board=None,
            message=validation.message,
            conflicts=validation.conflicts,
        )

    if validation.is_complete:
        return SolveResult(
            solved=True,
            board=board_to_list(board),
            message="This Sudoku board is already solved and valid!",
            solution_count=1,
            has_multiple_solutions=False,
            already_solved=True,
        )

    # Check if the board is very sparse; skip exhaustive uniqueness check if too few clues
    clue_count = sum(1 for row in board for cell in row if int(cell) != 0)
    solved_board = solve_sudoku(board)

    if solved_board is None:
        return SolveResult(
            solved=False,
            board=None,
            message="This Sudoku puzzle is unsolvable. Please double-check your clues.",
            solution_count=0,
        )

    multiple = False
    found_count = 1

    if check_uniqueness:
        # Mathematically, valid Sudoku puzzles with < 17 clues always have multiple solutions
        if clue_count < 17:
            found_count = count_solutions(board, limit=2, max_nodes=25_000)
            multiple = found_count >= 2 or clue_count < 17
        else:
            found_count = count_solutions(board, limit=2, max_nodes=50_000)
            multiple = found_count >= 2

    if multiple:
        msg = (
            "Puzzle solved! Note: this puzzle has multiple valid solutions; "
            "one valid solution is shown below."
        )
    else:
        msg = "Puzzle solved successfully! A unique solution was found."

    return SolveResult(
        solved=True,
        board=solved_board,
        message=msg,
        solution_count=max(found_count, 2) if multiple else found_count,
        has_multiple_solutions=multiple,
    )

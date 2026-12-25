"""Unit tests for the backtracking Sudoku solving engine."""

from __future__ import annotations

import copy

from solver.sudoku_solver import (
    count_solutions,
    find_empty_cell,
    is_valid,
    solve_puzzle,
    solve_sudoku,
)
from solver.validation import is_board_solved

# Sample puzzle 1: Classic textbook puzzle
PUZZLE_CLASSIC = [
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

SOLUTION_CLASSIC = [
    [5, 3, 4, 6, 7, 8, 9, 1, 2],
    [6, 7, 2, 1, 9, 5, 3, 4, 8],
    [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3],
    [4, 2, 6, 8, 5, 3, 7, 9, 1],
    [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4],
    [2, 8, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 2, 8, 6, 1, 7, 9],
]

# Sample puzzle 2: Medium puzzle
PUZZLE_MEDIUM = [
    [0, 0, 0, 2, 6, 0, 7, 0, 1],
    [6, 8, 0, 0, 7, 0, 0, 9, 0],
    [1, 9, 0, 0, 0, 4, 5, 0, 0],
    [8, 2, 0, 1, 0, 0, 0, 4, 0],
    [0, 0, 4, 6, 0, 2, 9, 0, 0],
    [0, 5, 0, 0, 0, 3, 0, 2, 8],
    [0, 0, 9, 3, 0, 0, 0, 7, 4],
    [0, 4, 0, 0, 5, 0, 0, 3, 6],
    [7, 0, 3, 0, 1, 8, 0, 0, 0],
]

# Sample puzzle 3: Hard puzzle (21 clues)
PUZZLE_HARD = [
    [8, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 3, 6, 0, 0, 0, 0, 0],
    [0, 7, 0, 0, 9, 0, 2, 0, 0],
    [0, 5, 0, 0, 0, 7, 0, 0, 0],
    [0, 0, 0, 0, 4, 5, 7, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 3, 0],
    [0, 0, 1, 0, 0, 0, 0, 6, 8],
    [0, 0, 8, 5, 0, 0, 0, 1, 0],
    [0, 9, 0, 0, 0, 0, 4, 0, 0],
]

# Valid rule-wise at start, but mathematically unsolvable
PUZZLE_UNSOLVABLE = [
    [1, 2, 3, 4, 5, 6, 7, 8, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 9],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
]


def _assert_preserves_clues(original: list[list[int]], solved: list[list[int]]) -> None:
    for r in range(9):
        for c in range(9):
            if original[r][c] != 0:
                assert solved[r][c] == original[r][c]


def test_solve_classic_exact_solution() -> None:
    snapshot = copy.deepcopy(PUZZLE_CLASSIC)
    solved = solve_sudoku(PUZZLE_CLASSIC)
    assert solved == SOLUTION_CLASSIC
    assert PUZZLE_CLASSIC == snapshot  # Never mutate original


def test_solve_medium_puzzle() -> None:
    result = solve_puzzle(PUZZLE_MEDIUM)
    assert result.solved is True
    assert result.board is not None
    assert is_board_solved(result.board) is True
    assert result.has_multiple_solutions is False
    _assert_preserves_clues(PUZZLE_MEDIUM, result.board)


def test_solve_hard_puzzle() -> None:
    result = solve_puzzle(PUZZLE_HARD)
    assert result.solved is True
    assert result.board is not None
    assert is_board_solved(result.board) is True
    assert result.has_multiple_solutions is False
    _assert_preserves_clues(PUZZLE_HARD, result.board)


def test_already_solved_board() -> None:
    result = solve_puzzle(SOLUTION_CLASSIC)
    assert result.solved is True
    assert result.already_solved is True
    assert result.board == SOLUTION_CLASSIC


def test_unsolvable_puzzle() -> None:
    assert solve_sudoku(PUZZLE_UNSOLVABLE) is None
    result = solve_puzzle(PUZZLE_UNSOLVABLE)
    assert result.solved is False
    assert result.board is None
    assert "unsolvable" in result.message.lower()


def test_empty_board_solver_behavior() -> None:
    empty = [[0] * 9 for _ in range(9)]

    strict_result = solve_puzzle(empty, allow_empty=False)
    assert strict_result.solved is False
    assert "empty" in strict_result.message.lower()

    allowed_result = solve_puzzle(empty, allow_empty=True)
    assert allowed_result.solved is True
    assert allowed_result.board is not None
    assert is_board_solved(allowed_result.board) is True
    assert allowed_result.has_multiple_solutions is True


def test_multiple_solutions_detected() -> None:
    # Classic puzzle with clues in rows 8-9 removed has multiple valid solutions
    ambiguous = copy.deepcopy(PUZZLE_CLASSIC)
    for r in (6, 7, 8):
        for c in range(9):
            ambiguous[r][c] = 0
    assert count_solutions(ambiguous, limit=2) == 2
    result = solve_puzzle(ambiguous)
    assert result.solved is True
    assert result.has_multiple_solutions is True


def test_find_empty_cell_and_is_valid() -> None:
    assert find_empty_cell(SOLUTION_CLASSIC) is None
    pos = find_empty_cell(PUZZLE_CLASSIC, use_mrv=False)
    assert pos == (0, 2)

    assert is_valid(PUZZLE_CLASSIC, 0, 2, 4) is True
    assert is_valid(PUZZLE_CLASSIC, 0, 2, 5) is False  # row conflict
    assert is_valid(PUZZLE_CLASSIC, 0, 2, 8) is False  # col + box conflict
    assert is_valid(PUZZLE_CLASSIC, 0, 2, 9) is False  # box conflict

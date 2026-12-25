"""Unit tests for Sudoku board validation."""

from __future__ import annotations

import copy

from solver.validation import (
    board_to_list,
    is_board_empty,
    is_board_solved,
    validate_board,
    validate_board_structure,
)

VALID_PUZZLE = [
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

SOLVED_PUZZLE = [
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


def test_valid_incomplete_board() -> None:
    result = validate_board(VALID_PUZZLE)
    assert result.is_valid is True
    assert result.is_empty is False
    assert result.is_complete is False
    assert result.conflicts == ()


def test_valid_complete_board() -> None:
    result = validate_board(SOLVED_PUZZLE)
    assert result.is_valid is True
    assert result.is_complete is True
    assert is_board_solved(SOLVED_PUZZLE) is True


def test_empty_board_handling() -> None:
    empty = [[0] * 9 for _ in range(9)]
    assert is_board_empty(empty) is True

    strict = validate_board(empty, allow_empty=False)
    assert strict.is_valid is False
    assert strict.is_empty is True
    assert "empty" in strict.message.lower()

    lenient = validate_board(empty, allow_empty=True)
    assert lenient.is_valid is True
    assert lenient.is_empty is True


def test_invalid_row_duplicate() -> None:
    board = copy.deepcopy(VALID_PUZZLE)
    board[0][2] = 5  # Duplicate 5 in row 1
    result = validate_board(board)
    assert result.is_valid is False
    assert "row 1" in result.message.lower()
    assert (0, 0) in result.conflicts
    assert (0, 2) in result.conflicts


def test_invalid_column_duplicate() -> None:
    board = copy.deepcopy(VALID_PUZZLE)
    board[3][1] = 3  # Duplicate 3 in column 2 (already at (0, 1))
    result = validate_board(board)
    assert result.is_valid is False
    assert "column 2" in result.message.lower()
    assert (0, 1) in result.conflicts
    assert (3, 1) in result.conflicts


def test_invalid_subgrid_duplicate() -> None:
    board = copy.deepcopy(VALID_PUZZLE)
    board[2][0] = 5  # Duplicate 5 in top-left 3x3 box (already at (0, 0))
    result = validate_board(board)
    assert result.is_valid is False
    assert "subgrid 1" in result.message.lower()
    assert (0, 0) in result.conflicts
    assert (2, 0) in result.conflicts


def test_invalid_board_structure() -> None:
    assert validate_board_structure(None).is_valid is False
    assert validate_board_structure([[0] * 9 for _ in range(8)]).is_valid is False

    short_row = [[0] * 9 for _ in range(9)]
    short_row[4] = [0] * 8
    assert validate_board_structure(short_row).is_valid is False

    out_of_range = [[0] * 9 for _ in range(9)]
    out_of_range[0][0] = 10
    assert validate_board_structure(out_of_range).is_valid is False

    negative = [[0] * 9 for _ in range(9)]
    negative[1][1] = -1
    assert validate_board_structure(negative).is_valid is False

    non_int = [[0] * 9 for _ in range(9)]
    non_int[2][2] = "5"  # type: ignore[assignment]
    assert validate_board_structure(non_int).is_valid is False

    bool_val = [[0] * 9 for _ in range(9)]
    bool_val[0][0] = True  # type: ignore[assignment]
    assert validate_board_structure(bool_val).is_valid is False


def test_board_to_list_creates_copy() -> None:
    copied = board_to_list(VALID_PUZZLE)
    copied[0][2] = 4
    assert VALID_PUZZLE[0][2] == 0

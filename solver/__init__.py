"""Sudoku solving engine and board validation package."""

from solver.sudoku_solver import (
    count_solutions,
    find_empty_cell,
    is_valid,
    solve_puzzle,
    solve_sudoku,
)
from solver.validation import (
    ValidationResult,
    board_to_list,
    is_board_empty,
    is_board_solved,
    validate_board,
    validate_board_structure,
)

__all__ = [
    "ValidationResult",
    "board_to_list",
    "count_solutions",
    "find_empty_cell",
    "is_board_empty",
    "is_board_solved",
    "is_valid",
    "solve_puzzle",
    "solve_sudoku",
    "validate_board",
    "validate_board_structure",
]

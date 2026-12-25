"""Computer vision pipeline for detecting and reading Sudoku puzzles."""

from vision.extract_grid import GridExtractionResult, extract_sudoku_grid

__all__ = ["GridExtractionResult", "extract_sudoku_grid"]

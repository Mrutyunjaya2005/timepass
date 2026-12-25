"""End-to-end computer vision orchestrator to extract a 9x9 Sudoku matrix."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from utils.image_utils import resize_max_dimension
from vision.cell_extraction import extract_all_cells
from vision.digit_recognition import (
    DigitRecognizer,
    TesseractDigitRecognizer,
    is_tesseract_available,
)
from vision.grid_detection import detect_sudoku_contour, draw_detected_grid
from vision.perspective_transform import DEFAULT_BOARD_SIZE, four_point_transform
from vision.preprocessing import preprocess_image

BOARD_SIZE = 9


@dataclass
class GridExtractionResult:
    """Output bundle produced by `extract_sudoku_grid`."""

    success: bool
    grid: Optional[List[List[int]]] = None
    confidence_grid: Optional[List[List[float]]] = None
    message: str = ""
    overlay_image: Optional[np.ndarray] = None
    warped_image: Optional[np.ndarray] = None
    preprocessed_image: Optional[np.ndarray] = None
    recognized_count: int = 0
    low_confidence_cells: List[tuple[int, int]] = field(default_factory=list)
    tesseract_available: bool = True


def extract_sudoku_grid(
    image: np.ndarray,
    recognizer: Optional[DigitRecognizer] = None,
    board_size: int = DEFAULT_BOARD_SIZE,
) -> GridExtractionResult:
    """Detect a Sudoku board in `image`, warp it flat, and recognize all 81 cells.

    Args:
        image: Input BGR image containing a Sudoku puzzle.
        recognizer: Optional custom DigitRecognizer (defaults to Tesseract OCR).
        board_size: Square pixel dimension of the perspective-warped board.

    Returns:
        GridExtractionResult containing the extracted 9x9 matrix, intermediate
        visualizations, and user-friendly status messages.
    """
    if image is None or image.size == 0:
        return GridExtractionResult(
            success=False,
            message="The provided image is empty. Please capture or upload a valid photo.",
            tesseract_available=is_tesseract_available(),
        )

    try:
        resized, _ = resize_max_dimension(image, max_dim=1280)

        # First attempt: standard adaptive preprocessing
        prep = preprocess_image(resized, use_illumination_norm=False)
        corners = detect_sudoku_contour(prep.dilated, resized.shape)

        # Second attempt: shadow/illumination-compensated preprocessing for uneven lighting
        if corners is None:
            prep_norm = preprocess_image(resized, use_illumination_norm=True)
            corners = detect_sudoku_contour(prep_norm.dilated, resized.shape)
            if corners is not None:
                prep = prep_norm

        if corners is None:
            return GridExtractionResult(
                success=False,
                message=(
                    "Could not detect a Sudoku board boundary. Try taking a clearer, "
                    "well-lit photo where all four outer borders of the grid are fully visible."
                ),
                preprocessed_image=prep.threshold,
                tesseract_available=is_tesseract_available(),
            )

        overlay = draw_detected_grid(resized, corners)
        warped = four_point_transform(resized, corners, output_size=board_size)

        if recognizer is None:
            recognizer = TesseractDigitRecognizer()

        tess_ok = True
        if isinstance(recognizer, TesseractDigitRecognizer):
            tess_ok = recognizer.available

        if not tess_ok:
            return GridExtractionResult(
                success=False,
                grid=[[0] * BOARD_SIZE for _ in range(BOARD_SIZE)],
                confidence_grid=[[0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)],
                overlay_image=overlay,
                warped_image=warped,
                preprocessed_image=prep.threshold,
                tesseract_available=False,
                message=(
                    "Sudoku grid detected, but Tesseract OCR was not found on this system. "
                    "Install Tesseract OCR (or set the TESSERACT_CMD environment variable) "
                    "and try again. You can also enter the digits manually below."
                ),
            )

        cells = extract_all_cells(warped)
        grid = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        conf_grid = [[0.0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        low_conf_cells: List[tuple[int, int]] = []
        recognized_count = 0

        for cell in cells:
            if cell.is_empty:
                continue
            digit, conf = recognizer.recognize_digit(cell.processed_cell)
            grid[cell.row][cell.col] = digit
            conf_grid[cell.row][cell.col] = round(conf, 1)
            if digit != 0:
                recognized_count += 1
                if conf < 70.0:
                    low_conf_cells.append((cell.row, cell.col))
            else:
                # Non-empty cell where OCR failed to read a digit: flag for user review
                low_conf_cells.append((cell.row, cell.col))

        if recognized_count == 0:
            return GridExtractionResult(
                success=True,
                grid=grid,
                confidence_grid=conf_grid,
                overlay_image=overlay,
                warped_image=warped,
                preprocessed_image=prep.threshold,
                recognized_count=0,
                low_confidence_cells=low_conf_cells,
                tesseract_available=True,
                message=(
                    "Grid detected, but no digits were confidently recognized. "
                    "Try a sharper image or enter the digits manually in the review grid."
                ),
            )

        msg = (
            f"Extracted {recognized_count} digit(s) from the image. "
            "Please review and correct any misread cells before clicking Solve."
        )
        if low_conf_cells:
            msg += f" ({len(low_conf_cells)} cell(s) had low OCR confidence and are worth double-checking.)"

        return GridExtractionResult(
            success=True,
            grid=grid,
            confidence_grid=conf_grid,
            overlay_image=overlay,
            warped_image=warped,
            preprocessed_image=prep.threshold,
            recognized_count=recognized_count,
            low_confidence_cells=low_conf_cells,
            tesseract_available=True,
            message=msg,
        )
    except Exception as exc:
        return GridExtractionResult(
            success=False,
            message=f"An unexpected error occurred while processing the image: {exc}",
            tesseract_available=is_tesseract_available(),
        )

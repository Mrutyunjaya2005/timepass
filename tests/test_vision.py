"""Unit and integration tests for the Sudoku computer vision pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from utils.image_utils import ImageLoadError, load_image_from_bytes
from vision.cell_extraction import clean_cell_image, extract_all_cells, split_into_cells
from vision.digit_recognition import DigitRecognizer, is_tesseract_available
from vision.extract_grid import extract_sudoku_grid
from vision.grid_detection import detect_sudoku_contour, order_corner_points
from vision.perspective_transform import four_point_transform
from vision.preprocessing import preprocess_image

SAMPLE_GRID = [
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


def _load_clean_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _render_sudoku_image(
    grid: list[list[int]],
    board_px: int = 720,
    margin: int = 90,
    bg_color: tuple[int, int, int] = (242, 244, 248),
) -> np.ndarray:
    """Create a realistic synthetic Sudoku photo (OpenCV BGR array)."""
    canvas_size = board_px + margin * 2
    img = Image.new("RGB", (canvas_size, canvas_size), bg_color)
    draw = ImageDraw.Draw(img)

    # White paper square behind the grid
    draw.rectangle(
        [margin, margin, margin + board_px, margin + board_px],
        fill=(255, 255, 255),
    )

    cell = board_px / 9.0
    font = _load_clean_font(int(cell * 0.62))

    # Draw grid lines (thicker for 3x3 subgrid borders)
    for i in range(10):
        offset = int(round(i * cell))
        width = 6 if i % 3 == 0 else 2
        draw.line(
            [(margin + offset, margin), (margin + offset, margin + board_px)],
            fill=(15, 23, 42),
            width=width,
        )
        draw.line(
            [(margin, margin + offset), (margin + board_px, margin + offset)],
            fill=(15, 23, 42),
            width=width,
        )

    # Draw digits centered inside each non-zero cell
    for r in range(9):
        for c in range(9):
            val = grid[r][c]
            if val == 0:
                continue
            text = str(val)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            cx = margin + c * cell + (cell - tw) / 2.0 - bbox[0]
            cy = margin + r * cell + (cell - th) / 2.0 - bbox[1]
            draw.text((cx, cy), text, fill=(10, 10, 10), font=font)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _apply_perspective_tilt(image: np.ndarray) -> np.ndarray:
    """Apply a realistic camera perspective skew to a synthetic board photo."""
    h, w = image.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array(
        [
            [w * 0.08, h * 0.05],
            [w * 0.90, h * 0.11],
            [w * 0.95, h * 0.94],
            [w * 0.03, h * 0.89],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (w, h), borderValue=(220, 224, 230))


class _DummyRecognizer(DigitRecognizer):
    """Deterministic stub recognizer for testing pipeline wiring without OCR."""

    def recognize_digit(self, cell_image: np.ndarray | None) -> tuple[int, float]:
        if cell_image is None:
            return 0, 0.0
        return 5, 99.0


def test_order_corner_points() -> None:
    shuffled = np.array([[400, 400], [50, 420], [420, 40], [40, 50]], dtype=np.float32)
    ordered = order_corner_points(shuffled)
    assert np.allclose(ordered[0], [40, 50])   # TL
    assert np.allclose(ordered[1], [420, 40])  # TR
    assert np.allclose(ordered[2], [400, 400]) # BR
    assert np.allclose(ordered[3], [50, 420])  # BL


def test_load_image_from_bytes_validation() -> None:
    with pytest.raises(ImageLoadError):
        load_image_from_bytes(b"")

    with pytest.raises(ImageLoadError):
        load_image_from_bytes(b"not an image file")

    tiny = np.full((20, 20, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", tiny)
    assert ok
    with pytest.raises(ImageLoadError):
        load_image_from_bytes(encoded.tobytes())


def test_detect_and_warp_clean_board() -> None:
    image = _render_sudoku_image(SAMPLE_GRID)
    prep = preprocess_image(image)
    corners = detect_sudoku_contour(prep.dilated, image.shape)
    assert corners is not None
    assert corners.shape == (4, 2)

    warped = four_point_transform(image, corners, output_size=900)
    assert warped.shape == (900, 900, 3)

    cells = split_into_cells(warped)
    assert len(cells) == 81


def test_detect_and_warp_perspective_tilted_board() -> None:
    image = _apply_perspective_tilt(_render_sudoku_image(SAMPLE_GRID))
    prep = preprocess_image(image)
    corners = detect_sudoku_contour(prep.dilated, image.shape)
    assert corners is not None

    warped = four_point_transform(image, corners, output_size=900)
    cells = extract_all_cells(warped)
    assert len(cells) == 81

    # Verify empty vs non-empty detection aligns accurately with SAMPLE_GRID
    empty_matches = sum(
        1
        for cell in cells
        if cell.is_empty == (SAMPLE_GRID[cell.row][cell.col] == 0)
    )
    assert empty_matches == 81


def test_blank_image_returns_no_grid() -> None:
    blank = np.full((600, 600, 3), 245, dtype=np.uint8)
    result = extract_sudoku_grid(blank, recognizer=_DummyRecognizer())
    assert result.success is False
    assert result.grid is None
    assert "detect" in result.message.lower()


def test_clean_cell_image_empty_vs_digit() -> None:
    empty_cell = np.full((100, 100, 3), 255, dtype=np.uint8)
    # Add outer grid borders that should be ignored
    cv2.rectangle(empty_cell, (0, 0), (99, 99), (0, 0, 0), 4)
    processed_empty, is_empty = clean_cell_image(empty_cell)
    assert is_empty is True
    assert processed_empty is None

    digit_cell = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.rectangle(digit_cell, (0, 0), (99, 99), (0, 0, 0), 4)
    cv2.putText(digit_cell, "7", (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 2.1, (10, 10, 10), 6)
    processed_digit, is_empty = clean_cell_image(digit_cell)
    assert is_empty is False
    assert processed_digit is not None
    assert processed_digit.shape == (100, 100)


def test_extract_grid_with_stub_recognizer() -> None:
    image = _render_sudoku_image(SAMPLE_GRID)
    result = extract_sudoku_grid(image, recognizer=_DummyRecognizer())
    assert result.success is True
    assert result.grid is not None
    assert result.overlay_image is not None
    assert result.warped_image is not None

    expected_clues = sum(1 for row in SAMPLE_GRID for val in row if val != 0)
    assert result.recognized_count == expected_clues


@pytest.mark.skipif(not is_tesseract_available(), reason="Tesseract OCR not installed")
def test_extract_grid_end_to_end_with_tesseract() -> None:
    image = _render_sudoku_image(SAMPLE_GRID)
    result = extract_sudoku_grid(image)
    assert result.success is True
    assert result.grid is not None
    assert result.tesseract_available is True

    correct_cells = sum(
        1
        for r in range(9)
        for c in range(9)
        if result.grid[r][c] == SAMPLE_GRID[r][c]
    )
    # Require very high real-world OCR accuracy across all 81 cells
    assert correct_cells >= 79, f"Expected >=79/81 cells correct, got {correct_cells}/81: {result.grid}"

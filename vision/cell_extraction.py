"""Divide a warped Sudoku board into 81 cleaned cells for digit recognition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

BOARD_SIZE = 9


@dataclass
class ExtractedCell:
    """Represents a single extracted cell from the warped 9x9 board."""

    row: int
    col: int
    raw_cell: np.ndarray
    processed_cell: np.ndarray | None
    is_empty: bool


def split_into_cells(warped_board: np.ndarray) -> List[Tuple[int, int, np.ndarray]]:
    """Slice a square top-down Sudoku board image into 81 cell patches."""
    if warped_board is None or warped_board.size == 0:
        raise ValueError("Cannot split an empty warped board.")

    height, width = warped_board.shape[:2]
    cell_h = height / float(BOARD_SIZE)
    cell_w = width / float(BOARD_SIZE)

    cells: List[Tuple[int, int, np.ndarray]] = []
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            y1 = int(round(row * cell_h))
            y2 = int(round((row + 1) * cell_h))
            x1 = int(round(col * cell_w))
            x2 = int(round((col + 1) * cell_w))
            cells.append((row, col, warped_board[y1:y2, x1:x2].copy()))

    return cells


def _remove_border_lines(binary_inv: np.ndarray) -> np.ndarray:
    """Remove any leftover grid-line components touching the cell perimeter."""
    h, w = binary_inv.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)

    cleaned = binary_inv.copy()
    edge_pad = max(1, int(min(h, w) * 0.04))

    for label in range(1, num_labels):
        x, y, bw, bh, area = stats[label]
        touches_edge = (
            x <= edge_pad
            or y <= edge_pad
            or (x + bw) >= (w - edge_pad)
            or (y + bh) >= (h - edge_pad)
        )
        # Drop thin edge-hugging line segments or tiny border specks
        aspect = max(bw / max(bh, 1), bh / max(bw, 1))
        if touches_edge and (aspect > 3.2 or area < (h * w * 0.008)):
            cleaned[labels == label] = 0
        elif touches_edge and (bw > w * 0.85 or bh > h * 0.85):
            cleaned[labels == label] = 0

    return cleaned


def clean_cell_image(
    cell: np.ndarray,
    canvas_size: int = 100,
) -> tuple[np.ndarray | None, bool]:
    """Isolate a single digit inside a cell and detect whether the cell is empty.

    Returns:
        Tuple of `(ocr_ready_image, is_empty)`. When `is_empty` is False,
        `ocr_ready_image` is a crisp black-on-white square centered image ready
        for Tesseract OCR.
    """
    if cell is None or cell.size == 0:
        return None, True

    if cell.ndim == 3:
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell.copy()

    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return None, True

    # Crop inward to eliminate thick outer 3x3 and thin inner grid lines
    margin_y = max(3, int(h * 0.11))
    margin_x = max(3, int(w * 0.11))
    inner = gray[margin_y : h - margin_y, margin_x : w - margin_x]

    if inner.size == 0:
        return None, True

    # Normalize local contrast so lightly printed digits stay dark and clean
    ih, iw = inner.shape[:2]
    block_size = max(11, int(min(ih, iw) * 0.35) | 1)
    if block_size % 2 == 0:
        block_size += 1

    # Skip adaptive noise explosion on near-uniform blank paper cells
    if float(np.std(inner)) < 12.0:
        return None, True

    blurred = cv2.GaussianBlur(inner, (3, 3), 0)
    # Otsu works very cleanly when a digit is present against relatively flat paper
    _, binary_inv = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # Check if Otsu split slight background shading rather than real ink
    raw_ink_ratio = cv2.countNonZero(binary_inv) / float(ih * iw)
    if raw_ink_ratio > 0.45 or raw_ink_ratio < 0.015:
        binary_inv = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=block_size,
            C=10,
        )

    cleaned = _remove_border_lines(binary_inv)

    # Find connected components and select the largest valid digit-like region
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    inner_area = float(ih * iw)

    best_label = -1
    best_area = 0
    for label in range(1, num_labels):
        x, y, bw, bh, area = stats[label]
        area_ratio = area / inner_area
        if area_ratio < 0.015:
            continue
        # Reject tiny specks or huge shadows covering almost the whole cell
        if bh < ih * 0.25 or bw > iw * 0.92 or bh > ih * 0.95:
            continue
        # Keep components overlapping the central region of the cell
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        if not (0.15 * iw <= cx <= 0.85 * iw and 0.15 * ih <= cy <= 0.85 * ih):
            continue

        if area > best_area:
            best_area = area
            best_label = label

    if best_label == -1:
        return None, True

    # Build a clean mask containing the primary digit component (plus nearby stroke fragments)
    bx, by, bw, bh, _ = stats[best_label]
    digit_mask = np.zeros_like(cleaned)
    digit_mask[labels == best_label] = 255

    # Include any significant nearby fragment (e.g., slightly broken '5' or '7')
    for label in range(1, num_labels):
        if label == best_label:
            continue
        x, y, fw, fh, area = stats[label]
        if area / inner_area < 0.006:
            continue
        overlaps_x = x <= bx + bw + 4 and x + fw >= bx - 4
        overlaps_y = y <= by + bh + 4 and y + fh >= by - 4
        if overlaps_x and overlaps_y:
            digit_mask[labels == label] = 255

    # Tight bounding box around the isolated digit
    ys, xs = np.where(digit_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None, True

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    digit_crop = digit_mask[y1:y2, x1:x2]

    # Scale digit to occupy ~60% of the square OCR canvas with generous white padding
    dh, dw = digit_crop.shape[:2]
    target_digit_max = int(canvas_size * 0.62)
    scale = target_digit_max / float(max(dh, dw))
    new_w = max(1, int(round(dw * scale)))
    new_h = max(1, int(round(dh * scale)))
    resized_digit = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    _, resized_digit = cv2.threshold(resized_digit, 127, 255, cv2.THRESH_BINARY)

    # Place white-on-black digit onto centered canvas, then invert to black-on-white for OCR
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    offset_x = (canvas_size - new_w) // 2
    offset_y = (canvas_size - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized_digit

    black_on_white = cv2.bitwise_not(canvas)
    return black_on_white, False


def extract_all_cells(warped_board: np.ndarray) -> List[ExtractedCell]:
    """Extract and preprocess all 81 Sudoku cells from a warped board."""
    extracted: List[ExtractedCell] = []
    for row, col, raw_cell in split_into_cells(warped_board):
        processed, is_empty = clean_cell_image(raw_cell)
        extracted.append(
            ExtractedCell(
                row=row,
                col=col,
                raw_cell=raw_cell,
                processed_cell=processed,
                is_empty=is_empty,
            )
        )
    return extracted

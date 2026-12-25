"""Perspective transformation to warp a detected Sudoku board top-down."""

from __future__ import annotations

import cv2
import numpy as np

from vision.grid_detection import order_corner_points

DEFAULT_BOARD_SIZE = 900  # Evenly divisible by 9 (100x100 px per cell)


def four_point_transform(
    image: np.ndarray,
    corners: np.ndarray,
    output_size: int = DEFAULT_BOARD_SIZE,
) -> np.ndarray:
    """Warp the quadrilateral defined by `corners` into a square top-down view.

    Args:
        image: Source BGR or grayscale image.
        corners: Four corner points of the Sudoku grid.
        output_size: Width and height in pixels of the square output board.

    Returns:
        Warped square image of shape (output_size, output_size[, channels]).
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot warp an empty image.")

    ordered = order_corner_points(corners)

    destination = np.array(
        [
            [0, 0],
            [output_size - 1, 0],
            [output_size - 1, output_size - 1],
            [0, output_size - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(ordered, destination)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_CUBIC,
    )
    return warped

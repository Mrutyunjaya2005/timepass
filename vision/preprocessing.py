"""Image preprocessing pipeline for Sudoku board detection."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PreprocessedImage:
    """Intermediate images produced during preprocessing."""

    original: np.ndarray
    gray: np.ndarray
    blurred: np.ndarray
    threshold: np.ndarray
    dilated: np.ndarray


def _odd_kernel_size(value: int, minimum: int = 3, maximum: int = 15) -> int:
    """Clamp and round an integer to an odd kernel size suitable for OpenCV."""
    size = max(minimum, min(maximum, value))
    if size % 2 == 0:
        size += 1
    return size


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Reduce strong shadows and uneven lighting across paper photos."""
    kernel_dim = _odd_kernel_size(int(min(gray.shape[:2]) * 0.06), minimum=15, maximum=51)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_dim, kernel_dim))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    # Divide out slow lighting variation while keeping dark ink crisp
    normalized = cv2.divide(gray, background, scale=255)
    return normalized


def preprocess_image(
    image: np.ndarray,
    use_illumination_norm: bool = False,
) -> PreprocessedImage:
    """Prepare a BGR or grayscale photo for Sudoku contour detection.

    Steps:
        1. Convert to grayscale.
        2. Optionally normalize uneven shadows/lighting.
        3. Apply Gaussian blur to suppress sensor noise.
        4. Apply adaptive Gaussian thresholding (inverted so lines are white).
        5. Apply gentle morphological closing/dilation to repair broken grid lines.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty image.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    working_gray = normalize_illumination(gray) if use_illumination_norm else gray

    # Scale blur and threshold block size slightly with image resolution
    min_dim = min(working_gray.shape[:2])
    blur_size = _odd_kernel_size(int(min_dim * 0.008), minimum=5, maximum=9)
    block_size = _odd_kernel_size(int(min_dim * 0.025), minimum=11, maximum=31)

    blurred = cv2.GaussianBlur(working_gray, (blur_size, blur_size), 0)

    threshold = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block_size,
        C=2 if use_illumination_norm else 3,
    )

    # Connect small gaps along outer board borders without merging unrelated objects
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    dilated = cv2.dilate(closed, close_kernel, iterations=1)

    return PreprocessedImage(
        original=image,
        gray=gray,
        blurred=blurred,
        threshold=threshold,
        dilated=dilated,
    )

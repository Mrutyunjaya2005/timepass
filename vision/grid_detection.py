"""Sudoku grid contour detection and corner ordering."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


def order_corner_points(points: np.ndarray) -> np.ndarray:
    """Order four quadrilateral vertices as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.array(points, dtype=np.float32).reshape(4, 2)

    rect = np.zeros((4, 2), dtype=np.float32)

    # Top-left has smallest (x + y), bottom-right has largest (x + y)
    coord_sum = pts.sum(axis=1)
    rect[0] = pts[np.argmin(coord_sum)]
    rect[2] = pts[np.argmax(coord_sum)]

    # Top-right has smallest (y - x), bottom-left has largest (y - x)
    coord_diff = np.diff(pts, axis=1).reshape(4)
    rect[1] = pts[np.argmin(coord_diff)]
    rect[3] = pts[np.argmax(coord_diff)]

    return rect


def _angle_between(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Return the interior angle in degrees at vertex p2."""
    v1 = p1 - p2
    v2 = p3 - p2
    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm_product == 0:
        return 0.0
    cos_theta = np.clip(np.dot(v1, v2) / norm_product, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _is_valid_board_quad(
    ordered_corners: np.ndarray,
    contour_area: float,
    image_area: float,
    min_area_ratio: float = 0.08,
    max_area_ratio: float = 0.995,
) -> bool:
    """Validate that a four-point contour looks geometrically like a Sudoku board."""
    if image_area <= 0:
        return False

    area_ratio = contour_area / image_area
    if not (min_area_ratio <= area_ratio <= max_area_ratio):
        return False

    # Check side lengths for degeneracy and reasonable square-ish perspective
    tl, tr, br, bl = ordered_corners
    top = float(np.linalg.norm(tr - tl))
    right = float(np.linalg.norm(br - tr))
    bottom = float(np.linalg.norm(br - bl))
    left = float(np.linalg.norm(bl - tl))

    sides = [top, right, bottom, left]
    if min(sides) < 40.0:
        return False

    avg_width = (top + bottom) / 2.0
    avg_height = (left + right) / 2.0
    aspect_ratio = avg_width / avg_height if avg_height > 0 else 0.0
    if not (0.50 <= aspect_ratio <= 2.00):
        return False

    # Opposite sides should not be wildly different (rules out extreme trapezoids)
    if min(top, bottom) / max(top, bottom) < 0.45:
        return False
    if min(left, right) / max(left, right) < 0.45:
        return False

    # Ensure corners are well-formed angles (not flat/needle shapes)
    for i in range(4):
        prev_pt = ordered_corners[(i - 1) % 4]
        curr_pt = ordered_corners[i]
        next_pt = ordered_corners[(i + 1) % 4]
        angle = _angle_between(prev_pt, curr_pt, next_pt)
        if not (45.0 <= angle <= 135.0):
            return False

    return True


def _quad_grid_score(
    binary_image: np.ndarray,
    ordered_corners: np.ndarray,
    contour_area: float,
) -> float:
    """Score a candidate quadrilateral using area, margin tightness, and grid lines.

    A Sudoku board sitting on a white sheet of paper creates TWO nested quads:
      1. The outer paper edge (larger area, blank margin around the inner grid).
      2. The actual Sudoku grid (tight border, grid lines spanning edge-to-edge).

    Warping the candidate's binary mask into a small square lets us reward
    tightly-framed grid structures and strongly penalize loose paper sheets.
    """
    sample_size = 180
    dst = np.array(
        [
            [0, 0],
            [sample_size - 1, 0],
            [sample_size - 1, sample_size - 1],
            [0, sample_size - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered_corners, dst)
    warped = cv2.warpPerspective(
        binary_image,
        matrix,
        (sample_size, sample_size),
        flags=cv2.INTER_NEAREST,
    )

    # Ignore the outer 2% border itself and examine the inner 96%
    pad = 4
    inner = warped[pad : sample_size - pad, pad : sample_size - pad]
    inner_density = cv2.countNonZero(inner) / float(inner.size)
    if inner_density < 0.03:
        return 0.0

    # Detect actual long horizontal and vertical lines spanning most of the quad.
    # On a true Sudoku grid, internal 1/9..8/9 lines span edge-to-edge (~80%+).
    # On a paper sheet enclosing a smaller grid, there are margins so lines are shorter.
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(sample_size * 0.65), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(sample_size * 0.65)))
    h_lines = cv2.morphologyEx(warped, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(warped, cv2.MORPH_OPEN, v_kernel)
    line_union = cv2.bitwise_or(h_lines, v_lines)

    # Count distinct horizontal/vertical grid line bands inside the middle 90%
    mid_pad = int(sample_size * 0.06)
    h_proj = (h_lines[:, mid_pad:-mid_pad] > 0).mean(axis=1)
    v_proj = (v_lines[mid_pad:-mid_pad, :] > 0).mean(axis=0)
    h_peaks = int((h_proj > 0.55).sum())
    v_peaks = int((v_proj > 0.55).sum())

    # Check how tightly internal grid lines fill the candidate quad
    ys, xs = np.where(line_union[pad:-pad, pad:-pad] > 0)
    if len(xs) > 0 and len(ys) > 0:
        inner_h, inner_w = inner.shape[:2]
        span_x = (xs.max() - xs.min() + 1) / float(inner_w)
        span_y = (ys.max() - ys.min() + 1) / float(inner_h)
        tightness = span_x * span_y
    else:
        tightness = 0.0

    # Check how much of the ring just inside the outer edge has grid-line intersections
    ring_band = 14
    top_strip = (v_lines[pad : pad + ring_band, mid_pad:-mid_pad] > 0).mean()
    bot_strip = (v_lines[-pad - ring_band : -pad, mid_pad:-mid_pad] > 0).mean()
    left_strip = (h_lines[mid_pad:-mid_pad, pad : pad + ring_band] > 0).mean()
    right_strip = (h_lines[mid_pad:-mid_pad, -pad - ring_band : -pad] > 0).mean()
    border_attachment = (top_strip + bot_strip + left_strip + right_strip) / 4.0

    # Strongly reward quads that have real internal grid lines attached to all 4 edges
    grid_line_factor = 1.0 + min(h_peaks + v_peaks, 120) / 40.0
    tightness_factor = 0.15 if tightness < 0.72 else (0.55 if tightness < 0.86 else 1.35)
    attachment_factor = 0.25 if border_attachment < 0.025 else 1.0 + min(border_attachment * 6.0, 1.5)

    return contour_area * grid_line_factor * tightness_factor * attachment_factor


def _approx_to_quad(
    contour: np.ndarray,
    epsilons: Sequence[float] = (0.02, 0.03, 0.04, 0.05),
) -> Optional[np.ndarray]:
    """Approximate a contour to a convex 4-vertex polygon if possible."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None

    for eps in epsilons:
        approx = cv2.approxPolyDP(contour, eps * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2)

    # Fallback: convex hull approximation for slightly jagged hand-cropped borders
    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)
    for eps in epsilons:
        approx = cv2.approxPolyDP(hull, eps * hull_perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2)

    return None


def _corners_close(a: np.ndarray, b: np.ndarray, tol: float = 12.0) -> bool:
    """Return True if two ordered quadrilaterals represent essentially the same border."""
    return bool(np.max(np.linalg.norm(a - b, axis=1)) < tol)


def detect_sudoku_contour(
    binary_image: np.ndarray,
    image_shape: Tuple[int, ...],
    min_area_ratio: float = 0.08,
) -> Optional[np.ndarray]:
    """Detect and return the ordered 4 corner points of the Sudoku board.

    Inspects contours from RETR_LIST so that when a Sudoku board sits inside a
    larger rectangular paper sheet or screenshot frame, the tightly-framed grid
    itself beats the blank outer border.

    Returns:
        Array of shape (4, 2) ordered as [TL, TR, BR, BL], or None if no valid
        Sudoku board contour is found.
    """
    if binary_image is None or binary_image.size == 0:
        return None

    height, width = image_shape[:2]
    image_area = float(height * width)

    best_corners: Optional[np.ndarray] = None
    best_score = 0.0
    evaluated_quads: list[np.ndarray] = []

    contours, _ = cv2.findContours(
        binary_image,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < image_area * min_area_ratio:
            break

        quad = _approx_to_quad(contour)
        if quad is None:
            continue

        ordered = order_corner_points(quad)
        if not _is_valid_board_quad(
            ordered,
            contour_area=area,
            image_area=image_area,
            min_area_ratio=min_area_ratio,
        ):
            continue

        # Skip near-duplicate contours (e.g., inner vs outer edge of same thick border)
        if any(_corners_close(ordered, prev, tol=10.0) for prev in evaluated_quads):
            continue
        evaluated_quads.append(ordered)

        score = _quad_grid_score(binary_image, ordered, area)
        if score > best_score:
            best_score = score
            best_corners = ordered

    return best_corners


def draw_detected_grid(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return a copy of `image` with the detected board boundary highlighted."""
    overlay = image.copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    pts = corners.astype(np.int32).reshape((-1, 1, 2))
    thickness = max(3, int(min(overlay.shape[:2]) * 0.006))
    cv2.polylines(overlay, [pts], isClosed=True, color=(16, 185, 129), thickness=thickness)

    radius = max(6, int(min(overlay.shape[:2]) * 0.012))
    for point in corners.astype(np.int32):
        cv2.circle(overlay, tuple(point), radius, (245, 158, 11), -1)
        cv2.circle(overlay, tuple(point), radius, (255, 255, 255), max(1, thickness // 3))

    return overlay

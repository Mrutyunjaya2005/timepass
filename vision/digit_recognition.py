"""Isolated digit recognition module backed by Pytesseract.

Designed behind a minimal `DigitRecognizer` interface so a CNN classifier
can replace Tesseract in the future without touching the rest of the pipeline.
"""

from __future__ import annotations

import os
import re
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import pytesseract
    from pytesseract import Output, TesseractError, TesseractNotFoundError
except ImportError:  # pragma: no cover - handled gracefully when missing
    pytesseract = None
    Output = None
    TesseractError = RuntimeError
    TesseractNotFoundError = FileNotFoundError


def _candidate_tesseract_paths() -> list[Path]:
    """Return common locations where Tesseract OCR may be installed on Windows."""
    paths: list[Path] = []
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        paths.append(Path(env_cmd))

    on_path = shutil.which("tesseract")
    if on_path:
        paths.append(Path(on_path))

    paths.extend(
        [
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        ]
    )

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        paths.append(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")

    return paths


def configure_tesseract() -> Optional[str]:
    """Locate the Tesseract executable and configure pytesseract automatically."""
    if pytesseract is None:
        return None

    for path in _candidate_tesseract_paths():
        if path.is_file():
            resolved = str(path)
            pytesseract.pytesseract.tesseract_cmd = resolved
            return resolved

    return None


def get_tesseract_path() -> Optional[str]:
    """Return the configured Tesseract executable path, if found."""
    return configure_tesseract()


def is_tesseract_available() -> bool:
    """Return True if pytesseract and the Tesseract OCR binary are usable."""
    if pytesseract is None:
        return False
    return configure_tesseract() is not None


class DigitRecognizer(ABC):
    """Abstract interface for single-cell Sudoku digit recognizers (1–9 or 0)."""

    @abstractmethod
    def recognize_digit(self, cell_image: Optional[np.ndarray]) -> Tuple[int, float]:
        """Recognize a single digit from a preprocessed cell image.

        Returns:
            Tuple of `(digit, confidence)` where `digit` is 0 if empty/unrecognized
            or 1–9 when recognized, and `confidence` is in [0.0, 100.0].
        """


def _parse_digit_from_text(text: str) -> int:
    """Extract a valid Sudoku digit (1–9) from raw OCR text, else 0."""
    match = re.search(r"[1-9]", text.strip())
    return int(match.group(0)) if match else 0


class TesseractDigitRecognizer(DigitRecognizer):
    """OCR-based digit recognizer powered by Tesseract (single-character mode)."""

    def __init__(self) -> None:
        self.tesseract_cmd = configure_tesseract()
        self.available = self.tesseract_cmd is not None

    def _run_ocr(self, image: np.ndarray, psm: int) -> Tuple[int, float]:
        """Run a single Tesseract OCR pass with a 1–9 whitelist."""
        config = f"--oem 3 --psm {psm} -c tessedit_char_whitelist=123456789"

        # Prefer image_to_data to capture confidence alongside the recognized digit
        data = pytesseract.image_to_data(image, config=config, output_type=Output.DICT)
        best_digit = 0
        best_conf = -1.0

        for text, conf_raw in zip(data.get("text", []), data.get("conf", [])):
            digit = _parse_digit_from_text(str(text))
            if digit == 0:
                continue
            try:
                conf = float(conf_raw)
            except (TypeError, ValueError):
                conf = 0.0
            if conf > best_conf:
                best_conf = conf
                best_digit = digit

        if best_digit != 0:
            return best_digit, max(0.0, best_conf)

        # Fallback to image_to_string (occasionally catches digits image_to_data skips)
        raw_text = pytesseract.image_to_string(image, config=config)
        digit = _parse_digit_from_text(raw_text)
        return (digit, 50.0) if digit != 0 else (0, 0.0)

    def recognize_digit(self, cell_image: Optional[np.ndarray]) -> Tuple[int, float]:
        """Recognize a digit (1–9) from a centered black-on-white cell image."""
        if cell_image is None or cell_image.size == 0:
            return 0, 0.0

        if not self.available:
            return 0, 0.0

        try:
            # Primary pass: single character mode (--psm 10)
            digit, conf = self._run_ocr(cell_image, psm=10)
            if digit != 0 and conf >= 45.0:
                return digit, conf

            # Second pass: slightly dilated strokes (helps thin/faint fonts like '1' or '7')
            inv = cv2.bitwise_not(cell_image)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            thickened = cv2.bitwise_not(cv2.dilate(inv, kernel, iterations=1))

            digit2, conf2 = self._run_ocr(thickened, psm=10)
            if digit2 != 0 and conf2 > conf:
                digit, conf = digit2, conf2

            # Third pass: single word mode (--psm 8) as a last resort
            if digit == 0:
                digit3, conf3 = self._run_ocr(cell_image, psm=8)
                if digit3 != 0:
                    digit, conf = digit3, conf3

            return digit, conf
        except (TesseractNotFoundError, TesseractError, OSError):
            return 0, 0.0

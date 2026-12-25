"""Utility functions for safe image loading and format conversions."""

from __future__ import annotations

import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_FORMATS = ("png", "jpg", "jpeg", "webp", "bmp")


class ImageLoadError(ValueError):
    """Raised when an uploaded or captured image cannot be decoded."""


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a Pillow Image into an OpenCV BGR uint8 NumPy array."""
    if image is None:
        raise ImageLoadError("No image was provided.")

    # Respect EXIF orientation tags common in phone/camera photos
    image = ImageOps.exif_transpose(image)

    if image.mode == "RGBA":
        # Composite transparent images onto a clean white background
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        rgb = np.array(background)
    elif image.mode != "RGB":
        rgb = np.array(image.convert("RGB"))
    else:
        rgb = np.array(image)

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR array with validation."""
    if not image_bytes:
        raise ImageLoadError("The uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            pil_img.load()
            bgr = pil_to_bgr(pil_img)
    except UnidentifiedImageError as exc:
        raise ImageLoadError(
            "Unsupported or corrupted image file. Please upload a PNG, JPG, JPEG, WEBP, or BMP image."
        ) from exc
    except ImageLoadError:
        raise
    except Exception as exc:
        raise ImageLoadError(f"Could not read the image file: {exc}") from exc

    if bgr.size == 0 or bgr.shape[0] < 50 or bgr.shape[1] < 50:
        raise ImageLoadError(
            "The image is too small to contain a readable Sudoku board. Please provide a clearer photo."
        )

    return bgr


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR or grayscale image to RGB for Streamlit display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_max_dimension(
    image: np.ndarray,
    max_dim: int = 1280,
) -> Tuple[np.ndarray, float]:
    """Downscale large images while preserving aspect ratio.

    Returns:
        Tuple of (resized_image, scale_factor). If the image already fits
        within `max_dim`, it is returned unchanged with scale factor 1.0.
    """
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest <= max_dim:
        return image, 1.0

    scale = max_dim / float(largest)
    new_size = (int(round(width * scale)), int(round(height * scale)))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale

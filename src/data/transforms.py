from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np

from src.dip import METHODS, apply_dip


ImageSize: TypeAlias = int | tuple[int, int]


def _validate_image_size(image_size: ImageSize) -> tuple[int, int]:
    """
    Return image size as (height, width).
    """
    if isinstance(image_size, int):
        height = width = image_size
    else:
        if len(image_size) != 2:
            raise ValueError(
                "image_size must be an integer or (height, width)."
            )
        height, width = image_size

    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")

    return int(height), int(width)


def load_grayscale_image(image_path: str | Path) -> np.ndarray:
    """
    Load an image as an 8-bit grayscale NumPy array.
    """
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image file does not exist: {image_path}"
        )

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise ValueError(
            f"OpenCV could not decode image: {image_path}"
        )

    if image.ndim != 2:
        raise ValueError(
            f"Expected a grayscale image, got shape {image.shape}."
        )

    return image


def resize_image(
    image: np.ndarray,
    image_size: ImageSize = 256,
) -> np.ndarray:
    """
    Resize a grayscale image to (height, width).

    INTER_AREA is used for downscaling.
    INTER_CUBIC is used for upscaling.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image, got shape {image.shape}."
        )

    height, width = _validate_image_size(image_size)

    source_height, source_width = image.shape

    if (source_height, source_width) == (height, width):
        return image.copy()

    is_downscaling = (
        height < source_height or width < source_width
    )

    interpolation = (
        cv2.INTER_AREA if is_downscaling else cv2.INTER_CUBIC
    )

    resized = cv2.resize(
        image,
        (width, height),
        interpolation=interpolation,
    )

    return resized


def apply_dip_method(
    image: np.ndarray,
    method: str = "original",
) -> np.ndarray:
    """
    Apply exactly one selected DIP method.

    Available methods are defined in src/dip/__init__.py.
    """
    if method not in METHODS:
        raise ValueError(
            f"Unknown DIP method '{method}'. "
            f"Available methods: {METHODS}"
        )

    result = apply_dip(image, method)

    if not isinstance(result, np.ndarray):
        raise TypeError(
            f"DIP method '{method}' did not return a NumPy array."
        )

    if result.ndim != 2:
        raise ValueError(
            f"DIP method '{method}' returned invalid shape: "
            f"{result.shape}"
        )

    if result.shape != image.shape:
        raise ValueError(
            f"DIP method '{method}' changed image dimensions: "
            f"{image.shape} -> {result.shape}"
        )

    if not np.isfinite(result).all():
        raise ValueError(
            f"DIP method '{method}' returned NaN or infinite values."
        )

    return np.clip(result, 0, 255).astype(np.uint8)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Convert an 8-bit image to float32 in the range [0, 1].
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image, got shape {image.shape}."
        )

    image = np.clip(image, 0, 255)

    normalized = image.astype(np.float32) / 255.0

    return normalized


def preprocess_image(
    image_path: str | Path,
    image_size: ImageSize = 256,
    method: str = "original",
) -> np.ndarray:
    """
    Complete deterministic preprocessing pipeline.

    Steps:
        1. Load grayscale image.
        2. Resize to the requested dimensions.
        3. Apply one optional DIP method.
        4. Normalize pixel values to [0, 1].
        5. Add a channel dimension.

    Returns:
        float32 NumPy array with shape (1, height, width).
    """
    image = load_grayscale_image(image_path)

    image = resize_image(
        image,
        image_size=image_size,
    )

    image = apply_dip_method(
        image,
        method=method,
    )

    image = normalize_image(image)

    # Grayscale channel-first format: (1, H, W)
    image = np.expand_dims(image, axis=0)

    return np.ascontiguousarray(image, dtype=np.float32)

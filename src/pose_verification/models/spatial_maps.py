"""Square crops and area-pooled signed evidence maps."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json

import numpy as np

from pose_verification.evaluation.evidence_cache import (
    CODE_AGREEMENT,
    CODE_EXTERIOR,
    CODE_FARTHER,
    CODE_MISSING,
    CODE_NEARER,
)
from pose_verification.evaluation.support import AGREEMENT_BAND_MM

CHANNEL_ORDER = ("agreement", "nearer", "farther", "missing")
POOLED_SIZE = 64
SIGNED_CHANNELS = 4

PREPROCESSING_CONTRACT = {
    "source": "native compact signed evidence restored from verified maps",
    "crop": (
        "tight bounding box of the rendered in-image silhouette, then a square "
        "of side max(height, width) with the silhouette centered; an odd extra "
        "padded pixel is placed on the bottom or right"
    ),
    "aspect_ratio": "preserved; the crop is padded with zeros rather than resized",
    "exterior": "all four channels are zero outside the silhouette",
    "missing_inside_silhouette": "the missing channel is one and the others are zero",
    "channels": list(CHANNEL_ORDER),
    "dtype": "float32",
    "mask_before_pooling": True,
    "pooling": (
        "pixel-area overlap averaging onto 64 x 64, including non-integer scales; "
        "pooled values are not thresholded and are not normalized by occupied area"
    ),
    "pixel_band_mm": AGREEMENT_BAND_MM,
    "unsigned": "[agreement, (nearer + farther) / 2, (nearer + farther) / 2, missing]",
    "pooled_size": POOLED_SIZE,
}


def preprocessing_fingerprint() -> str:
    encoded = json.dumps(PREPROCESSING_CONTRACT, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def signed_channels_from_maps(maps: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return native float32 channels [agreement, nearer, farther, missing]."""

    silhouette = np.asarray(maps["silhouette"], dtype=bool)
    channels = np.stack(
        [
            np.asarray(maps["agreement"], dtype=np.float32),
            np.asarray(maps["nearer"], dtype=np.float32),
            np.asarray(maps["farther"], dtype=np.float32),
            np.asarray(maps["missing"], dtype=np.float32),
        ],
        axis=0,
    )
    channels[:, ~silhouette] = 0.0
    occupancy = channels.sum(axis=0)
    if np.any(silhouette & (np.abs(occupancy - 1.0) > 1e-6)):
        raise ValueError("signed channels do not partition the silhouette")
    if np.any((~silhouette) & (occupancy != 0.0)):
        raise ValueError("exterior pixels must be zero in every signed channel")
    return channels


def signed_channels_from_crop(crop: np.ndarray) -> np.ndarray:
    codes = np.asarray(crop, dtype=np.uint8)
    channels = np.zeros((SIGNED_CHANNELS, codes.shape[0], codes.shape[1]), dtype=np.float32)
    channels[0] = codes == CODE_AGREEMENT
    channels[1] = codes == CODE_NEARER
    channels[2] = codes == CODE_FARTHER
    channels[3] = codes == CODE_MISSING
    if np.any((codes != CODE_EXTERIOR) & (channels.sum(axis=0) != 1.0)):
        raise ValueError("categorical crop codes do not form a partition")
    return channels


def tight_silhouette_box(silhouette: np.ndarray) -> tuple[int, int, int, int]:
    mask = np.asarray(silhouette, dtype=bool)
    if not np.any(mask):
        raise ValueError("cannot crop an empty silhouette")
    rows, cols = np.where(mask)
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def square_crop_channels(channels: np.ndarray) -> np.ndarray:
    """Crop to the tight silhouette box and pad to a centered square."""

    array = np.asarray(channels, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != SIGNED_CHANNELS:
        raise ValueError("signed channels must have shape (4, height, width)")
    occupancy = array.sum(axis=0) > 0.0
    row0, row1, col0, col1 = tight_silhouette_box(occupancy)
    cropped = array[:, row0:row1, col0:col1]
    height, width = cropped.shape[1], cropped.shape[2]
    side = max(height, width)
    pad_rows = side - height
    pad_cols = side - width
    top = pad_rows // 2
    bottom = pad_rows - top
    left = pad_cols // 2
    right = pad_cols - left
    return np.pad(
        cropped,
        ((0, 0), (top, bottom), (left, right)),
        mode="constant",
        constant_values=0.0,
    )


def area_pool(values: np.ndarray, size: int = POOLED_SIZE) -> np.ndarray:
    """Resample by pixel-area overlap averaging, including non-integer scales."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2:
        return _area_pool_2d(array, size).astype(np.float32)
    if array.ndim == 3:
        pooled = np.stack([_area_pool_2d(channel, size) for channel in array], axis=0)
        return pooled.astype(np.float32)
    raise ValueError("area pooling expects a 2D map or a stack of maps")


def pooled_signed_tensor(maps: Mapping[str, np.ndarray], size: int = POOLED_SIZE) -> np.ndarray:
    native = signed_channels_from_maps(maps)
    square = square_crop_channels(native)
    pooled = area_pool(square, size=size)
    occupancy = square.sum(axis=0)
    pooled_occupancy = area_pool(occupancy, size=size)
    if not np.allclose(pooled.sum(axis=0), pooled_occupancy, atol=1e-5, rtol=1e-5):
        raise ValueError("pooled signed channels do not reproduce pooled occupancy")
    return pooled


def pooled_signed_tensor_from_crop(crop: np.ndarray, size: int = POOLED_SIZE) -> np.ndarray:
    square = square_crop_channels(signed_channels_from_crop(crop))
    pooled = area_pool(square, size=size)
    occupancy = square.sum(axis=0)
    pooled_occupancy = area_pool(occupancy, size=size)
    if not np.allclose(pooled.sum(axis=0), pooled_occupancy, atol=1e-5, rtol=1e-5):
        raise ValueError("pooled signed channels do not reproduce pooled occupancy")
    return pooled


def unsigned_from_signed(signed: np.ndarray) -> np.ndarray:
    array = np.asarray(signed, dtype=np.float32)
    if array.shape[0] != SIGNED_CHANNELS:
        raise ValueError("unsigned conversion expects four signed channels")
    half = 0.5 * (array[1] + array[2])
    unsigned = np.stack([array[0], half, half, array[3]], axis=0)
    return unsigned.astype(np.float32)


def native_channel_fractions(channels: np.ndarray) -> dict[str, float]:
    occupancy = float(np.asarray(channels, dtype=np.float64).sum())
    if occupancy <= 0.0:
        raise ValueError("native occupancy must be positive")
    totals = np.asarray(channels, dtype=np.float64).sum(axis=(1, 2))
    return {
        name: float(total / occupancy) for name, total in zip(CHANNEL_ORDER, totals, strict=True)
    }


def pooled_channel_fractions(pooled: np.ndarray) -> dict[str, float]:
    occupancy = float(np.asarray(pooled, dtype=np.float64).sum())
    if occupancy <= 0.0:
        raise ValueError("pooled occupancy must be positive")
    totals = np.asarray(pooled, dtype=np.float64).sum(axis=(1, 2))
    return {
        name: float(total / occupancy) for name, total in zip(CHANNEL_ORDER, totals, strict=True)
    }


def _area_pool_2d(values: np.ndarray, size: int) -> np.ndarray:
    height, width = values.shape
    if height <= 0 or width <= 0 or size <= 0:
        raise ValueError("area pooling requires a positive map and output size")
    integral = np.pad(values.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    row_edges = np.linspace(0.0, float(height), size + 1)
    col_edges = np.linspace(0.0, float(width), size + 1)
    sampled = _sample_integral_grid(integral, row_edges, col_edges)
    totals = (
        sampled[1:, 1:]
        - sampled[:-1, 1:]
        - sampled[1:, :-1]
        + sampled[:-1, :-1]
    )
    row_area = np.diff(row_edges)[:, None]
    col_area = np.diff(col_edges)[None, :]
    return totals / (row_area * col_area)


def _sample_integral_grid(
    integral: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    """Bilinear samples of a corner integral image of piecewise-constant pixels."""

    max_row = integral.shape[0] - 1
    max_col = integral.shape[1] - 1
    row = np.clip(rows, 0.0, float(max_row))
    col = np.clip(cols, 0.0, float(max_col))
    row0 = np.floor(row).astype(int)
    col0 = np.floor(col).astype(int)
    row1 = np.minimum(row0 + 1, max_row)
    col1 = np.minimum(col0 + 1, max_col)
    row_frac = (row - row0)[:, None]
    col_frac = (col - col0)[None, :]
    top = (1.0 - col_frac) * integral[row0[:, None], col0[None, :]] + col_frac * integral[
        row0[:, None], col1[None, :]
    ]
    bottom = (1.0 - col_frac) * integral[row1[:, None], col0[None, :]] + col_frac * integral[
        row1[:, None], col1[None, :]
    ]
    return (1.0 - row_frac) * top + row_frac * bottom

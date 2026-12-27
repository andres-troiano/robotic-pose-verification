"""Pinhole camera and ordinary depth maps in millimetres."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    depth_unit_mm: float


@dataclass(frozen=True)
class DepthMap:
    depth_mm: np.ndarray
    missing_mask: np.ndarray

    @property
    def valid_mask(self) -> np.ndarray:
        return ~self.missing_mask


def load_camera_yaml(path: Path) -> CameraIntrinsics:
    values: dict[str, float] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = float(value.strip())
    return CameraIntrinsics(
        fx=values["fx"],
        fy=values["fy"],
        cx=values["cx"],
        cy=values["cy"],
        width=int(values["width"]),
        height=int(values["height"]),
        depth_unit_mm=values["depth_unit"],
    )


def load_depth_png(path: Path, intrinsics: CameraIntrinsics) -> DepthMap:
    image = Image.open(path)
    raw = np.array(image)
    if raw.ndim != 2:
        raise ValueError(f"depth image must be single-channel: {path}")
    if raw.shape != (intrinsics.height, intrinsics.width):
        raise ValueError(
            f"depth size {raw.shape} does not match calibration "
            f"{(intrinsics.height, intrinsics.width)}"
        )
    if raw.dtype not in (np.uint16, np.int32, np.uint32):
        raw = raw.astype(np.uint16)
    depth_mm = raw.astype(np.float64) * float(intrinsics.depth_unit_mm)
    missing = raw == 0
    depth_mm = np.where(missing, 0.0, depth_mm)
    return DepthMap(depth_mm=depth_mm, missing_mask=missing)


def project_camera_points(
    points_cam: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = points_cam[:, 2]
    valid = z > 1e-9
    u = np.full(points_cam.shape[0], np.nan, dtype=np.float64)
    v = np.full(points_cam.shape[0], np.nan, dtype=np.float64)
    u[valid] = intrinsics.fx * points_cam[valid, 0] / z[valid] + intrinsics.cx
    v[valid] = intrinsics.fy * points_cam[valid, 1] / z[valid] + intrinsics.cy
    return u, v, z

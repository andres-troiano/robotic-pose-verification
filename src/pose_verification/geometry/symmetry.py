"""Discrete rotational symmetry about a documented axis line."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import transform_points


@dataclass(frozen=True)
class AxisLine:
    point_mm: np.ndarray
    direction: np.ndarray


def rotation_about_axis(axis: AxisLine, angle_rad: float) -> np.ndarray:
    direction = np.asarray(axis.direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    x, y, z = direction
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    t = 1.0 - c
    rotation = np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )
    point = np.asarray(axis.point_mm, dtype=np.float64)
    translation = point - rotation @ point
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def sixfold_local_y(axis_point_mm: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    point = (
        np.zeros(3, dtype=np.float64)
        if axis_point_mm is None
        else np.asarray(axis_point_mm, dtype=np.float64)
    )
    axis = AxisLine(point_mm=point, direction=np.array([0.0, 1.0, 0.0]))
    return tuple(rotation_about_axis(axis, k * np.pi / 3.0) for k in range(6))


def nfold_about_axis(axis: AxisLine, order: int) -> tuple[np.ndarray, ...]:
    """Return ``order`` equally spaced rotations about an axis line."""

    if order < 1:
        raise ValueError("symmetry order must be positive")
    return tuple(rotation_about_axis(axis, 2.0 * np.pi * k / order) for k in range(order))


def max_axis_radius_mm(vertices_mm: np.ndarray, axis: AxisLine) -> float:
    direction = np.asarray(axis.direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    offsets = np.asarray(vertices_mm, dtype=np.float64) - np.asarray(axis.point_mm, dtype=np.float64)
    radial = offsets - np.outer(offsets @ direction, direction)
    return float(np.max(np.linalg.norm(radial, axis=1)))


def axial_sample_count(radius_mm: float, max_displacement_mm: float) -> int:
    """Smallest number of equally spaced angles bounding the chord to the nearest sample.

    The farthest angle from a sampled rotation is half a step, ``pi / n``. The
    chord of that rotation at ``radius_mm`` is ``2 r sin(pi / (2 n))``.
    """

    if not (radius_mm > 0.0 and max_displacement_mm > 0.0):
        raise ValueError("radius and displacement bound must be positive")
    if max_displacement_mm >= 2.0 * radius_mm:
        return 1
    half_angle = np.arcsin(max_displacement_mm / (2.0 * radius_mm))
    count = max(1, int(np.ceil(np.pi / (2.0 * half_angle))))
    while 2.0 * radius_mm * np.sin(np.pi / (2.0 * count)) > max_displacement_mm:
        count += 1
    return count


def nearest_vertex_residual_mm(mesh: TriangleMesh, transform: np.ndarray) -> float:
    moved = transform_points(transform, mesh.vertices_mm)
    deltas = moved[:, None, :] - mesh.vertices_mm[None, :, :]
    distances = np.linalg.norm(deltas, axis=2)
    return float(distances.min(axis=1).max())


def axis_alignment_report(mesh: TriangleMesh) -> dict[str, float]:
    """Measure whether a 60-degree turn maps CAD vertices onto the mesh."""

    bounds_min = mesh.vertices_mm.min(axis=0)
    bounds_max = mesh.vertices_mm.max(axis=0)
    center = 0.5 * (bounds_min + bounds_max)
    report = {
        "center_x_mm": float(center[0]),
        "center_y_mm": float(center[1]),
        "center_z_mm": float(center[2]),
    }
    for name, direction in (
        ("x", np.array([1.0, 0.0, 0.0])),
        ("y", np.array([0.0, 1.0, 0.0])),
        ("z", np.array([0.0, 0.0, 1.0])),
    ):
        transform = rotation_about_axis(
            AxisLine(point_mm=center, direction=direction),
            np.pi / 3.0,
        )
        report[f"sixfold_{name}_max_nn_mm"] = nearest_vertex_residual_mm(mesh, transform)
    origin_y = rotation_about_axis(
        AxisLine(point_mm=np.zeros(3), direction=np.array([0.0, 1.0, 0.0])),
        np.pi / 3.0,
    )
    report["sixfold_y_origin_max_nn_mm"] = nearest_vertex_residual_mm(mesh, origin_y)
    return report

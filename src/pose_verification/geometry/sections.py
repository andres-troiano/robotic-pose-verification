"""Interior plane sections and discrete-axis offset estimation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.conventions import (
    AXIS_DIRECTION,
    AXIS_INDEX,
    EXTENT_ATOL_MM,
    INTERIOR_PLANE_COUNT,
    ON_PLANE_ATOL_MM,
    PLANE_FRACTIONS,
    POINT_ATOL_MM,
)
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.surface import mesh_triangles
from pose_verification.geometry.symmetry import AxisLine


@dataclass(frozen=True)
class PlaneSegment:
    start_mm: np.ndarray
    end_mm: np.ndarray


@dataclass(frozen=True)
class SectionMidpoint:
    plane_index: int
    axial_coordinate_mm: float
    n_points: int
    midpoint_a_mm: float
    midpoint_b_mm: float
    extent_a_mm: float
    extent_b_mm: float
    usable: bool
    reason: str | None


@dataclass(frozen=True)
class AxisOffsetEstimate:
    axis: str
    direction: np.ndarray
    point_mm: np.ndarray
    usable_sections: int
    plane_count: int
    spread_a_mm: float
    spread_b_mm: float
    axial_trend_a_mm: float
    axial_trend_b_mm: float
    displacement_from_origin_mm: float
    residual_rms_a_mm: float
    residual_rms_b_mm: float
    sections: tuple[SectionMidpoint, ...]


def interior_plane_locations(mesh: TriangleMesh, axis: str) -> tuple[float, float, np.ndarray]:
    axis_index = AXIS_INDEX[axis]
    coords = mesh.vertices_mm[:, axis_index]
    lo = float(coords.min())
    hi = float(coords.max())
    span = hi - lo
    if not np.isfinite(span) or span <= EXTENT_ATOL_MM:
        raise ValueError(f"{axis} axial extent is degenerate")
    locations = lo + np.asarray(PLANE_FRACTIONS, dtype=np.float64) * span
    return lo, hi, locations


def plane_segments(
    mesh: TriangleMesh,
    axis: str,
    location_mm: float,
) -> tuple[PlaneSegment, ...]:
    """Intersect mesh triangles with an axis-aligned plane.

    Coplanar triangles contribute their three edges. A vertex on the plane is an
    intersection. A single isolated hit is ignored. Duplicate undirected
    segments are retained; later consumers merge endpoints within POINT_ATOL_MM.
    """

    axis_index = AXIS_INDEX[axis]
    triangles = mesh_triangles(mesh)
    segments: list[PlaneSegment] = []
    for triangle in triangles:
        hits = _triangle_plane_hits(triangle, axis_index, location_mm)
        unique = _unique_points(hits)
        if unique.shape[0] == 2:
            segments.append(PlaneSegment(unique[0], unique[1]))
        elif unique.shape[0] >= 3:
            for index in range(3):
                start = triangle[index]
                end = triangle[(index + 1) % 3]
                if (
                    abs(start[axis_index] - location_mm) <= ON_PLANE_ATOL_MM
                    and abs(end[axis_index] - location_mm) <= ON_PLANE_ATOL_MM
                ):
                    segments.append(PlaneSegment(start.copy(), end.copy()))
    return tuple(segments)


def section_points(segments: tuple[PlaneSegment, ...]) -> np.ndarray:
    if not segments:
        return np.zeros((0, 3), dtype=np.float64)
    points = np.vstack(
        [np.vstack([segment.start_mm, segment.end_mm]) for segment in segments]
    )
    return _unique_points(points)


def extrema_midpoint(points: np.ndarray, axis: str) -> tuple[float, float, float, float] | None:
    if points.shape[0] < 2:
        return None
    plane_axes = [index for index in range(3) if index != AXIS_INDEX[axis]]
    a = points[:, plane_axes[0]]
    b = points[:, plane_axes[1]]
    extent_a = float(a.max() - a.min())
    extent_b = float(b.max() - b.min())
    if extent_a <= EXTENT_ATOL_MM and extent_b <= EXTENT_ATOL_MM:
        return None
    midpoint_a = 0.5 * (float(a.min()) + float(a.max()))
    midpoint_b = 0.5 * (float(b.min()) + float(b.max()))
    return midpoint_a, midpoint_b, extent_a, extent_b


def estimate_axis_offset(mesh: TriangleMesh, axis: str) -> AxisOffsetEstimate:
    """Estimate the transverse axis location from 99 interior section midpoints."""

    if axis not in AXIS_INDEX:
        raise ValueError(f"unknown axis {axis}")
    _, _, locations = interior_plane_locations(mesh, axis)
    sections: list[SectionMidpoint] = []
    usable_a: list[float] = []
    usable_b: list[float] = []
    usable_z: list[float] = []
    for plane_index, location in enumerate(locations, start=1):
        points = section_points(plane_segments(mesh, axis, float(location)))
        midpoint = extrema_midpoint(points, axis)
        if midpoint is None:
            sections.append(
                SectionMidpoint(
                    plane_index=plane_index,
                    axial_coordinate_mm=float(location),
                    n_points=int(points.shape[0]),
                    midpoint_a_mm=float("nan"),
                    midpoint_b_mm=float("nan"),
                    extent_a_mm=float("nan"),
                    extent_b_mm=float("nan"),
                    usable=False,
                    reason="degenerate or empty section",
                )
            )
            continue
        midpoint_a, midpoint_b, extent_a, extent_b = midpoint
        sections.append(
            SectionMidpoint(
                plane_index=plane_index,
                axial_coordinate_mm=float(location),
                n_points=int(points.shape[0]),
                midpoint_a_mm=midpoint_a,
                midpoint_b_mm=midpoint_b,
                extent_a_mm=extent_a,
                extent_b_mm=extent_b,
                usable=True,
                reason=None,
            )
        )
        usable_a.append(midpoint_a)
        usable_b.append(midpoint_b)
        usable_z.append(float(location))
    if not usable_a:
        raise ValueError(f"no usable {axis} sections")
    centre_a = float(np.median(np.asarray(usable_a, dtype=np.float64)))
    centre_b = float(np.median(np.asarray(usable_b, dtype=np.float64)))
    point = np.zeros(3, dtype=np.float64)
    plane_axes = [index for index in range(3) if index != AXIS_INDEX[axis]]
    point[plane_axes[0]] = centre_a
    point[plane_axes[1]] = centre_b
    residual_a = np.asarray(usable_a, dtype=np.float64) - centre_a
    residual_b = np.asarray(usable_b, dtype=np.float64) - centre_b
    trend_a = _axial_trend(usable_z, usable_a)
    trend_b = _axial_trend(usable_z, usable_b)
    return AxisOffsetEstimate(
        axis=axis,
        direction=np.asarray(AXIS_DIRECTION[axis], dtype=np.float64),
        point_mm=point,
        usable_sections=len(usable_a),
        plane_count=INTERIOR_PLANE_COUNT,
        spread_a_mm=float(np.max(usable_a) - np.min(usable_a)),
        spread_b_mm=float(np.max(usable_b) - np.min(usable_b)),
        axial_trend_a_mm=trend_a,
        axial_trend_b_mm=trend_b,
        displacement_from_origin_mm=float(np.linalg.norm(point)),
        residual_rms_a_mm=float(np.sqrt(np.mean(residual_a * residual_a))),
        residual_rms_b_mm=float(np.sqrt(np.mean(residual_b * residual_b))),
        sections=tuple(sections),
    )


def axis_line_from_offset(estimate: AxisOffsetEstimate) -> AxisLine:
    return AxisLine(point_mm=estimate.point_mm.copy(), direction=estimate.direction.copy())


def _triangle_plane_hits(
    triangle: np.ndarray,
    axis_index: int,
    location_mm: float,
) -> list[np.ndarray]:
    hits: list[np.ndarray] = []
    for start, end in ((0, 1), (1, 2), (2, 0)):
        a = triangle[start]
        b = triangle[end]
        da = float(a[axis_index] - location_mm)
        db = float(b[axis_index] - location_mm)
        if abs(da) <= ON_PLANE_ATOL_MM:
            hits.append(a.copy())
        if abs(db) <= ON_PLANE_ATOL_MM:
            hits.append(b.copy())
        if da * db < 0.0:
            t = da / (da - db)
            hits.append(a + t * (b - a))
    return hits


def _unique_points(points: list[np.ndarray] | np.ndarray) -> np.ndarray:
    if isinstance(points, list):
        if not points:
            return np.zeros((0, 3), dtype=np.float64)
        array = np.asarray(points, dtype=np.float64)
    else:
        array = np.asarray(points, dtype=np.float64)
        if array.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
    kept: list[np.ndarray] = []
    for point in array:
        if not any(np.linalg.norm(point - other) <= POINT_ATOL_MM for other in kept):
            kept.append(point)
    return np.asarray(kept, dtype=np.float64)


def _axial_trend(axial: list[float], values: list[float]) -> float:
    z = np.asarray(axial, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if z.size < 2 or float(z.max() - z.min()) <= EXTENT_ATOL_MM:
        return 0.0
    slope = float(np.polyfit(z, y, 1)[0])
    return slope * float(z.max() - z.min())

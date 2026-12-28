"""Closed planar contours extracted from mesh-plane intersections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.conventions import (
    AREA_ATOL_MM2,
    AXIS_INDEX,
    MIN_CONTOUR_VERTICES,
    POINT_ATOL_MM,
    SHAFT_ARC_SAMPLES,
)
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.sections import PlaneSegment, plane_segments


@dataclass(frozen=True)
class ClosedContour:
    vertices_mm: np.ndarray
    area_mm2: float
    perimeter_mm: float


def closed_contours(
    mesh: TriangleMesh,
    axis: str,
    location_mm: float,
) -> tuple[ClosedContour, ...]:
    segments = plane_segments(mesh, axis, location_mm)
    cycles = _chain_cycles(segments)
    contours: list[ClosedContour] = []
    plane_axes = [index for index in range(3) if index != AXIS_INDEX[axis]]
    for cycle in cycles:
        if cycle.shape[0] < MIN_CONTOUR_VERTICES:
            continue
        xy = cycle[:, plane_axes]
        area = _signed_area(xy)
        if abs(area) <= AREA_ATOL_MM2:
            continue
        perimeter = _perimeter(cycle)
        if perimeter <= POINT_ATOL_MM:
            continue
        contours.append(
            ClosedContour(
                vertices_mm=cycle,
                area_mm2=float(abs(area)),
                perimeter_mm=float(perimeter),
            )
        )
    contours.sort(key=lambda item: (-item.area_mm2, item.perimeter_mm))
    return tuple(contours)


def largest_exterior_contour(
    mesh: TriangleMesh,
    axis: str,
    location_mm: float,
) -> ClosedContour | None:
    contours = closed_contours(mesh, axis, location_mm)
    if not contours:
        return None
    return contours[0]


def sample_contour_equal_arc_length(
    contour: ClosedContour,
    count: int = SHAFT_ARC_SAMPLES,
) -> np.ndarray:
    vertices = np.asarray(contour.vertices_mm, dtype=np.float64)
    if vertices.shape[0] < 2:
        raise ValueError("contour is too small to sample")
    closed = np.vstack([vertices, vertices[0]])
    edges = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(edges.sum())
    if total <= POINT_ATOL_MM:
        raise ValueError("contour perimeter is degenerate")
    cumulative = np.concatenate([[0.0], np.cumsum(edges)])
    targets = (np.arange(count, dtype=np.float64) + 0.0) * (total / count)
    samples = np.empty((count, 3), dtype=np.float64)
    edge_index = 0
    for sample_index, target in enumerate(targets):
        while edge_index + 1 < cumulative.size - 1 and cumulative[edge_index + 1] < target:
            edge_index += 1
        start = closed[edge_index]
        end = closed[edge_index + 1]
        length = edges[edge_index]
        t = 0.0 if length <= POINT_ATOL_MM else (target - cumulative[edge_index]) / length
        samples[sample_index] = start + t * (end - start)
    return samples


def _chain_cycles(segments: tuple[PlaneSegment, ...]) -> list[np.ndarray]:
    unused = []
    for segment in segments:
        if np.linalg.norm(segment.start_mm - segment.end_mm) <= POINT_ATOL_MM:
            continue
        unused.append((segment.start_mm.copy(), segment.end_mm.copy()))
    cycles: list[np.ndarray] = []
    while unused:
        start, end = unused.pop()
        chain = [start, end]
        changed = True
        while changed:
            changed = False
            for index, (a, b) in enumerate(unused):
                if np.linalg.norm(chain[-1] - a) <= POINT_ATOL_MM:
                    chain.append(b)
                    unused.pop(index)
                    changed = True
                    break
                if np.linalg.norm(chain[-1] - b) <= POINT_ATOL_MM:
                    chain.append(a)
                    unused.pop(index)
                    changed = True
                    break
                if np.linalg.norm(chain[0] - a) <= POINT_ATOL_MM:
                    chain.insert(0, b)
                    unused.pop(index)
                    changed = True
                    break
                if np.linalg.norm(chain[0] - b) <= POINT_ATOL_MM:
                    chain.insert(0, a)
                    unused.pop(index)
                    changed = True
                    break
        if np.linalg.norm(chain[0] - chain[-1]) <= POINT_ATOL_MM and len(chain) >= 4:
            vertices = np.asarray(chain[:-1], dtype=np.float64)
            cycles.append(vertices)
    return cycles


def _signed_area(xy: np.ndarray) -> float:
    x = xy[:, 0]
    y = xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _perimeter(vertices: np.ndarray) -> float:
    closed = np.vstack([vertices, vertices[0]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())

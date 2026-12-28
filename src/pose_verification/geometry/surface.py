"""Point-to-triangle distances and planar cross-section centres."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.symmetry import AxisLine, rotation_about_axis
from pose_verification.geometry.transforms import transform_points


SAMPLE_COUNT = 512


@dataclass(frozen=True)
class DistanceSummary:
    sample_count: int
    median_mm: float
    p95_mm: float
    sampled_max_mm: float


@dataclass(frozen=True)
class SectionCentre:
    axis_coordinate_mm: float
    n_points: int
    centre_a_mm: float
    centre_b_mm: float


def mesh_triangles(mesh: TriangleMesh) -> np.ndarray:
    return mesh.vertices_mm[mesh.faces]


def deterministic_vertex_sample(mesh: TriangleMesh, count: int = SAMPLE_COUNT) -> np.ndarray:
    n_vertices = mesh.n_vertices
    if n_vertices <= count:
        return mesh.vertices_mm.copy()
    indices = np.linspace(0, n_vertices - 1, count, dtype=np.int32)
    return mesh.vertices_mm[np.unique(indices)]


def closest_points_on_triangle(points: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    """Closest points on one triangle for an array of queries. After Ericson."""

    a = triangle[0]
    b = triangle[1]
    c = triangle[2]
    ab = b - a
    ac = c - a
    ap = points - a
    d1 = ap @ ab
    d2 = ap @ ac
    bp = points - b
    d3 = bp @ ab
    d4 = bp @ ac
    cp = points - c
    d5 = cp @ ab
    d6 = cp @ ac

    closest = np.empty_like(points)
    assigned = np.zeros(points.shape[0], dtype=bool)

    mask = (d1 <= 0.0) & (d2 <= 0.0)
    closest[mask] = a
    assigned |= mask

    mask = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[mask] = b
    assigned |= mask

    mask = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[mask] = c
    assigned |= mask

    vc = d1 * d4 - d3 * d2
    mask = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom = d1 - d3
    t = np.divide(d1, denom, out=np.zeros_like(d1), where=denom != 0.0)
    closest[mask] = a + t[mask, None] * ab
    assigned |= mask

    vb = d5 * d2 - d1 * d6
    mask = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom = d2 - d6
    t = np.divide(d2, denom, out=np.zeros_like(d2), where=denom != 0.0)
    closest[mask] = a + t[mask, None] * ac
    assigned |= mask

    va = d3 * d6 - d5 * d4
    mask = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom = (d4 - d3) + (d5 - d6)
    t = np.divide(d4 - d3, denom, out=np.zeros_like(d1), where=denom != 0.0)
    closest[mask] = b + t[mask, None] * (c - b)
    assigned |= mask

    mask = ~assigned
    denom = va + vb + vc
    v = np.divide(vb, denom, out=np.zeros_like(d1), where=denom != 0.0)
    w = np.divide(vc, denom, out=np.zeros_like(d1), where=denom != 0.0)
    closest[mask] = a + v[mask, None] * ab + w[mask, None] * ac
    return closest


def point_to_mesh_distances_mm(points: np.ndarray, mesh: TriangleMesh) -> np.ndarray:
    triangles = mesh_triangles(mesh)
    best = np.full(points.shape[0], np.inf, dtype=np.float64)
    for triangle in triangles:
        closest = closest_points_on_triangle(points, triangle)
        distance = np.linalg.norm(points - closest, axis=1)
        best = np.minimum(best, distance)
    return best


def batched_point_to_mesh_distances_mm(
    points: np.ndarray,
    mesh: TriangleMesh,
    *,
    triangle_batch: int = 64,
) -> np.ndarray:
    """Same point-to-triangle distances as the reference loop, evaluated in batches."""

    queries = np.asarray(points, dtype=np.float64)
    triangles = mesh_triangles(mesh)
    best = np.full(queries.shape[0], np.inf, dtype=np.float64)
    for start in range(0, triangles.shape[0], triangle_batch):
        block = triangles[start : start + triangle_batch]
        closest = _closest_points_on_triangles(queries, block)
        delta = queries[:, None, :] - closest
        distance = np.linalg.norm(delta, axis=2)
        best = np.minimum(best, distance.min(axis=1))
    return best


def _closest_points_on_triangles(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a = triangles[None, :, 0, :]
    b = triangles[None, :, 1, :]
    c = triangles[None, :, 2, :]
    p = points[:, None, :]
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ap * ab, axis=2)
    d2 = np.sum(ap * ac, axis=2)
    bp = p - b
    d3 = np.sum(bp * ab, axis=2)
    d4 = np.sum(bp * ac, axis=2)
    cp = p - c
    d5 = np.sum(cp * ab, axis=2)
    d6 = np.sum(cp * ac, axis=2)

    closest = np.empty((points.shape[0], triangles.shape[0], 3), dtype=np.float64)
    assigned = np.zeros((points.shape[0], triangles.shape[0]), dtype=bool)

    mask = (d1 <= 0.0) & (d2 <= 0.0)
    closest[mask] = np.broadcast_to(a, closest.shape)[mask]
    assigned |= mask

    mask = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    closest[mask] = np.broadcast_to(b, closest.shape)[mask]
    assigned |= mask

    mask = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    closest[mask] = np.broadcast_to(c, closest.shape)[mask]
    assigned |= mask

    vc = d1 * d4 - d3 * d2
    mask = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    denom = d1 - d3
    t = np.divide(d1, denom, out=np.zeros_like(d1), where=denom != 0.0)
    edge = a + t[:, :, None] * ab
    closest[mask] = edge[mask]
    assigned |= mask

    vb = d5 * d2 - d1 * d6
    mask = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    denom = d2 - d6
    t = np.divide(d2, denom, out=np.zeros_like(d2), where=denom != 0.0)
    edge = a + t[:, :, None] * ac
    closest[mask] = edge[mask]
    assigned |= mask

    va = d3 * d6 - d5 * d4
    mask = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    denom = (d4 - d3) + (d5 - d6)
    t = np.divide(d4 - d3, denom, out=np.zeros_like(d1), where=denom != 0.0)
    edge = b + t[:, :, None] * (c - b)
    closest[mask] = edge[mask]
    assigned |= mask

    mask = ~assigned
    denom = va + vb + vc
    v = np.divide(vb, denom, out=np.zeros_like(d1), where=denom != 0.0)
    w = np.divide(vc, denom, out=np.zeros_like(d1), where=denom != 0.0)
    face = a + v[:, :, None] * ab + w[:, :, None] * ac
    closest[mask] = face[mask]
    return closest


def summarize_distances(distances_mm: np.ndarray) -> DistanceSummary:
    return DistanceSummary(
        sample_count=int(distances_mm.size),
        median_mm=float(np.median(distances_mm)),
        p95_mm=float(np.percentile(distances_mm, 95)),
        sampled_max_mm=float(np.max(distances_mm)),
    )


def section_centres(
    mesh: TriangleMesh,
    *,
    axis: str = "y",
    n_sections: int = 5,
) -> list[SectionCentre]:
    axis_index = {"x": 0, "y": 1, "z": 2}[axis]
    plane_axes = [index for index in range(3) if index != axis_index]
    coords = mesh.vertices_mm[:, axis_index]
    lo = float(coords.min())
    hi = float(coords.max())
    span = hi - lo
    locations = np.linspace(lo + 0.15 * span, hi - 0.15 * span, n_sections)
    triangles = mesh_triangles(mesh)
    centres: list[SectionCentre] = []
    for location in locations:
        points = _plane_intersections(triangles, axis_index, float(location))
        if points.shape[0] == 0:
            centres.append(
                SectionCentre(float(location), 0, float("nan"), float("nan"))
            )
            continue
        unique = np.unique(np.round(points, decimals=6), axis=0)
        centre = unique.mean(axis=0)
        centres.append(
            SectionCentre(
                axis_coordinate_mm=float(location),
                n_points=int(unique.shape[0]),
                centre_a_mm=float(centre[plane_axes[0]]),
                centre_b_mm=float(centre[plane_axes[1]]),
            )
        )
    return centres


def rotational_surface_report(
    mesh: TriangleMesh,
    axis: AxisLine,
    *,
    angle_rad: float = np.pi / 3.0,
    sample_count: int = SAMPLE_COUNT,
) -> dict[str, object]:
    transform = rotation_about_axis(axis, angle_rad)
    sample = deterministic_vertex_sample(mesh, sample_count)
    moved = transform_points(transform, sample)
    forward = point_to_mesh_distances_mm(moved, mesh)
    inverse = rotation_about_axis(axis, -angle_rad)
    restored = transform_points(inverse, sample)
    backward = point_to_mesh_distances_mm(restored, mesh)
    sections = section_centres(mesh, axis="y")
    offsets = [
        float(np.hypot(section.centre_a_mm, section.centre_b_mm))
        for section in sections
        if section.n_points
    ]
    return {
        "axis_point_mm": [float(value) for value in np.asarray(axis.point_mm)],
        "axis_direction": [float(value) for value in np.asarray(axis.direction)],
        "angle_deg": float(np.degrees(angle_rad)),
        "sample": "deterministic vertex subset",
        "sample_count": int(sample.shape[0]),
        "forward": summarize_distances(forward).__dict__,
        "backward": summarize_distances(backward).__dict__,
        "section_centres": [section.__dict__ for section in sections],
        "section_offset_median_mm": float(np.median(offsets)) if offsets else None,
        "section_offset_max_mm": float(np.max(offsets)) if offsets else None,
        "note": (
            "Sampled maxima are not exact surface bounds. "
            "Nearest-vertex residuals can be nonzero on a tessellated mesh "
            "even when the continuous surface is symmetric."
        ),
    }


def _plane_intersections(
    triangles: np.ndarray,
    axis_index: int,
    location: float,
) -> np.ndarray:
    points: list[np.ndarray] = []
    for triangle in triangles:
        hits = []
        for start, end in ((0, 1), (1, 2), (2, 0)):
            a = triangle[start]
            b = triangle[end]
            da = a[axis_index] - location
            db = b[axis_index] - location
            if da == 0.0:
                hits.append(a)
            elif da * db < 0.0:
                t = da / (da - db)
                hits.append(a + t * (b - a))
        if hits:
            points.extend(hits)
    if not points:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(points, dtype=np.float64)

"""Deterministic area-uniform surface sampling."""

from __future__ import annotations

import numpy as np

from pose_verification.geometry.conventions import SURFACE_SAMPLE_COUNT
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.surface import mesh_triangles


def triangle_areas_mm2(mesh: TriangleMesh) -> np.ndarray:
    triangles = mesh_triangles(mesh)
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return 0.5 * np.linalg.norm(cross, axis=1)


def area_uniform_sample(
    mesh: TriangleMesh,
    *,
    count: int = SURFACE_SAMPLE_COUNT,
    seed: int,
) -> np.ndarray:
    """Sample ``count`` points uniformly by triangle area with a fixed PCG64 seed."""

    if count < 1:
        raise ValueError("sample count must be positive")
    triangles = mesh_triangles(mesh)
    areas = triangle_areas_mm2(mesh)
    positive = areas > 0.0
    if not np.any(positive):
        raise ValueError("mesh has no positive-area triangles")
    triangles = triangles[positive]
    areas = areas[positive]
    probabilities = areas / float(areas.sum())
    rng = np.random.Generator(np.random.PCG64(seed))
    chosen = rng.choice(triangles.shape[0], size=count, replace=True, p=probabilities)
    uv = rng.random((count, 2), dtype=np.float64)
    folded = uv[:, 0] + uv[:, 1] > 1.0
    uv[folded] = 1.0 - uv[folded]
    selected = triangles[chosen]
    points = (
        selected[:, 0]
        + uv[:, 0, None] * (selected[:, 1] - selected[:, 0])
        + uv[:, 1, None] * (selected[:, 2] - selected[:, 0])
    )
    return np.asarray(points, dtype=np.float64)

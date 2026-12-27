"""Maximum corresponding-vertex displacement against annotated placements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import transform_points


@dataclass(frozen=True)
class DisplacementMatch:
    error_mm: float
    instance_index0: int
    symmetry_index0: int
    tied: bool


def maximum_displacement_mm(
    vertices_mm: np.ndarray,
    candidate_object_to_world: np.ndarray,
    reference_object_to_world: np.ndarray,
    symmetry: np.ndarray,
) -> float:
    candidate_pts = transform_points(candidate_object_to_world, vertices_mm)
    reference_pts = transform_points(
        reference_object_to_world @ symmetry,
        vertices_mm,
    )
    return float(np.max(np.linalg.norm(candidate_pts - reference_pts, axis=1)))


def match_candidate(
    mesh: TriangleMesh,
    candidate_object_to_world: np.ndarray,
    references_object_to_world: list[np.ndarray],
    symmetries: tuple[np.ndarray, ...],
    *,
    tie_atol_mm: float = 1e-9,
) -> DisplacementMatch:
    best_error = float("inf")
    best_instance = -1
    best_symmetry = -1
    ties = 0
    for instance_index, reference in enumerate(references_object_to_world):
        for symmetry_index, symmetry in enumerate(symmetries):
            error = maximum_displacement_mm(
                mesh.vertices_mm,
                candidate_object_to_world,
                reference,
                symmetry,
            )
            if error + tie_atol_mm < best_error:
                best_error = error
                best_instance = instance_index
                best_symmetry = symmetry_index
                ties = 1
            elif abs(error - best_error) <= tie_atol_mm:
                ties += 1
    return DisplacementMatch(
        error_mm=best_error,
        instance_index0=best_instance,
        symmetry_index0=best_symmetry,
        tied=ties > 1,
    )


def identity_symmetry() -> tuple[np.ndarray, ...]:
    return (np.eye(4, dtype=np.float64),)

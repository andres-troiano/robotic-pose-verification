"""Rigid-transform checks and frame changes for column vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOMOGENEOUS_ATOL = 1e-6
ORTHOGONAL_ATOL = 1e-5
DETERMINANT_ATOL = 1e-5


@dataclass(frozen=True)
class TransformCheck:
    valid: bool
    finite: bool
    homogeneous: bool
    orthogonal: bool
    determinant: float
    reasons: tuple[str, ...]


def as_matrix(values: object) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64).reshape(4, 4)
    return matrix


def check_rigid_transform(matrix: np.ndarray) -> TransformCheck:
    reasons: list[str] = []
    finite = bool(np.isfinite(matrix).all())
    if not finite:
        reasons.append("nonfinite")
    homogeneous = bool(np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=HOMOGENEOUS_ATOL))
    if not homogeneous:
        reasons.append("homogeneous_row")
    rotation = matrix[:3, :3]
    orthogonal = bool(
        np.allclose(rotation.T @ rotation, np.eye(3), atol=ORTHOGONAL_ATOL)
    )
    if not orthogonal:
        reasons.append("orthogonality")
    determinant = float(np.linalg.det(rotation)) if finite else float("nan")
    proper = bool(np.isfinite(determinant) and abs(determinant - 1.0) <= DETERMINANT_ATOL)
    if finite and determinant < 0.0:
        reasons.append("reflection")
    elif not proper:
        reasons.append("determinant")
    return TransformCheck(
        valid=not reasons,
        finite=finite,
        homogeneous=homogeneous,
        orthogonal=orthogonal,
        determinant=determinant,
        reasons=tuple(reasons),
    )


def invert_rigid(matrix: np.ndarray) -> np.ndarray:
    check = check_rigid_transform(matrix)
    if not check.valid:
        raise ValueError(f"cannot invert invalid transform: {check.reasons}")
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def compose(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return left @ right


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float64)
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    homogeneous = np.concatenate([xyz, ones], axis=1)
    transformed = (matrix @ homogeneous.T).T
    return transformed[:, :3]


def object_to_camera(
    camera_pose_world: np.ndarray,
    object_pose_world: np.ndarray,
) -> np.ndarray:
    """Map object points into the camera using inverse(camera pose) @ object placement."""

    return invert_rigid(camera_pose_world) @ object_pose_world

"""Rigid-transform checks and frame changes for column vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOMOGENEOUS_ATOL = 1e-6
ORTHOGONAL_ATOL = 1e-5
DETERMINANT_ATOL = 1e-5
# numpy.allclose defaults include rtol=1e-5 in addition to the atol above.
ALLCLOSE_DEFAULT_RTOL = 1e-5


@dataclass(frozen=True)
class TransformCheck:
    valid: bool
    finite: bool
    homogeneous: bool
    orthogonal: bool
    determinant: float
    reasons: tuple[str, ...]
    unit_determinant_flag: bool = False


@dataclass(frozen=True)
class RotationDiagnostics:
    determinant: float
    max_abs_entry: float
    max_abs_gram_rt_r: float
    max_abs_gram_r_rt: float
    frobenius_gram_rt_r: float
    spectral_gram_rt_r: float
    singular_values: tuple[float, float, float]
    homogeneous_row_residual: float
    finite: bool


def as_matrix(values: object) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64).reshape(4, 4)
    return matrix


def inspect_rotation_block(matrix: np.ndarray) -> RotationDiagnostics:
    """Describe a 3x3 linear block in float64 without applying a validity policy."""

    finite = bool(np.isfinite(matrix).all())
    rotation = np.asarray(matrix[:3, :3], dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    if not finite:
        nan = float("nan")
        return RotationDiagnostics(
            determinant=nan,
            max_abs_entry=nan,
            max_abs_gram_rt_r=nan,
            max_abs_gram_r_rt=nan,
            frobenius_gram_rt_r=nan,
            spectral_gram_rt_r=nan,
            singular_values=(nan, nan, nan),
            homogeneous_row_residual=nan,
            finite=False,
        )
    gram_rt_r = rotation.T @ rotation - identity
    gram_r_rt = rotation @ rotation.T - identity
    singular = tuple(float(value) for value in np.linalg.svd(rotation, compute_uv=False))
    return RotationDiagnostics(
        determinant=float(np.linalg.det(rotation)),
        max_abs_entry=float(np.max(np.abs(rotation))),
        max_abs_gram_rt_r=float(np.max(np.abs(gram_rt_r))),
        max_abs_gram_r_rt=float(np.max(np.abs(gram_r_rt))),
        frobenius_gram_rt_r=float(np.linalg.norm(gram_rt_r, ord="fro")),
        spectral_gram_rt_r=float(np.linalg.norm(gram_rt_r, ord=2)),
        singular_values=singular,  # type: ignore[arg-type]
        homogeneous_row_residual=float(
            np.max(np.abs(matrix[3] - np.array((0.0, 0.0, 0.0, 1.0))))
        ),
        finite=True,
    )


def nearest_proper_rotation(rotation: np.ndarray) -> np.ndarray:
    """Return the Frobenius-nearest rotation with positive determinant."""

    left, _singular, right_t = np.linalg.svd(np.asarray(rotation, dtype=np.float64))
    nearest = left @ right_t
    if np.linalg.det(nearest) < 0.0:
        left = left.copy()
        left[:, -1] *= -1.0
        nearest = left @ right_t
    return nearest


def vertex_rotation_displacement_mm(
    source_rotation: np.ndarray,
    target_rotation: np.ndarray,
    vertices_mm: np.ndarray,
) -> float:
    delta = np.asarray(source_rotation, dtype=np.float64) - np.asarray(
        target_rotation, dtype=np.float64
    )
    moved = np.asarray(vertices_mm, dtype=np.float64) @ delta.T
    return float(np.max(np.linalg.norm(moved, axis=1)))


def singular_value_displacement_bound_mm(
    rotation: np.ndarray,
    vertices_mm: np.ndarray,
) -> float:
    singular = np.linalg.svd(np.asarray(rotation, dtype=np.float64), compute_uv=False)
    radius = float(np.max(np.linalg.norm(np.asarray(vertices_mm, dtype=np.float64), axis=1)))
    return float(np.max(np.abs(singular - 1.0)) * radius)


def check_rigid_transform(matrix: np.ndarray) -> TransformCheck:
    """Strict historical check: allclose orthogonality and unit determinant."""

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
        unit_determinant_flag=bool(
            finite and np.isfinite(determinant) and abs(determinant - 1.0) > DETERMINANT_ATOL
        ),
    )


def check_oriented_transform(matrix: np.ndarray) -> TransformCheck:
    """Admit a positive-determinant block with a small Gram residual.

    Orthogonality uses max |R.T @ R - I| with no relative tolerance. A
    determinant away from 1 is recorded as a diagnostic flag and is not, by
    itself, an exclusion. Reflections are rejected. The matrix is not projected
    onto SO(3).
    """

    reasons: list[str] = []
    finite = bool(np.isfinite(matrix).all())
    if not finite:
        reasons.append("nonfinite")
    homogeneous = bool(np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=HOMOGENEOUS_ATOL))
    if not homogeneous:
        reasons.append("homogeneous_row")
    diagnostics = inspect_rotation_block(matrix)
    orthogonal = bool(
        finite and diagnostics.max_abs_gram_rt_r <= ORTHOGONAL_ATOL
    )
    if not orthogonal:
        reasons.append("orthogonality")
    determinant = diagnostics.determinant
    if finite and determinant < 0.0:
        reasons.append("reflection")
    elif finite and not (np.isfinite(determinant) and determinant > 0.0):
        reasons.append("nonpositive_determinant")
    return TransformCheck(
        valid=not reasons,
        finite=finite,
        homogeneous=homogeneous,
        orthogonal=orthogonal,
        determinant=determinant,
        reasons=tuple(reasons),
        unit_determinant_flag=bool(
            finite and np.isfinite(determinant) and abs(determinant - 1.0) > DETERMINANT_ATOL
        ),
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

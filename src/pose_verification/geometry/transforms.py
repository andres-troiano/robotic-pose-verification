"""Rigid-transform checks and frame changes for column vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOMOGENEOUS_ATOL = 1e-6
ORTHOGONAL_ATOL = 1e-5
DETERMINANT_ATOL = 1e-5
# numpy.allclose defaults include rtol=1e-5 in addition to the atol above.
ALLCLOSE_DEFAULT_RTOL = 1e-5
GRAM_RTOL = 0.0
PPF_POLICY_ORIENTED = "oriented"
PPF_POLICY_STRICT = "strict"
PPF_POLICIES = (PPF_POLICY_ORIENTED, PPF_POLICY_STRICT)
CAMERA_POLICY_STRICT = "strict"
CAMERA_POLICY_GRAM = "gram"
CAMERA_POLICIES = (CAMERA_POLICY_STRICT, CAMERA_POLICY_GRAM)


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
    array = np.asarray(values, dtype=np.float64)
    if array.size != 16:
        raise ValueError(
            f"transform must contain 16 values, got shape {tuple(array.shape)}"
        )
    return array.reshape(4, 4)


def require_transform_matrix(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (4, 4):
        raise ValueError(f"transform must have shape (4, 4), got {array.shape}")
    return array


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

    matrix = require_transform_matrix(matrix)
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

    matrix = require_transform_matrix(matrix)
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


def check_ppf_transform(
    matrix: np.ndarray,
    policy: str = PPF_POLICY_ORIENTED,
) -> TransformCheck:
    """Validate one source PPF block under the named admission policy."""

    if policy == PPF_POLICY_ORIENTED:
        return check_oriented_transform(matrix)
    if policy == PPF_POLICY_STRICT:
        return check_rigid_transform(matrix)
    raise ValueError(f"unknown PPF policy: {policy}")


def ppf_policy_record(policy: str) -> dict[str, object]:
    """Describe the recorded PPF predicate, including homogeneous-row tolerances."""

    if policy not in PPF_POLICIES:
        raise ValueError(f"unknown PPF policy: {policy}")
    shared = {
        "precision": "float64",
        "shape": "(4, 4)",
        "finite": "all entries finite",
        "homogeneous_atol": HOMOGENEOUS_ATOL,
        "homogeneous_rtol": ALLCLOSE_DEFAULT_RTOL,
        "homogeneous": (
            "numpy.allclose(row, (0, 0, 0, 1), atol=1e-6) with default rtol=1e-5"
        ),
        "projection": "none",
        "repair": "none",
    }
    if policy == PPF_POLICY_STRICT:
        return {
            "name": PPF_POLICY_STRICT,
            **shared,
            "orthogonality": (
                "numpy.allclose(R.T @ R, I, atol=1e-5) with default rtol=1e-5"
            ),
            "orthogonal_atol": ORTHOGONAL_ATOL,
            "orthogonal_rtol": ALLCLOSE_DEFAULT_RTOL,
            "determinant": "abs(det(R) - 1) <= 1e-5",
            "determinant_atol": DETERMINANT_ATOL,
            "unit_determinant_flag": "abs(det(R) - 1) > 1e-5",
        }
    return {
        "name": PPF_POLICY_ORIENTED,
        **shared,
        "orthogonality": "max(abs(R.T @ R - I)) <= 1e-5 with rtol=0",
        "orthogonal_atol": ORTHOGONAL_ATOL,
        "orthogonal_rtol": GRAM_RTOL,
        "determinant": "det(R) > 0",
        "unit_determinant_flag": "abs(det(R) - 1) > 1e-5 is diagnostic only",
    }


def check_camera_transform(
    matrix: np.ndarray,
    policy: str = CAMERA_POLICY_STRICT,
) -> TransformCheck:
    """Validate one camera pose under the named camera policy."""

    if policy == CAMERA_POLICY_STRICT:
        return check_rigid_transform(matrix)
    if policy == CAMERA_POLICY_GRAM:
        return check_oriented_transform(matrix)
    raise ValueError(f"unknown camera policy: {policy}")


def camera_policy_record(policy: str) -> dict[str, object]:
    """Describe the recorded camera predicate."""

    if policy not in CAMERA_POLICIES:
        raise ValueError(f"unknown camera policy: {policy}")
    if policy == CAMERA_POLICY_STRICT:
        record = ppf_policy_record(PPF_POLICY_STRICT)
        record["name"] = CAMERA_POLICY_STRICT
        record["inverse"] = "transpose after the strict camera check"
        return record
    record = ppf_policy_record(PPF_POLICY_ORIENTED)
    record["name"] = CAMERA_POLICY_GRAM
    record["inverse"] = "transpose after the Gram camera check"
    return record


def camera_policy_name(recorded: object, *, default: str | None = None) -> str:
    """Read a camera policy name from a string or recorded policy object."""

    if recorded is None:
        if default is None:
            raise ValueError("camera_policy is required")
        recorded = default
    if isinstance(recorded, dict):
        recorded = recorded.get("name")
    if recorded not in CAMERA_POLICIES:
        raise ValueError(f"unknown camera policy: {recorded}")
    return str(recorded)


def require_compatible_camera_policy(
    recorded: object,
    requested: str | None,
    *,
    default: str | None = None,
) -> str:
    """Return the named policy and refuse a silent fallback or mismatch."""

    name = camera_policy_name(recorded, default=default)
    if requested is None:
        return name
    if requested not in CAMERA_POLICIES:
        raise ValueError(f"unknown camera policy: {requested}")
    if requested != name:
        raise ValueError(
            f"camera policy {requested!r} does not match the recorded policy {name!r}"
        )
    return name


def _transpose_rigid_inverse(matrix: np.ndarray) -> np.ndarray:
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def invert_rigid(matrix: np.ndarray) -> np.ndarray:
    matrix = require_transform_matrix(matrix)
    check = check_rigid_transform(matrix)
    if not check.valid:
        raise ValueError(f"cannot invert invalid transform: {check.reasons}")
    return _transpose_rigid_inverse(matrix)


def invert_camera_pose(
    matrix: np.ndarray,
    policy: str = CAMERA_POLICY_STRICT,
) -> np.ndarray:
    """Invert a camera pose with the historical transpose arithmetic.

    The inverse validator for generic rigid transforms remains `invert_rigid`.
    Camera inversion uses the same transpose formula after the named camera
    check. SVD projection is not applied.
    """

    matrix = require_transform_matrix(matrix)
    check = check_camera_transform(matrix, policy)
    if not check.valid:
        raise ValueError(f"cannot invert invalid camera transform: {check.reasons}")
    return _transpose_rigid_inverse(matrix)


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
    camera_policy: str = CAMERA_POLICY_STRICT,
) -> np.ndarray:
    """Map object points into the camera using inverse(camera pose) @ object placement."""

    return invert_camera_pose(camera_pose_world, camera_policy) @ object_pose_world

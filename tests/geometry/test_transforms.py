import numpy as np
import pytest

from pose_verification.geometry.transforms import (
    as_matrix,
    check_oriented_transform,
    check_ppf_transform,
    check_rigid_transform,
    inspect_rotation_block,
    invert_rigid,
    object_to_camera,
    transform_points,
)


def test_object_to_camera_uses_inverse_camera_pose() -> None:
    camera = np.eye(4)
    camera[:3, 3] = (0.0, 0.0, 10.0)
    obj = np.eye(4)
    obj[:3, 3] = (1.0, 2.0, 30.0)
    mapped = object_to_camera(camera, obj)
    point = transform_points(mapped, np.array([[0.0, 0.0, 0.0]]))
    assert point[0] == pytest.approx((1.0, 2.0, 20.0))


def test_units_are_preserved_in_translation() -> None:
    pose = np.eye(4)
    pose[:3, 3] = (24.5, 0.0, 0.0)
    moved = transform_points(pose, np.array([[0.0, 0.0, 0.0]]))
    assert moved[0, 0] == pytest.approx(24.5)


def test_reflection_is_rejected() -> None:
    matrix = np.eye(4)
    matrix[0, 0] = -1.0
    check = check_rigid_transform(matrix)
    assert check.valid is False
    assert "reflection" in check.reasons
    with pytest.raises(ValueError, match="invalid transform"):
        invert_rigid(matrix)


def test_nonfinite_transform_is_rejected() -> None:
    matrix = np.eye(4)
    matrix[0, 3] = np.nan
    check = check_rigid_transform(matrix)
    assert check.valid is False
    assert "nonfinite" in check.reasons
    oriented = check_oriented_transform(matrix)
    assert oriented.valid is False
    assert "nonfinite" in oriented.reasons


def test_oriented_check_rejects_reflection() -> None:
    matrix = np.eye(4)
    matrix[0, 0] = -1.0
    check = check_oriented_transform(matrix)
    assert check.valid is False
    assert "reflection" in check.reasons
    assert check.determinant < 0.0


def test_oriented_check_rejects_unit_determinant_shear() -> None:
    matrix = np.eye(4)
    matrix[0, 1] = 0.1
    assert float(np.linalg.det(matrix[:3, :3])) == pytest.approx(1.0)
    diagnostics = inspect_rotation_block(matrix)
    assert diagnostics.max_abs_gram_rt_r > 1e-5
    strict = check_rigid_transform(matrix)
    oriented = check_oriented_transform(matrix)
    assert strict.valid is False
    assert oriented.valid is False
    assert "orthogonality" in oriented.reasons


def test_oriented_check_rejects_scaled_rotation() -> None:
    matrix = np.eye(4)
    matrix[:3, :3] *= 1.01
    oriented = check_oriented_transform(matrix)
    assert oriented.valid is False
    assert "orthogonality" in oriented.reasons
    assert oriented.determinant > 0.0


def test_near_unit_determinant_with_small_gram_residual() -> None:
    scale = 1.000004
    matrix = np.eye(4)
    matrix[:3, :3] *= scale
    diagnostics = inspect_rotation_block(matrix)
    assert diagnostics.max_abs_gram_rt_r <= 1e-5
    assert abs(diagnostics.determinant - 1.0) > 1e-5
    strict = check_rigid_transform(matrix)
    oriented = check_oriented_transform(matrix)
    assert strict.valid is False
    assert "determinant" in strict.reasons
    assert oriented.valid is True
    assert oriented.unit_determinant_flag is True
    assert oriented.orthogonal is True
    default = check_ppf_transform(matrix)
    assert default.valid is True
    with pytest.raises(ValueError, match="cannot invert invalid transform"):
        invert_rigid(matrix)
    mapped = object_to_camera(np.eye(4), matrix)
    assert mapped[0, 0] == pytest.approx(scale)


def test_transform_shape_is_required() -> None:
    with pytest.raises(ValueError, match="16 values"):
        as_matrix([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="shape"):
        check_oriented_transform(np.eye(3))

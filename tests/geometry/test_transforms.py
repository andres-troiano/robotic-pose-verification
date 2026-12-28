import numpy as np
import pytest

from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    CAMERA_POLICY_STRICT,
    as_matrix,
    check_camera_transform,
    check_oriented_transform,
    check_ppf_transform,
    check_rigid_transform,
    inspect_rotation_block,
    invert_camera_pose,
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


def test_camera_policies_can_change_membership_in_both_directions() -> None:
    gram_only = np.eye(4)
    gram_only[:3, :3] *= 1.000004
    gram_only[:3, 3] = (10.0, -4.0, 400.0)
    assert check_camera_transform(gram_only, CAMERA_POLICY_STRICT).valid is False
    assert check_camera_transform(gram_only, CAMERA_POLICY_GRAM).valid is True

    allclose_only = np.eye(4)
    allclose_only[0, 0] = 1.000006
    allclose_only[:3, 3] = (0.0, 0.0, 420.0)
    diagnostics = inspect_rotation_block(allclose_only)
    strict = check_camera_transform(allclose_only, CAMERA_POLICY_STRICT)
    gram = check_camera_transform(allclose_only, CAMERA_POLICY_GRAM)
    assert diagnostics.max_abs_gram_rt_r > 1e-5
    assert strict.orthogonal is True
    assert strict.valid is True
    assert gram.valid is False
    assert "orthogonality" in gram.reasons


def test_camera_inverse_keeps_translation_and_rejects_strict_failures() -> None:
    camera = np.eye(4)
    camera[:3, :3] *= 1.000004
    camera[:3, 3] = (12.0, -8.0, 410.0)
    with pytest.raises(ValueError, match="invalid transform"):
        invert_rigid(camera)
    with pytest.raises(ValueError, match="invalid camera"):
        invert_camera_pose(camera, CAMERA_POLICY_STRICT)
    inverse = invert_camera_pose(camera, CAMERA_POLICY_GRAM)
    mapped = object_to_camera(
        camera,
        np.eye(4),
        camera_policy=CAMERA_POLICY_GRAM,
    )
    point = transform_points(mapped, np.array([[0.0, 0.0, 0.0]]))
    restored = transform_points(inverse, transform_points(camera, np.array([[1.0, 2.0, 3.0]])))
    assert point[0, 2] == pytest.approx(-410.0, abs=1e-2)
    assert restored[0] == pytest.approx((1.0, 2.0, 3.0), abs=1e-4)
    rigid = np.eye(4)
    rigid[:3, 3] = (12.0, -8.0, 410.0)
    assert invert_camera_pose(rigid) == pytest.approx(invert_rigid(rigid))


def test_transform_shape_is_required() -> None:
    with pytest.raises(ValueError, match="16 values"):
        as_matrix([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="shape"):
        check_oriented_transform(np.eye(3))

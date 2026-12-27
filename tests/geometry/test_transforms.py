import numpy as np
import pytest

from pose_verification.geometry.transforms import (
    check_rigid_transform,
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

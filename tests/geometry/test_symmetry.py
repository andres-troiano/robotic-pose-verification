import numpy as np

from pose_verification.geometry.symmetry import (
    AxisLine,
    axial_sample_count,
    max_axis_radius_mm,
    nfold_about_axis,
    rotation_about_axis,
)
from pose_verification.geometry.transforms import transform_points


def test_axial_sampling_bounds_displacement_to_nearest_sample() -> None:
    axis = AxisLine(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    vertices = np.array([[6.0, 0.0, 0.0], [1.0, 3.0, 4.0]])
    radius = max_axis_radius_mm(vertices, axis)
    assert radius == 5.0
    n = axial_sample_count(radius, 0.05)
    moved = transform_points(rotation_about_axis(axis, np.pi / n), vertices[:1])
    assert np.linalg.norm(moved - vertices[:1]) <= 0.05
    assert 2 * radius * np.sin(np.pi / (2 * (n - 1))) > 0.05


def test_nfold_rotations_keep_the_axis_point_fixed() -> None:
    axis = AxisLine(np.array([0.5, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    transforms = nfold_about_axis(axis, 2)
    assert len(transforms) == 2
    assert np.allclose(transform_points(transforms[1], axis.point_mm[None]), axis.point_mm)

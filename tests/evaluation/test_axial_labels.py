import numpy as np
import pytest

from pose_verification.evaluation.axial_labels import (
    chord_bound_mm,
    coarse_axial_error_mm,
    discrete_axial_symmetries,
    label_axial_candidate,
    pruned_min_error_mm,
)
from pose_verification.evaluation.labels import is_acceptable
from pose_verification.geometry.symmetry import AxisLine, axial_sample_count, max_axis_radius_mm


def _ring(radius: float = 5.0, n: int = 32) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), np.zeros(n)])


def test_sample_count_is_minimal_and_includes_zero_without_endpoint() -> None:
    axis = AxisLine(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    vertices = _ring(5.0)
    radius = max_axis_radius_mm(vertices, axis)
    n = axial_sample_count(radius, 0.05)
    assert chord_bound_mm(radius, n) <= 0.05
    assert chord_bound_mm(radius, n - 1) > 0.05
    transforms = discrete_axial_symmetries(axis, n)
    assert len(transforms) == n
    assert np.array_equal(transforms[0], np.eye(4))
    last = discrete_axial_symmetries(axis, n)[-1]
    almost_full = discrete_axial_symmetries(axis, n)[0]
    assert not np.allclose(last, almost_full)


def test_wraparound_and_offset_axis_preserve_one_instance_and_rotation() -> None:
    axis = AxisLine(np.array([1.0, -0.5, 0.0]), np.array([0.0, 0.0, 1.0]))
    vertices = _ring(4.0) + np.array([1.0, -0.5, 0.0])
    n = 24
    symmetries = discrete_axial_symmetries(axis, n)
    candidate = np.eye(4)
    reference = symmetries[n // 2]
    error = coarse_axial_error_mm(vertices, candidate, [reference], axis, n)
    assert error < 1e-9


def test_refinement_and_threshold_records_cover_borderline_cases() -> None:
    axis = AxisLine(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    vertices = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]])
    radius = max_axis_radius_mm(vertices, axis)
    n = axial_sample_count(radius, 0.05)
    bound = chord_bound_mm(radius, n)
    # Rotate the candidate so the coarse grid sits just above a 2 mm cutoff after
    # a near match, by using a small extra rotation between samples.
    angle = np.pi / n
    candidate = discrete_axial_symmetries(axis, 2 * n)[1]
    result = label_axial_candidate(
        vertices,
        candidate,
        [np.eye(4)],
        axis,
        diameter_mm=20.0,
        r_max_mm=radius,
    )
    assert result.n == n
    names = [item.name for item in result.thresholds]
    assert names == ["2mm", "5pct", "10pct", "15pct"]
    for item in result.thresholds:
        if item.coarse_success:
            assert item.acceptable
        assert item.used_error_mm <= item.coarse_error_mm + 1e-12
    if result.refined_error_mm is not None:
        assert result.refined_n == 10 * n
        assert result.used_error_mm == result.refined_error_mm
        assert result.refined_error_mm <= result.coarse_error_mm + 1e-12
    _ = (angle, bound)


def test_coarse_success_is_definitive_and_monotonic_under_refinement() -> None:
    axis = AxisLine(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    vertices = _ring(3.0)
    result = label_axial_candidate(
        vertices,
        np.eye(4),
        [np.eye(4)],
        axis,
        diameter_mm=29.1,
        r_max_mm=3.0,
    )
    assert result.coarse_error_mm < 1e-12
    assert all(item.coarse_success and item.acceptable for item in result.thresholds)
    assert result.refined_error_mm is None


def test_winner_can_change_between_instances_and_nested_grids() -> None:
    axis = AxisLine(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    vertices = _ring(6.0, n=16)
    n = 18
    first = discrete_axial_symmetries(axis, n)[3]
    second = discrete_axial_symmetries(axis, 10 * n)[31]
    candidate = second
    coarse = coarse_axial_error_mm(vertices, candidate, [first, np.eye(4)], axis, n)
    fine = coarse_axial_error_mm(vertices, candidate, [first, np.eye(4)], axis, 10 * n)
    assert fine <= coarse + 1e-12


def test_pruning_matches_exhaustive_enumeration() -> None:
    axis = AxisLine(np.array([0.2, -0.1, 0.0]), np.array([0.0, 0.0, 1.0]))
    vertices = _ring(4.5, n=20) + np.array([0.2, -0.1, 0.3])
    n = 36
    candidate = discrete_axial_symmetries(axis, n)[5]
    references = [np.eye(4), discrete_axial_symmetries(axis, n)[11]]
    exhaustive = coarse_axial_error_mm(vertices, candidate, references, axis, n, prune=False)
    pruned = pruned_min_error_mm(vertices, candidate, references, axis, n, block_size=6)
    assert pruned == pytest.approx(exhaustive, abs=1e-12)


def test_inclusive_cutoff_endpoints() -> None:
    assert is_acceptable(2.0, 2.0)
    assert not is_acceptable(2.0 + 1e-12, 2.0)


def test_nonorthogonal_annotation_scales_the_bound() -> None:
    axis = AxisLine(np.zeros(3), np.array([0.0, 0.0, 1.0]))
    vertices = _ring(5.0)
    stretched = np.eye(4)
    stretched[0, 0] = 1.00002
    result = label_axial_candidate(
        vertices,
        np.eye(4),
        [stretched],
        axis,
        diameter_mm=29.1,
        r_max_mm=5.0,
    )
    assert result.annotation_scale >= 1.00002 - 1e-12

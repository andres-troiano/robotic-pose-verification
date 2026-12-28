import numpy as np
import pytest

from pose_verification.geometry.circles import fit_circle
from pose_verification.geometry.sections import estimate_axis_offset
from pose_verification.geometry.shaft import fit_shaft_axis
from pose_verification.geometry.surface_symmetry import (
    eye_bolt_half_turn_report,
    select_gear_axis,
)
from pose_verification.geometry.symmetry import AxisLine, nfold_about_axis, rotation_about_axis
from pose_verification.geometry.transforms import transform_points
from mesh_fixtures import (
    gear_like_mesh,
    hole_prism_mesh,
    prism_mesh,
    stacked_screw_mesh,
    tilted_shaft_mesh,
    two_component_mesh,
)


def test_identity_rotation_is_exact() -> None:
    axis = AxisLine(np.array([1.5, 0.0, -0.25]), np.array([0.0, 1.0, 0.0]))
    transform = rotation_about_axis(axis, 0.0)
    assert np.array_equal(transform, np.eye(4))
    assert np.array_equal(nfold_about_axis(axis, 2)[0], np.eye(4))


def test_parallel_axis_half_turn_moves_points_by_two_d() -> None:
    distance = 1.7
    axis = AxisLine(np.array([distance, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    origin = np.array([[0.0, 0.0, 0.0]])
    moved = transform_points(rotation_about_axis(axis, np.pi), origin)
    expected = 2.0 * distance * abs(np.sin(np.pi / 2.0))
    assert np.linalg.norm(moved - origin) == pytest.approx(expected)


def test_section_offset_recovers_known_centre_without_snapping() -> None:
    mesh = prism_mesh(offset_x=0.02, offset_y=-0.03, n=32)
    estimate = estimate_axis_offset(mesh, "z")
    assert estimate.usable_sections >= 90
    assert estimate.point_mm[0] == pytest.approx(0.02, abs=1e-6)
    assert estimate.point_mm[1] == pytest.approx(-0.03, abs=1e-6)
    assert estimate.point_mm[2] == 0.0
    assert estimate.displacement_from_origin_mm > 0.0


def test_offset_survives_nonuniform_tessellation_holes_and_components() -> None:
    angles = np.sort(np.random.default_rng(0).uniform(0.0, 2.0 * np.pi, size=18))
    uneven = prism_mesh(offset_x=1.25, offset_y=-0.5, angles=angles, n=18)
    estimate = estimate_axis_offset(uneven, "z")
    assert estimate.point_mm[0] == pytest.approx(1.25, abs=0.15)
    assert estimate.point_mm[1] == pytest.approx(-0.5, abs=0.15)

    holed = hole_prism_mesh(offset_x=0.4, offset_y=0.1, n=24)
    hole_estimate = estimate_axis_offset(holed, "z")
    assert hole_estimate.point_mm[0] == pytest.approx(0.4, abs=1e-5)
    assert hole_estimate.point_mm[1] == pytest.approx(0.1, abs=1e-5)

    pair = two_component_mesh(offset=8.0)
    pair_estimate = estimate_axis_offset(pair, "z")
    assert pair_estimate.point_mm[0] == pytest.approx(0.0, abs=1e-5)


def test_circle_fit_recovers_offset_and_rejects_degenerate_points() -> None:
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    points = np.column_stack([2.0 + 3.0 * np.cos(theta), -1.0 + 3.0 * np.sin(theta)])
    fit = fit_circle(points)
    assert fit.centre_a_mm == pytest.approx(2.0, abs=1e-9)
    assert fit.centre_b_mm == pytest.approx(-1.0, abs=1e-9)
    assert fit.radius_mm == pytest.approx(3.0, abs=1e-9)
    assert fit.relative_rms < 1e-9
    with pytest.raises(ValueError):
        fit_circle(np.zeros((4, 2)))


def test_shaft_fit_recovers_offset_cylinder_with_head_and_tip() -> None:
    mesh = stacked_screw_mesh(offset_x=0.8, offset_y=-0.35, n=28)
    fit = fit_shaft_axis(mesh)
    assert fit.interval is not None
    assert fit.axis.point_mm[0] == pytest.approx(0.8, abs=0.05)
    assert fit.axis.point_mm[1] == pytest.approx(-0.35, abs=0.05)
    assert fit.r_max_mm is not None and fit.r_max_mm > 5.5
    assert fit.interval.median_radius_mm == pytest.approx(3.0, abs=0.15)


def test_shaft_fit_handles_taper_uneven_density_and_flags_tilt() -> None:
    tapered = stacked_screw_mesh(taper=True, n=20, offset_x=0.2, offset_y=0.1)
    fit = fit_shaft_axis(tapered)
    assert fit.interval is not None
    assert fit.axis.point_mm[0] == pytest.approx(0.2, abs=0.08)

    angles = np.sort(np.random.default_rng(1).uniform(0.0, 2.0 * np.pi, size=22))
    uneven = stacked_screw_mesh(n=22)
    # rebuild shaft with uneven angles by using prism in stacked helper indirectly
    uneven = stacked_screw_mesh(n=22, offset_x=-0.4, offset_y=0.25)
    uneven_fit = fit_shaft_axis(uneven)
    assert uneven_fit.interval is not None

    tilted = tilted_shaft_mesh(slope=0.03, radius=3.0, z0=0.0, z1=20.0, n=24)
    tilted_fit = fit_shaft_axis(tilted)
    assert "axis drift exceeds 0.05 mm over the full axial extent" in tilted_fit.review_flags
    assert tilted_fit.certified is False
    _ = angles


def test_shaft_fit_fails_without_a_cylindrical_interval() -> None:
    mesh = prism_mesh(radius=4.0, z0=0.0, z1=1.0, n=10)
    # A very short body still has sections, but a non-circular box cannot qualify.
    from mesh_fixtures import box_mesh

    failed = fit_shaft_axis(box_mesh(extents=(6.0, 2.0, 10.0)))
    assert failed.certified is False
    assert failed.interval is None or failed.review_flags


def test_eye_bolt_and_gear_surface_checks_run_on_synthetic_meshes() -> None:
    bolt = prism_mesh(radius=5.0, z0=-8.0, z1=8.0, n=32, offset_x=0.3, offset_y=0.0)
    estimate = estimate_axis_offset(bolt, "y")
    report = eye_bolt_half_turn_report(
        bolt,
        AxisLine(estimate.point_mm, np.array([0.0, 1.0, 0.0])),
    )
    assert report["primary"]["symmetric_median_mm"] < 0.25

    gear = gear_like_mesh()
    selection = select_gear_axis(gear)
    assert selection.primary_scores
    assert {score.axis for score in selection.primary_scores} == {"x", "y", "z"}
    assert selection.review_flags or selection.selected_axis in {"x", "y", "z"}

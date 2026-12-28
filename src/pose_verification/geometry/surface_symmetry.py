"""Approximate rotational surface checks for reserved CAD axes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.conventions import (
    EYE_BOLT_SURFACE_MEDIAN_REVIEW_MM,
    SURFACE_CHECK_SEED,
    SURFACE_PLAUSIBLE_SEPARATION_MM,
    SURFACE_SAMPLE_COUNT,
    SURFACE_SAMPLE_SEED,
    SURFACE_TIE_ATOL_MM,
)
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.sampling import area_uniform_sample
from pose_verification.geometry.sections import axis_line_from_offset, estimate_axis_offset
from pose_verification.geometry.surface import batched_point_to_mesh_distances_mm
from pose_verification.geometry.symmetry import AxisLine, rotation_about_axis
from pose_verification.geometry.transforms import transform_points


GEAR_ANGLES_DEG = tuple(30.0 * k for k in range(1, 12))


@dataclass(frozen=True)
class AngleSurfaceScore:
    angle_deg: float
    symmetric_median_mm: float
    forward_median_mm: float
    backward_median_mm: float
    forward_p95_mm: float
    backward_p95_mm: float
    forward_max_mm: float
    backward_max_mm: float


@dataclass(frozen=True)
class AxisSurfaceScore:
    axis: str
    point_mm: tuple[float, float, float]
    direction: tuple[float, float, float]
    offset: dict[str, object]
    angle_scores: tuple[AngleSurfaceScore, ...]
    median_over_angles_mm: float
    upper_quantile_mm: float


@dataclass(frozen=True)
class GearAxisSelection:
    selected_axis: str | None
    primary_scores: tuple[AxisSurfaceScore, ...]
    check_scores: tuple[AxisSurfaceScore, ...]
    runner_up_axis: str | None
    runner_up_separation_mm: float | None
    review_flags: tuple[str, ...]
    certified: bool


def sample_pair(mesh: TriangleMesh) -> tuple[np.ndarray, np.ndarray]:
    primary = area_uniform_sample(mesh, count=SURFACE_SAMPLE_COUNT, seed=SURFACE_SAMPLE_SEED)
    check = area_uniform_sample(mesh, count=SURFACE_SAMPLE_COUNT, seed=SURFACE_CHECK_SEED)
    return primary, check


def score_axis_angles(
    mesh: TriangleMesh,
    axis: AxisLine,
    points: np.ndarray,
    angles_deg: tuple[float, ...],
) -> tuple[AngleSurfaceScore, ...]:
    scores = []
    for angle_deg in angles_deg:
        angle = np.deg2rad(angle_deg)
        forward = _directed_distances(mesh, axis, points, angle)
        backward = _directed_distances(mesh, axis, points, -angle)
        combined = np.concatenate([forward, backward])
        scores.append(
            AngleSurfaceScore(
                angle_deg=float(angle_deg),
                symmetric_median_mm=float(np.median(combined)),
                forward_median_mm=float(np.median(forward)),
                backward_median_mm=float(np.median(backward)),
                forward_p95_mm=float(np.percentile(forward, 95)),
                backward_p95_mm=float(np.percentile(backward, 95)),
                forward_max_mm=float(np.max(forward)),
                backward_max_mm=float(np.max(backward)),
            )
        )
    return tuple(scores)


def select_gear_axis(mesh: TriangleMesh) -> GearAxisSelection:
    primary_points, check_points = sample_pair(mesh)
    primary = tuple(_score_named_axis(mesh, axis, primary_points, GEAR_ANGLES_DEG) for axis in ("x", "y", "z"))
    check = tuple(_score_named_axis(mesh, axis, check_points, GEAR_ANGLES_DEG) for axis in ("x", "y", "z"))
    flags: list[str] = []
    selected, runner_up, separation = _choose_axis(primary)
    check_selected, _, _ = _choose_axis(check)
    if selected is None:
        flags.append("axis scores are tied")
    if check_selected != selected:
        flags.append("independent sample selects a different axis")
    if separation is not None and separation <= SURFACE_PLAUSIBLE_SEPARATION_MM:
        flags.append("runner-up axis is plausible")
    certified = selected is not None and not flags
    return GearAxisSelection(
        selected_axis=selected,
        primary_scores=primary,
        check_scores=check,
        runner_up_axis=runner_up,
        runner_up_separation_mm=separation,
        review_flags=tuple(flags),
        certified=certified,
    )


def eye_bolt_half_turn_report(mesh: TriangleMesh, axis: AxisLine) -> dict[str, object]:
    primary_points, check_points = sample_pair(mesh)
    primary = score_axis_angles(mesh, axis, primary_points, (180.0,))[0]
    check = score_axis_angles(mesh, axis, check_points, (180.0,))[0]
    flags = []
    if primary.symmetric_median_mm > EYE_BOLT_SURFACE_MEDIAN_REVIEW_MM:
        flags.append("half-turn surface median exceeds the review threshold")
    if abs(primary.symmetric_median_mm - check.symmetric_median_mm) > SURFACE_PLAUSIBLE_SEPARATION_MM:
        flags.append("half-turn surface score is unstable across samples")
    return {
        "primary": primary.__dict__,
        "check": check.__dict__,
        "review_flags": flags,
        "certified": not flags,
        "note": (
            "This is a sampled surface diagnostic. It is not a corresponding-vertex pose label."
        ),
    }


def _score_named_axis(
    mesh: TriangleMesh,
    axis_name: str,
    points: np.ndarray,
    angles_deg: tuple[float, ...],
) -> AxisSurfaceScore:
    estimate = estimate_axis_offset(mesh, axis_name)
    axis = axis_line_from_offset(estimate)
    angle_scores = score_axis_angles(mesh, axis, points, angles_deg)
    medians = np.asarray([item.symmetric_median_mm for item in angle_scores], dtype=np.float64)
    return AxisSurfaceScore(
        axis=axis_name,
        point_mm=tuple(float(v) for v in axis.point_mm),
        direction=tuple(float(v) for v in axis.direction),
        offset=_offset_record(estimate),
        angle_scores=angle_scores,
        median_over_angles_mm=float(np.median(medians)),
        upper_quantile_mm=float(np.percentile(medians, 95)),
    )


def _choose_axis(scores: tuple[AxisSurfaceScore, ...]) -> tuple[str | None, str | None, float | None]:
    ordered = sorted(scores, key=lambda item: (item.median_over_angles_mm, item.axis))
    best = ordered[0]
    second = ordered[1]
    separation = float(second.median_over_angles_mm - best.median_over_angles_mm)
    if separation <= SURFACE_TIE_ATOL_MM:
        return None, second.axis, separation
    return best.axis, second.axis, separation


def _directed_distances(
    mesh: TriangleMesh,
    axis: AxisLine,
    points: np.ndarray,
    angle_rad: float,
) -> np.ndarray:
    moved = transform_points(rotation_about_axis(axis, angle_rad), points)
    return batched_point_to_mesh_distances_mm(moved, mesh)


def _offset_record(estimate) -> dict[str, object]:
    return {
        "axis": estimate.axis,
        "point_mm": [float(v) for v in estimate.point_mm],
        "usable_sections": estimate.usable_sections,
        "plane_count": estimate.plane_count,
        "spread_a_mm": estimate.spread_a_mm,
        "spread_b_mm": estimate.spread_b_mm,
        "axial_trend_a_mm": estimate.axial_trend_a_mm,
        "axial_trend_b_mm": estimate.axial_trend_b_mm,
        "displacement_from_origin_mm": estimate.displacement_from_origin_mm,
        "residual_rms_a_mm": estimate.residual_rms_a_mm,
        "residual_rms_b_mm": estimate.residual_rms_b_mm,
    }

"""Headed-screw certification around the preserved full-profile shaft estimator."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pose_verification.evaluation.axial_labels import chord_bound_mm
from pose_verification.geometry.conventions import (
    AXIAL_DISPLACEMENT_BOUND_MM,
    INTERIOR_PLANE_COUNT,
    SHAFT_DRIFT_FLAG_MM,
    SHAFT_HEAD_RADIUS_RATIO,
    POINT_ATOL_MM,
    SHAFT_MIN_RUN,
    SHAFT_RADIUS_RELATIVE_MAX,
    SHAFT_TIP_PLANE_MARGIN,
)
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.sections import interior_plane_locations
from pose_verification.geometry.shaft import (
    ShaftAxisFit,
    ShaftInterval,
    ShaftPlane,
    _qualifying_intervals,
    _tilt_slopes,
    fit_shaft_axis,
)
from pose_verification.geometry.symmetry import AxisLine, axial_sample_count, max_axis_radius_mm

TIP_MARGIN_FLAG = "selected interval is near an axial tip"
INTERIOR_FIRST_PLANE = SHAFT_TIP_PLANE_MARGIN + 1
INTERIOR_LAST_PLANE = INTERIOR_PLANE_COUNT - SHAFT_TIP_PLANE_MARGIN


@dataclass(frozen=True)
class IntervalFit:
    interval: ShaftInterval
    axis: AxisLine
    r_max_mm: float
    n: int
    centre_drift_mm: float
    review_flags: tuple[str, ...]
    certified: bool


@dataclass(frozen=True)
class HeadedShaftDecision:
    certified: bool
    amendment_applied: bool
    original_certified: bool
    original_review_flags: tuple[str, ...]
    axis: AxisLine
    interval: ShaftInterval | None
    r_max_mm: float | None
    n: int | None
    reasons: tuple[str, ...]
    evidence: dict[str, object]


def radius_band(median_radius_mm: float) -> tuple[float, float]:
    delta = SHAFT_RADIUS_RELATIVE_MAX * median_radius_mm
    return median_radius_mm - delta, median_radius_mm + delta


def touches_low_band(interval: ShaftInterval) -> bool:
    return interval.first_plane_index <= SHAFT_TIP_PLANE_MARGIN


def touches_high_band(interval: ShaftInterval) -> bool:
    return interval.last_plane_index > INTERIOR_LAST_PLANE


def terminal_bands_touched(interval: ShaftInterval) -> tuple[str, ...]:
    bands = []
    if touches_low_band(interval):
        bands.append("low")
    if touches_high_band(interval):
        bands.append("high")
    return tuple(bands)


def intervals_overlap(left: ShaftInterval, right: ShaftInterval) -> bool:
    return not (
        left.last_plane_index < right.first_plane_index
        or right.last_plane_index < left.first_plane_index
    )


def is_subinterval(inner: ShaftInterval, outer: ShaftInterval) -> bool:
    return (
        outer.first_plane_index <= inner.first_plane_index
        and inner.last_plane_index <= outer.last_plane_index
    )


def mask_terminal_planes(planes: tuple[ShaftPlane, ...]) -> tuple[ShaftPlane, ...]:
    masked = []
    for plane in planes:
        if plane.plane_index < INTERIOR_FIRST_PLANE or plane.plane_index > INTERIOR_LAST_PLANE:
            masked.append(
                replace(
                    plane,
                    usable=False,
                    reason="terminal band excluded before interior corroboration",
                )
            )
        else:
            masked.append(plane)
    return tuple(masked)


def interval_axis(planes: tuple[ShaftPlane, ...], interval: ShaftInterval) -> AxisLine:
    chosen = [
        plane
        for plane in planes
        if interval.first_plane_index <= plane.plane_index <= interval.last_plane_index
    ]
    if any(not plane.usable or plane.centre_x_mm is None or plane.centre_y_mm is None for plane in chosen):
        raise ValueError("interval contains an unusable section")
    centre_x = float(np.median([plane.centre_x_mm for plane in chosen]))
    centre_y = float(np.median([plane.centre_y_mm for plane in chosen]))
    return AxisLine(
        point_mm=np.array([centre_x, centre_y, 0.0], dtype=np.float64),
        direction=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )


def interval_centre(planes: tuple[ShaftPlane, ...], interval: ShaftInterval) -> tuple[float, float]:
    axis = interval_axis(planes, interval)
    return float(axis.point_mm[0]), float(axis.point_mm[1])


def fit_interval(
    mesh: TriangleMesh,
    planes: tuple[ShaftPlane, ...],
    interval: ShaftInterval,
    *,
    runner_up: ShaftInterval | None,
    competing: list[ShaftInterval],
) -> IntervalFit:
    lo, hi, _locations = interior_plane_locations(mesh, "z")
    chosen = [
        plane
        for plane in planes
        if interval.first_plane_index <= plane.plane_index <= interval.last_plane_index
    ]
    axis = interval_axis(planes, interval)
    axial = np.asarray([plane.axial_coordinate_mm for plane in chosen], dtype=np.float64)
    xs = np.asarray([plane.centre_x_mm for plane in chosen], dtype=np.float64)
    ys = np.asarray([plane.centre_y_mm for plane in chosen], dtype=np.float64)
    slope_x, slope_y = _tilt_slopes(axial, xs, ys)
    drift = float(np.hypot(slope_x, slope_y) * (hi - lo))
    flags: list[str] = []
    if drift > SHAFT_DRIFT_FLAG_MM:
        flags.append("axis drift exceeds 0.05 mm over the full axial extent")
    if touches_low_band(interval) or touches_high_band(interval):
        flags.append(TIP_MARGIN_FLAG)
    if runner_up is not None and interval.median_radius_mm > SHAFT_HEAD_RADIUS_RATIO * runner_up.median_radius_mm:
        flags.append("selected interval radius is large relative to the runner-up")
    if any(
        other.median_radius_mm <= interval.median_radius_mm / SHAFT_HEAD_RADIUS_RATIO
        and other.length >= SHAFT_MIN_RUN
        for other in competing
    ):
        flags.append("a smaller-radius qualifying interval remains; possible head selection")
    r_max = float(max_axis_radius_mm(mesh.vertices_mm, axis))
    n = axial_sample_count(r_max, AXIAL_DISPLACEMENT_BOUND_MM)
    return IntervalFit(
        interval=interval,
        axis=axis,
        r_max_mm=r_max,
        n=n,
        centre_drift_mm=drift,
        review_flags=tuple(flags),
        certified=not flags,
    )


def clearly_larger_feature(feature: ShaftInterval, shaft: ShaftInterval) -> bool:
    feature_lo, _feature_hi = radius_band(feature.median_radius_mm)
    _shaft_lo, shaft_hi = radius_band(shaft.median_radius_mm)
    return feature_lo > shaft_hi


def collapse_same_feature(runs: list[ShaftInterval]) -> list[ShaftInterval]:
    """Keep one deterministic representative for overlapping windows of one feature."""

    kept: list[ShaftInterval] = []
    for item in runs:
        if any(intervals_overlap(item, other) for other in kept):
            continue
        kept.append(item)
    return kept


def interior_intersection(shaft: ShaftInterval) -> ShaftInterval | None:
    first = max(shaft.first_plane_index, INTERIOR_FIRST_PLANE)
    last = min(shaft.last_plane_index, INTERIOR_LAST_PLANE)
    if last < first:
        return None
    length = last - first + 1
    return ShaftInterval(
        first_plane_index=first,
        last_plane_index=last,
        length=length,
        median_radius_mm=shaft.median_radius_mm,
        median_relative_rms=shaft.median_relative_rms,
    )


def axes_identical(left: AxisLine, right: AxisLine) -> bool:
    """Match axes under the existing point and direction conventions."""

    point_delta = np.max(
        np.abs(np.asarray(left.point_mm, dtype=np.float64) - np.asarray(right.point_mm, dtype=np.float64))
    )
    direction_delta = np.max(
        np.abs(np.asarray(left.direction, dtype=np.float64) - np.asarray(right.direction, dtype=np.float64))
    )
    return bool(point_delta <= POINT_ATOL_MM and direction_delta <= POINT_ATOL_MM)


def _interval_payload(interval: ShaftInterval | None) -> dict[str, object] | None:
    if interval is None:
        return None
    return {
        "first_plane_index": interval.first_plane_index,
        "last_plane_index": interval.last_plane_index,
        "length": interval.length,
        "median_radius_mm": interval.median_radius_mm,
        "median_relative_rms": interval.median_relative_rms,
    }


def certify_headed_shaft(mesh: TriangleMesh, fit: ShaftAxisFit | None = None) -> HeadedShaftDecision:
    """Certify a headed shaft, using the interior fit only as corroboration."""

    if fit is None:
        fit = fit_shaft_axis(mesh)
    original_flags = tuple(fit.review_flags)
    evidence: dict[str, object] = {
        "original_review_flags": list(original_flags),
        "original_certified": fit.certified,
        "full_profile_interval": _interval_payload(fit.interval),
        "full_profile_runner_up": _interval_payload(fit.runner_up),
        "axis_estimator": "full-profile",
    }
    if fit.certified:
        n = None if fit.r_max_mm is None else axial_sample_count(fit.r_max_mm, AXIAL_DISPLACEMENT_BOUND_MM)
        return HeadedShaftDecision(
            certified=True,
            amendment_applied=False,
            original_certified=True,
            original_review_flags=original_flags,
            axis=fit.axis,
            interval=fit.interval,
            r_max_mm=fit.r_max_mm,
            n=n,
            reasons=(),
            evidence=evidence,
        )

    reasons: list[str] = []
    if fit.interval is None:
        reasons.append("no qualifying shaft interval")
        return _rejected(fit, reasons, evidence)

    if original_flags != (TIP_MARGIN_FLAG,):
        reasons.append("full-profile winner has a binding failure other than the terminal-margin check")
        evidence["binding_flags"] = list(original_flags)
        return _rejected(fit, reasons, evidence)

    bands = terminal_bands_touched(fit.interval)
    evidence["terminal_bands_touched"] = list(bands)
    if len(bands) != 1:
        reasons.append("shaft does not touch exactly one terminal band")
        return _rejected(fit, reasons, evidence)

    full_runs = _qualifying_intervals(fit.planes)
    evidence["full_profile_runs"] = [_interval_payload(item) for item in full_runs]
    opposite = "low" if bands == ("high",) else "high"
    larger = []
    competing = []
    for run in full_runs:
        if run == fit.interval or is_subinterval(run, fit.interval):
            continue
        if intervals_overlap(run, fit.interval):
            competing.append(run)
            continue
        if clearly_larger_feature(run, fit.interval):
            larger.append(run)
        elif run.length >= SHAFT_MIN_RUN:
            competing.append(run)
    larger = collapse_same_feature(larger)
    competing = collapse_same_feature(competing)
    evidence["larger_features"] = [_interval_payload(item) for item in larger]
    evidence["competing_features"] = [_interval_payload(item) for item in competing]
    if competing:
        reasons.append("competing plausible features require review")
    head_candidates = [
        run
        for run in larger
        if (opposite == "low" and touches_low_band(run)) or (opposite == "high" and touches_high_band(run))
    ]
    evidence["head_candidates"] = [_interval_payload(item) for item in head_candidates]
    if len(head_candidates) != 1 or len(larger) != 1:
        reasons.append("distinct larger head on the opposite side is missing or ambiguous")
        return _rejected(fit, reasons, evidence)

    head = head_candidates[0]
    if intervals_overlap(head, fit.interval) or is_subinterval(head, fit.interval):
        reasons.append("head evidence overlaps the shaft")
        return _rejected(fit, reasons, evidence)
    shaft_lo, shaft_hi = radius_band(fit.interval.median_radius_mm)
    head_lo, head_hi = radius_band(head.median_radius_mm)
    evidence["shaft_radius_band_mm"] = [shaft_lo, shaft_hi]
    evidence["head_radius_band_mm"] = [head_lo, head_hi]
    evidence["head_interval"] = _interval_payload(head)
    if not (head.length >= SHAFT_MIN_RUN and head_lo > shaft_hi):
        reasons.append("head radius band is not clearly larger than the shaft band")
        return _rejected(fit, reasons, evidence)

    head_x, head_y = interval_centre(fit.planes, head)
    shaft_x, shaft_y = float(fit.axis.point_mm[0]), float(fit.axis.point_mm[1])
    separation = float(np.hypot(head_x - shaft_x, head_y - shaft_y))
    evidence["head_centre_mm"] = [head_x, head_y]
    evidence["shaft_centre_mm"] = [shaft_x, shaft_y]
    evidence["head_shaft_centre_separation_mm"] = separation
    if separation > SHAFT_DRIFT_FLAG_MM:
        reasons.append("unresolved coaxiality between head and shaft centres")

    interior_runs = _qualifying_intervals(mask_terminal_planes(fit.planes))
    evidence["interior_runs"] = [_interval_payload(item) for item in interior_runs]
    expected = interior_intersection(fit.interval)
    evidence["expected_interior_intersection"] = _interval_payload(expected)
    if expected is None or expected.length < SHAFT_MIN_RUN:
        reasons.append("interior intersection of the original shaft is too short")
        return _rejected(fit, reasons, evidence)
    if not interior_runs:
        reasons.append("interior corroboration found no qualifying interval")
        return _rejected(fit, reasons, evidence)
    interior = interior_runs[0]
    if (
        interior.first_plane_index != expected.first_plane_index
        or interior.last_plane_index != expected.last_plane_index
    ):
        reasons.append("interior winner is not the interior intersection of the original shaft")
        return _rejected(fit, reasons, evidence)

    interior_fit = fit_interval(
        mesh,
        fit.planes,
        interior,
        runner_up=interior_runs[1] if len(interior_runs) > 1 else None,
        competing=interior_runs[1:],
    )
    evidence["interior_fit"] = {
        "interval": _interval_payload(interior_fit.interval),
        "axis_point_mm": [float(v) for v in interior_fit.axis.point_mm],
        "axis_direction": [float(v) for v in interior_fit.axis.direction],
        "r_max_mm": interior_fit.r_max_mm,
        "n": interior_fit.n,
        "centre_drift_mm": interior_fit.centre_drift_mm,
        "review_flags": list(interior_fit.review_flags),
        "certified": interior_fit.certified,
    }
    if not interior_fit.certified:
        reasons.append("interior corroboration failed an existing shaft check")
        reasons.extend(interior_fit.review_flags)

    full_n = None if fit.r_max_mm is None else axial_sample_count(fit.r_max_mm, AXIAL_DISPLACEMENT_BOUND_MM)
    evidence["full_profile_n"] = full_n
    evidence["full_profile_r_max_mm"] = fit.r_max_mm
    if not axes_identical(fit.axis, interior_fit.axis):
        reasons.append("interior corroboration axis differs from the full-profile axis")
    if (
        fit.r_max_mm is None
        or abs(float(fit.r_max_mm) - float(interior_fit.r_max_mm)) > POINT_ATOL_MM
        or full_n != interior_fit.n
    ):
        reasons.append("interior corroboration grid differs from the full-profile grid")

    if reasons:
        return _rejected(fit, reasons, evidence)

    evidence["amendment"] = "headed terminal-margin resolution"
    evidence["retained_axis"] = "full-profile shaft estimator"
    if full_n is not None and fit.r_max_mm is not None:
        evidence["b_n_mm"] = chord_bound_mm(fit.r_max_mm, full_n)
    return HeadedShaftDecision(
        certified=True,
        amendment_applied=True,
        original_certified=False,
        original_review_flags=original_flags,
        axis=fit.axis,
        interval=fit.interval,
        r_max_mm=fit.r_max_mm,
        n=full_n,
        reasons=(),
        evidence=evidence,
    )


def _rejected(fit: ShaftAxisFit, reasons: list[str], evidence: dict[str, object]) -> HeadedShaftDecision:
    n = None if fit.r_max_mm is None else axial_sample_count(fit.r_max_mm, AXIAL_DISPLACEMENT_BOUND_MM)
    evidence["rejection_reasons"] = list(reasons)
    return HeadedShaftDecision(
        certified=False,
        amendment_applied=False,
        original_certified=fit.certified,
        original_review_flags=tuple(fit.review_flags),
        axis=fit.axis,
        interval=fit.interval,
        r_max_mm=fit.r_max_mm,
        n=n,
        reasons=tuple(reasons),
        evidence=evidence,
    )

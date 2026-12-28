"""Chrome-screw shaft selection from cylindrical CAD sections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.circles import CircleFit, fit_circle
from pose_verification.geometry.conventions import (
    AXIS_INDEX,
    INTERIOR_PLANE_COUNT,
    SHAFT_ARC_SAMPLES,
    SHAFT_DRIFT_FLAG_MM,
    SHAFT_HEAD_RADIUS_RATIO,
    SHAFT_MIN_RUN,
    SHAFT_RADIUS_RELATIVE_MAX,
    SHAFT_RELATIVE_RMS_MAX,
    SHAFT_TIP_PLANE_MARGIN,
)
from pose_verification.geometry.contours import (
    largest_exterior_contour,
    sample_contour_equal_arc_length,
)
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.sections import interior_plane_locations
from pose_verification.geometry.symmetry import AxisLine, max_axis_radius_mm


@dataclass(frozen=True)
class ShaftPlane:
    plane_index: int
    axial_coordinate_mm: float
    usable: bool
    reason: str | None
    centre_x_mm: float | None
    centre_y_mm: float | None
    radius_mm: float | None
    radial_rms_mm: float | None
    relative_rms: float | None
    contour_area_mm2: float | None
    contour_vertices: int | None


@dataclass(frozen=True)
class ShaftInterval:
    first_plane_index: int
    last_plane_index: int
    length: int
    median_radius_mm: float
    median_relative_rms: float


@dataclass(frozen=True)
class ShaftAxisFit:
    axis: AxisLine
    interval: ShaftInterval | None
    runner_up: ShaftInterval | None
    planes: tuple[ShaftPlane, ...]
    r_max_mm: float | None
    centre_drift_mm: float | None
    tilt_slope_x: float | None
    tilt_slope_y: float | None
    review_flags: tuple[str, ...]
    certified: bool


def fit_shaft_axis(mesh: TriangleMesh) -> ShaftAxisFit:
    lo, hi, locations = interior_plane_locations(mesh, "z")
    planes = tuple(_fit_plane(mesh, index, float(location)) for index, location in enumerate(locations, start=1))
    intervals = _qualifying_intervals(planes)
    flags: list[str] = []
    if not intervals:
        flags.append("no qualifying shaft interval")
        return ShaftAxisFit(
            axis=AxisLine(point_mm=np.zeros(3), direction=np.array([0.0, 0.0, 1.0])),
            interval=None,
            runner_up=None,
            planes=planes,
            r_max_mm=None,
            centre_drift_mm=None,
            tilt_slope_x=None,
            tilt_slope_y=None,
            review_flags=tuple(flags),
            certified=False,
        )
    selected = intervals[0]
    runner_up = intervals[1] if len(intervals) > 1 else None
    chosen = [
        plane
        for plane in planes
        if selected.first_plane_index <= plane.plane_index <= selected.last_plane_index
    ]
    centre_x = float(np.median([plane.centre_x_mm for plane in chosen]))
    centre_y = float(np.median([plane.centre_y_mm for plane in chosen]))
    axis = AxisLine(
        point_mm=np.array([centre_x, centre_y, 0.0], dtype=np.float64),
        direction=np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )
    axial = np.asarray([plane.axial_coordinate_mm for plane in chosen], dtype=np.float64)
    xs = np.asarray([plane.centre_x_mm for plane in chosen], dtype=np.float64)
    ys = np.asarray([plane.centre_y_mm for plane in chosen], dtype=np.float64)
    slope_x, slope_y = _tilt_slopes(axial, xs, ys)
    drift = float(np.hypot(slope_x, slope_y) * (hi - lo))
    if drift > SHAFT_DRIFT_FLAG_MM:
        flags.append("axis drift exceeds 0.05 mm over the full axial extent")
    if selected.first_plane_index <= SHAFT_TIP_PLANE_MARGIN or selected.last_plane_index > (
        INTERIOR_PLANE_COUNT - SHAFT_TIP_PLANE_MARGIN
    ):
        flags.append("selected interval is near an axial tip")
    if runner_up is not None and selected.median_radius_mm > SHAFT_HEAD_RADIUS_RATIO * runner_up.median_radius_mm:
        flags.append("selected interval radius is large relative to the runner-up")
    if any(
        interval.median_radius_mm <= selected.median_radius_mm / SHAFT_HEAD_RADIUS_RATIO
        and interval.length >= SHAFT_MIN_RUN
        for interval in intervals[1:]
    ):
        flags.append("a smaller-radius qualifying interval remains; possible head selection")
    r_max = max_axis_radius_mm(mesh.vertices_mm, axis)
    certified = not flags
    return ShaftAxisFit(
        axis=axis,
        interval=selected,
        runner_up=runner_up,
        planes=planes,
        r_max_mm=float(r_max),
        centre_drift_mm=drift,
        tilt_slope_x=slope_x,
        tilt_slope_y=slope_y,
        review_flags=tuple(flags),
        certified=certified,
    )


def _fit_plane(mesh: TriangleMesh, plane_index: int, location_mm: float) -> ShaftPlane:
    contour = largest_exterior_contour(mesh, "z", location_mm)
    if contour is None:
        return _unusable(plane_index, location_mm, "no closed exterior contour")
    try:
        samples = sample_contour_equal_arc_length(contour, SHAFT_ARC_SAMPLES)
        fit = fit_circle(samples[:, [AXIS_INDEX["x"], AXIS_INDEX["y"]]])
    except ValueError as exc:
        return _unusable(plane_index, location_mm, str(exc), contour.area_mm2, int(contour.vertices_mm.shape[0]))
    return ShaftPlane(
        plane_index=plane_index,
        axial_coordinate_mm=location_mm,
        usable=True,
        reason=None,
        centre_x_mm=fit.centre_a_mm,
        centre_y_mm=fit.centre_b_mm,
        radius_mm=fit.radius_mm,
        radial_rms_mm=fit.radial_rms_mm,
        relative_rms=fit.relative_rms,
        contour_area_mm2=contour.area_mm2,
        contour_vertices=int(contour.vertices_mm.shape[0]),
    )


def _unusable(
    plane_index: int,
    location_mm: float,
    reason: str,
    area: float | None = None,
    vertices: int | None = None,
) -> ShaftPlane:
    return ShaftPlane(
        plane_index=plane_index,
        axial_coordinate_mm=location_mm,
        usable=False,
        reason=reason,
        centre_x_mm=None,
        centre_y_mm=None,
        radius_mm=None,
        radial_rms_mm=None,
        relative_rms=None,
        contour_area_mm2=area,
        contour_vertices=vertices,
    )


def _qualifying_intervals(planes: tuple[ShaftPlane, ...]) -> list[ShaftInterval]:
    found: list[ShaftInterval] = []
    n = len(planes)
    for start in range(n):
        for end in range(start + SHAFT_MIN_RUN - 1, n):
            window = planes[start : end + 1]
            if any(not plane.usable for plane in window):
                continue
            if any(plane.relative_rms is None or plane.relative_rms > SHAFT_RELATIVE_RMS_MAX for plane in window):
                continue
            radii = np.asarray([plane.radius_mm for plane in window], dtype=np.float64)
            median_radius = float(np.median(radii))
            if median_radius <= 0.0:
                continue
            if np.any(np.abs(radii - median_radius) > SHAFT_RADIUS_RELATIVE_MAX * median_radius):
                continue
            relative = np.asarray([plane.relative_rms for plane in window], dtype=np.float64)
            found.append(
                ShaftInterval(
                    first_plane_index=window[0].plane_index,
                    last_plane_index=window[-1].plane_index,
                    length=len(window),
                    median_radius_mm=median_radius,
                    median_relative_rms=float(np.median(relative)),
                )
            )
    found.sort(
        key=lambda item: (
            -item.length,
            item.median_radius_mm,
            item.median_relative_rms,
            item.first_plane_index,
        )
    )
    # Keep only locally maximal runs so a sub-interval of a longer run is not a runner-up.
    maximal: list[ShaftInterval] = []
    for item in found:
        if any(
            other.first_plane_index <= item.first_plane_index
            and other.last_plane_index >= item.last_plane_index
            and other.length > item.length
            for other in maximal
        ):
            continue
        maximal.append(item)
    return maximal


def _tilt_slopes(axial: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    if axial.size < 2 or float(axial.max() - axial.min()) <= 0.0:
        return 0.0, 0.0
    slope_x = float(np.polyfit(axial, xs, 1)[0])
    slope_y = float(np.polyfit(axial, ys, 1)[0])
    return slope_x, slope_y

"""Deterministic least-squares circle fits in a coordinate plane."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.conventions import CIRCLE_FIT_ITERATIONS, POINT_ATOL_MM


@dataclass(frozen=True)
class CircleFit:
    centre_a_mm: float
    centre_b_mm: float
    radius_mm: float
    radial_rms_mm: float
    relative_rms: float
    algebraic_objective: float


def fit_circle(points_ab: np.ndarray) -> CircleFit:
    """Fit a circle with free centre and radius.

    An algebraic Kasa initialization is refined by a fixed number of
    Gauss-Newton steps on radial residuals. The recorded quality is the
    normalized radial RMS, not the algebraic objective.
    """

    points = np.asarray(points_ab, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 3:
        raise ValueError("circle fit requires at least three planar points")
    centre, radius, algebraic = _kasa(points)
    if not np.isfinite(radius) or radius <= POINT_ATOL_MM:
        raise ValueError("circle radius is not positive")
    centre, radius = _gauss_newton(points, centre, radius)
    if not np.isfinite(radius) or radius <= POINT_ATOL_MM:
        raise ValueError("circle radius is not positive")
    radial = np.linalg.norm(points - centre[None, :], axis=1) - radius
    rms = float(np.sqrt(np.mean(radial * radial)))
    return CircleFit(
        centre_a_mm=float(centre[0]),
        centre_b_mm=float(centre[1]),
        radius_mm=float(radius),
        radial_rms_mm=rms,
        relative_rms=float(rms / radius),
        algebraic_objective=float(algebraic),
    )


def _kasa(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    x = points[:, 0]
    y = points[:, 1]
    design = np.column_stack([x, y, np.ones(points.shape[0], dtype=np.float64)])
    rhs = -(x * x + y * y)
    solution, residuals, _, _ = np.linalg.lstsq(design, rhs, rcond=None)
    centre = np.array([-0.5 * solution[0], -0.5 * solution[1]], dtype=np.float64)
    radius_sq = float(centre @ centre - solution[2])
    if radius_sq <= 0.0:
        raise ValueError("circle radius is not positive")
    algebraic = float(residuals[0]) if residuals.size else 0.0
    return centre, float(np.sqrt(radius_sq)), algebraic


def _gauss_newton(points: np.ndarray, centre: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
    current_centre = centre.astype(np.float64, copy=True)
    current_radius = float(radius)
    for _ in range(CIRCLE_FIT_ITERATIONS):
        delta = points - current_centre[None, :]
        distance = np.linalg.norm(delta, axis=1)
        distance = np.maximum(distance, POINT_ATOL_MM)
        residual = distance - current_radius
        jacobian = np.column_stack(
            [-delta[:, 0] / distance, -delta[:, 1] / distance, -np.ones(points.shape[0])]
        )
        step, _, _, _ = np.linalg.lstsq(jacobian, -residual, rcond=None)
        current_centre = current_centre + step[:2]
        current_radius = current_radius + float(step[2])
        if float(np.linalg.norm(step)) <= 1e-15:
            break
    return current_centre, current_radius

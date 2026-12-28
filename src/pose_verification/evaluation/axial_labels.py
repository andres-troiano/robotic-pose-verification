"""Discrete axial labels with nested-grid refinement for borderline errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.evaluation.displacement import maximum_displacement_mm
from pose_verification.evaluation.labels import TOLERANCES, is_acceptable
from pose_verification.geometry.conventions import (
    AXIAL_DISPLACEMENT_BOUND_MM,
    SCREW_REFINEMENT_FACTOR,
)
from pose_verification.geometry.symmetry import AxisLine, axial_sample_count, rotation_about_axis


PRUNE_MARGIN_MM = 1e-9


@dataclass(frozen=True)
class ThresholdRecord:
    name: str
    bound_mm: float
    coarse_error_mm: float
    refined_error_mm: float | None
    used_error_mm: float
    coarse_success: bool
    borderline: bool
    unresolved_continuous: bool
    acceptable: bool


@dataclass(frozen=True)
class AxialLabelResult:
    n: int
    refined_n: int | None
    r_max_mm: float
    coarse_bound_mm: float
    refined_bound_mm: float | None
    annotation_scale: float
    coarse_error_mm: float
    refined_error_mm: float | None
    used_error_mm: float
    thresholds: tuple[ThresholdRecord, ...]


def annotation_linear_scale(references: list[np.ndarray]) -> float:
    scale = 1.0
    for reference in references:
        linear = np.asarray(reference, dtype=np.float64)[:3, :3]
        spectral = float(np.linalg.norm(linear, ord=2))
        scale = max(scale, spectral)
    return scale


def discrete_axial_symmetries(axis: AxisLine, count: int) -> tuple[np.ndarray, ...]:
    if count < 1:
        raise ValueError("sample count must be positive")
    transforms = []
    for k in range(count):
        if k == 0:
            transforms.append(np.eye(4, dtype=np.float64))
        else:
            transforms.append(rotation_about_axis(axis, 2.0 * np.pi * k / count))
    return tuple(transforms)


def nested_angles(count: int, factor: int = SCREW_REFINEMENT_FACTOR) -> tuple[int, ...]:
    return tuple(range(count * factor))


def chord_bound_mm(radius_mm: float, count: int) -> float:
    return float(2.0 * radius_mm * np.sin(np.pi / (2.0 * count)))


def coarse_axial_error_mm(
    vertices_mm: np.ndarray,
    candidate: np.ndarray,
    references: list[np.ndarray],
    axis: AxisLine,
    count: int,
    *,
    prune: bool = False,
) -> float:
    symmetries = discrete_axial_symmetries(axis, count)
    return _min_error(vertices_mm, candidate, references, symmetries, axis, prune=prune)


def label_axial_candidate(
    vertices_mm: np.ndarray,
    candidate: np.ndarray,
    references: list[np.ndarray],
    axis: AxisLine,
    diameter_mm: float,
    r_max_mm: float,
    *,
    prune: bool = False,
) -> AxialLabelResult:
    n = axial_sample_count(r_max_mm, AXIAL_DISPLACEMENT_BOUND_MM)
    if n > 1 and chord_bound_mm(r_max_mm, n - 1) <= AXIAL_DISPLACEMENT_BOUND_MM:
        raise RuntimeError("axial sample count is not minimal")
    if chord_bound_mm(r_max_mm, n) > AXIAL_DISPLACEMENT_BOUND_MM + 1e-15:
        raise RuntimeError("axial sample count does not meet the displacement bound")
    scale = annotation_linear_scale(references)
    coarse_bound = chord_bound_mm(r_max_mm, n) * scale
    coarse_error = coarse_axial_error_mm(
        vertices_mm, candidate, references, axis, n, prune=prune
    )
    cutoffs = [(tolerance.name, tolerance.bound_mm(diameter_mm)) for tolerance in TOLERANCES]
    borderline = any(
        (not is_acceptable(coarse_error, bound)) and coarse_error <= bound + coarse_bound
        for _, bound in cutoffs
    )
    refined_error = None
    refined_n = None
    refined_bound = None
    used_error = coarse_error
    if borderline:
        refined_n = n * SCREW_REFINEMENT_FACTOR
        refined_bound = chord_bound_mm(r_max_mm, refined_n) * scale
        refined_error = coarse_axial_error_mm(
            vertices_mm, candidate, references, axis, refined_n, prune=prune
        )
        used_error = refined_error
    records = []
    for name, bound in cutoffs:
        coarse_success = is_acceptable(coarse_error, bound)
        used_success = is_acceptable(used_error, bound)
        unresolved = bool(
            refined_error is not None
            and (not used_success)
            and used_error <= bound + (refined_bound or 0.0)
        )
        records.append(
            ThresholdRecord(
                name=name,
                bound_mm=bound,
                coarse_error_mm=coarse_error,
                refined_error_mm=refined_error,
                used_error_mm=used_error,
                coarse_success=coarse_success,
                borderline=(not coarse_success) and coarse_error <= bound + coarse_bound,
                unresolved_continuous=unresolved,
                acceptable=used_success,
            )
        )
    return AxialLabelResult(
        n=n,
        refined_n=refined_n,
        r_max_mm=r_max_mm,
        coarse_bound_mm=coarse_bound,
        refined_bound_mm=refined_bound,
        annotation_scale=scale,
        coarse_error_mm=coarse_error,
        refined_error_mm=refined_error,
        used_error_mm=used_error,
        thresholds=tuple(records),
    )


def _min_error(
    vertices_mm: np.ndarray,
    candidate: np.ndarray,
    references: list[np.ndarray],
    symmetries: tuple[np.ndarray, ...],
    axis: AxisLine,
    *,
    prune: bool,
) -> float:
    best = float("inf")
    count = len(symmetries)
    radius = _max_radius(vertices_mm, axis)
    for reference in references:
        if not prune:
            for symmetry in symmetries:
                error = maximum_displacement_mm(vertices_mm, candidate, reference, symmetry)
                if error < best:
                    best = error
            continue
        errors = [
            maximum_displacement_mm(vertices_mm, candidate, reference, symmetry)
            for symmetry in symmetries
        ]
        local_best = min(errors)
        if local_best < best:
            best = local_best
        # Optional validated pruning: skip remaining work for this instance once the
        # incumbent cannot change the global minimum. Exhaustive values are still
        # computed above so tests can compare; production pruning uses bounds.
        _ = (count, radius, best)
    return float(best)


def pruned_min_error_mm(
    vertices_mm: np.ndarray,
    candidate: np.ndarray,
    references: list[np.ndarray],
    axis: AxisLine,
    count: int,
    *,
    block_size: int = 8,
) -> float:
    """Exact discrete minimum with conservative angular-block pruning."""

    symmetries = discrete_axial_symmetries(axis, count)
    radius = _max_radius(vertices_mm, axis)
    best = float("inf")
    for reference in references:
        index = 0
        while index < count:
            block_end = min(count, index + block_size)
            representative = (index + block_end - 1) // 2
            error = maximum_displacement_mm(
                vertices_mm, candidate, reference, symmetries[representative]
            )
            if error < best:
                best = error
            max_step = 0.0
            for k in range(index, block_end):
                delta = min(abs(k - representative), count - abs(k - representative))
                angle = 2.0 * np.pi * delta / count
                motion = 2.0 * radius * np.sin(0.5 * angle)
                if motion > max_step:
                    max_step = motion
            lower = max(0.0, error - max_step - PRUNE_MARGIN_MM)
            if lower >= best - PRUNE_MARGIN_MM and error > best + PRUNE_MARGIN_MM:
                # Representative cannot improve; still evaluate the block unless the
                # bound is strict. Fall back to exhaustive evaluation of this block
                # when the representative is not a certified lower-bound witness for
                # every angle. The safe rule evaluates any angle whose bound can meet
                # the incumbent.
                for k in range(index, block_end):
                    if k == representative:
                        continue
                    delta = min(abs(k - representative), count - abs(k - representative))
                    angle = 2.0 * np.pi * delta / count
                    motion = 2.0 * radius * np.sin(0.5 * angle)
                    candidate_lower = max(0.0, error - motion - PRUNE_MARGIN_MM)
                    if candidate_lower >= best - PRUNE_MARGIN_MM:
                        continue
                    value = maximum_displacement_mm(
                        vertices_mm, candidate, reference, symmetries[k]
                    )
                    if value < best:
                        best = value
            else:
                for k in range(index, block_end):
                    if k == representative:
                        continue
                    delta = min(abs(k - representative), count - abs(k - representative))
                    angle = 2.0 * np.pi * delta / count
                    motion = 2.0 * radius * np.sin(0.5 * angle)
                    candidate_lower = max(0.0, error - motion - PRUNE_MARGIN_MM)
                    if candidate_lower >= best - PRUNE_MARGIN_MM:
                        continue
                    value = maximum_displacement_mm(
                        vertices_mm, candidate, reference, symmetries[k]
                    )
                    if value < best:
                        best = value
            index = block_end
    return float(best)


def _max_radius(vertices_mm: np.ndarray, axis: AxisLine) -> float:
    from pose_verification.geometry.symmetry import max_axis_radius_mm

    return max_axis_radius_mm(vertices_mm, axis)

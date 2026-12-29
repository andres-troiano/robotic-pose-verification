"""Primary symmetries of the label stage, derived from the plan and its geometry record."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, CategoryPlan
from pose_verification.datasets.robi_layout import category_layout
from pose_verification.datasets.synthetic_scenes import synthetic_geometry_record
from pose_verification.evaluation.axial_labels import (
    AxialLabelResult,
    discrete_axial_symmetries,
    label_axial_candidate,
)
from pose_verification.evaluation.displacement import (
    DisplacementMatch,
    identity_symmetry,
    match_candidate,
)
from pose_verification.geometry.conventions import (
    AXIAL_DISPLACEMENT_BOUND_MM,
    AXIS_DIRECTION,
    SCREW_REFINEMENT_FACTOR,
)
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.symmetry import (
    AxisLine,
    axial_sample_count,
    max_axis_radius_mm,
    nfold_about_axis,
    sixfold_local_y,
)
from pose_verification.protocol.certification import require_certified_geometry
from pose_verification.protocol.specification import fingerprint, require_frozen

RADIUS_ATOL_MM = 1e-9
# The matcher keeps the first of errors that differ by less than its own 1e-9 mm tolerance.
MATCH_ATOL_MM = 2e-9


@dataclass(frozen=True)
class AxialGrid:
    """The recorded screw axis with its coarse and nested refined sample counts."""

    axis: AxisLine
    r_max_mm: float
    n: int
    refined_n: int

    def __post_init__(self) -> None:
        if self.n != axial_sample_count(self.r_max_mm, AXIAL_DISPLACEMENT_BOUND_MM):
            raise ValueError("recorded screw grid does not follow from its radius")
        if self.refined_n != self.n * SCREW_REFINEMENT_FACTOR:
            raise ValueError("recorded refined screw grid is not the nested grid")

    def match(
        self,
        mesh: TriangleMesh,
        candidate: np.ndarray,
        references: list[np.ndarray],
        diameter_mm: float,
    ) -> tuple[DisplacementMatch, AxialLabelResult]:
        """Label one proposal on the recorded grids and name the matched annotation."""

        if abs(max_axis_radius_mm(mesh.vertices_mm, self.axis) - self.r_max_mm) > RADIUS_ATOL_MM:
            raise ValueError("CAD radius differs from the recorded screw radius")
        result = label_axial_candidate(
            mesh.vertices_mm, candidate, references, self.axis, diameter_mm, self.r_max_mm
        )
        samples = discrete_axial_symmetries(self.axis, result.refined_n or result.n)
        match = match_candidate(mesh, candidate, references, samples)
        if abs(match.error_mm - result.used_error_mm) > MATCH_ATOL_MM:
            raise RuntimeError("axial label and match disagree on the smallest displacement")
        return replace(match, error_mm=result.used_error_mm), result


Symmetry = tuple[np.ndarray, ...] | AxialGrid


def category_symmetries(
    plan: CategoryPlan,
    *,
    geometry: Mapping[str, object] | None = None,
    specification: Mapping[str, object] | None = None,
) -> dict[str, Symmetry]:
    """Return the primary symmetry of every planned category.

    A plan with reserved categories needs a geometry record bound to the frozen
    specification. Generated fixtures accept only the record of the generated parts.
    The twelvefold Gear sensitivity is not a primary label and is not returned.
    """

    recorded = _recorded_symmetries(plan, geometry, specification) if plan.reserved else {}
    symmetries: dict[str, Symmetry] = {}
    for category in plan.categories:
        convention = category_layout(category).symmetry
        if convention == "identity":
            symmetries[category] = identity_symmetry()
        elif convention == "sixfold_local_y":
            symmetries[category] = sixfold_local_y()
        else:
            symmetries[category] = recorded[convention]
    return symmetries


def _recorded_symmetries(
    plan: CategoryPlan,
    geometry: Mapping[str, object] | None,
    specification: Mapping[str, object] | None,
) -> dict[str, Symmetry]:
    if geometry is None or specification is None:
        raise ValueError("reserved labels require the geometry record of the active specification")
    require_frozen(specification)
    if plan.scope == SYNTHETIC_TRANSFER:
        if geometry != synthetic_geometry_record(fingerprint(specification)):
            raise ValueError("geometry record does not describe the generated parts")
    else:
        require_certified_geometry(specification, geometry)
    missing = [name for name in ("axis_transforms", "grid_sizes") if name not in geometry]
    if missing:
        raise ValueError(f"geometry record has no {missing[0]}")
    points, grid = geometry["axis_transforms"], geometry["grid_sizes"]
    eye_bolt = AxisLine(
        np.array(points["eye_bolt_point_mm"], dtype=np.float64), np.array(AXIS_DIRECTION["y"])
    )
    screw = AxisLine(
        np.array(points["chrome_screw_point_mm"], dtype=np.float64), np.array(AXIS_DIRECTION["z"])
    )
    return {
        "twofold_local_y": nfold_about_axis(eye_bolt, 2),
        "axial_shaft_local_z": AxialGrid(
            axis=screw,
            r_max_mm=float(geometry["measurements"]["chrome_screw"]["r_max_mm"]),
            n=int(grid["chrome_screw_n"]),
            refined_n=int(grid["chrome_screw_refined_n"]),
        ),
    }

"""Maximum-displacement labels derived from stored errors and diameters."""

from __future__ import annotations

from dataclasses import dataclass
import math

ABSOLUTE_TOLERANCE_MM = 2.0
RELATIVE_TOLERANCES = (0.05, 0.10, 0.15)


@dataclass(frozen=True)
class Tolerance:
    """Named inclusive displacement bound for one candidate."""

    name: str
    kind: str
    value: float

    def bound_mm(self, diameter_mm: float) -> float:
        if self.kind == "absolute_mm":
            return self.value
        if self.kind == "diameter_fraction":
            return self.value * diameter_mm
        raise ValueError(f"unknown tolerance kind: {self.kind}")


TOLERANCES = (
    Tolerance(name="2mm", kind="absolute_mm", value=ABSOLUTE_TOLERANCE_MM),
    Tolerance(name="5pct", kind="diameter_fraction", value=0.05),
    Tolerance(name="10pct", kind="diameter_fraction", value=0.10),
    Tolerance(name="15pct", kind="diameter_fraction", value=0.15),
)


def is_acceptable(displacement_mm: float, bound_mm: float) -> bool:
    """Return whether a finite displacement meets an inclusive bound."""

    if not math.isfinite(displacement_mm) or not math.isfinite(bound_mm):
        raise ValueError("displacement and bound must be finite")
    return displacement_mm <= bound_mm


def label_candidate(
    displacement_mm: float,
    diameter_mm: float,
    tolerance: Tolerance,
) -> bool:
    return is_acceptable(displacement_mm, tolerance.bound_mm(diameter_mm))

"""Read and validate the derived ROBI pilot proposal table."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import csv
import hashlib
import math
from pathlib import Path

from pose_verification.evaluation.labels import TOLERANCES, label_candidate

REQUIRED_FIELDS = (
    "category",
    "scene",
    "sensor",
    "generator",
    "source_view",
    "candidate_index0",
    "support_v10",
    "selected_v10",
    "max_displacement_sym_mm",
    "nominal_diameter_mm",
    "max_le_2mm",
    "max_le_05pct",
    "max_le_10pct",
    "max_le_15pct",
)

LABEL_FIELDS = {
    "2mm": "max_le_2mm",
    "5pct": "max_le_05pct",
    "10pct": "max_le_10pct",
    "15pct": "max_le_15pct",
}

INDEX_FIELD_NAMES = {"", "unnamed: 0", "index"}


class PilotTableError(ValueError):
    """Raised when the derived pilot table fails validation."""


@dataclass(frozen=True)
class PilotProposal:
    """One derived proposal with label-free fields and evaluation references."""

    view_key: str
    candidate_key: str
    category: str
    scene: str
    sensor: str
    generator: str
    source_view: str
    candidate_index0: int
    support_v10: float
    selected_v10: bool
    max_displacement_sym_mm: float
    nominal_diameter_mm: float
    recorded_labels: dict[str, bool]
    eligible: bool = True


@dataclass(frozen=True)
class LabelDiscrepancy:
    candidate_key: str
    tolerance: str
    recorded: bool
    recomputed: bool
    displacement_mm: float
    diameter_mm: float
    bound_mm: float


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pilot_table(path: Path) -> list[PilotProposal]:
    """Load a named-field CSV, ignoring an optional exported row index."""

    if not path.is_file():
        raise FileNotFoundError(f"pilot table not found: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise PilotTableError("pilot table has no header")
        fieldnames = _normalize_header(reader.fieldnames)
        _require_fields(fieldnames)
        proposals = [
            _parse_row(row, line_number=index)
            for index, row in enumerate(reader, start=2)
        ]

    if not proposals:
        raise PilotTableError("pilot table contains no proposals")
    _validate_unique_keys(proposals)
    return proposals


def view_inventory(proposals: Sequence[PilotProposal]) -> list[str]:
    """Return unique view keys in first-seen order."""

    seen: set[str] = set()
    inventory: list[str] = []
    for proposal in proposals:
        if proposal.view_key not in seen:
            seen.add(proposal.view_key)
            inventory.append(proposal.view_key)
    return inventory


def reconcile_recorded_labels(
    proposals: Sequence[PilotProposal],
) -> list[LabelDiscrepancy]:
    discrepancies: list[LabelDiscrepancy] = []
    tolerances = {tolerance.name: tolerance for tolerance in TOLERANCES}
    for proposal in proposals:
        for name in LABEL_FIELDS:
            tolerance = tolerances[name]
            recomputed = label_candidate(
                proposal.max_displacement_sym_mm,
                proposal.nominal_diameter_mm,
                tolerance,
            )
            recorded = proposal.recorded_labels[name]
            if recorded != recomputed:
                discrepancies.append(
                    LabelDiscrepancy(
                        candidate_key=proposal.candidate_key,
                        tolerance=name,
                        recorded=recorded,
                        recomputed=recomputed,
                        displacement_mm=proposal.max_displacement_sym_mm,
                        diameter_mm=proposal.nominal_diameter_mm,
                        bound_mm=tolerance.bound_mm(proposal.nominal_diameter_mm),
                    )
                )
    return discrepancies


def make_view_key(
    category: str,
    scene: str,
    sensor: str,
    generator: str,
    source_view: str,
) -> str:
    return "|".join((category, scene, sensor, generator, source_view))


def make_candidate_key(view_key: str, candidate_index0: int) -> str:
    return f"{view_key}|{candidate_index0}"


def _normalize_header(fieldnames: Sequence[str | None]) -> list[str]:
    normalized: list[str] = []
    for name in fieldnames:
        if name is None:
            continue
        stripped = name.strip()
        if stripped.lower() in INDEX_FIELD_NAMES:
            continue
        normalized.append(stripped)
    return normalized


def _require_fields(fieldnames: Sequence[str]) -> None:
    missing = [field for field in REQUIRED_FIELDS if field not in fieldnames]
    if missing:
        present = ", ".join(fieldnames) if fieldnames else "(none)"
        raise PilotTableError(
            "pilot table is missing required fields: "
            + ", ".join(missing)
            + f". Present fields: {present}"
        )


def _parse_row(row: Mapping[str, str | None], *, line_number: int) -> PilotProposal:
    cleaned = {
        (key.strip() if key is not None else ""): (value.strip() if value else "")
        for key, value in row.items()
        if key is None or key.strip().lower() not in INDEX_FIELD_NAMES
    }
    try:
        category = _require_text(cleaned, "category")
        scene = _require_text(cleaned, "scene")
        sensor = _require_text(cleaned, "sensor")
        generator = _require_text(cleaned, "generator")
        source_view = _require_text(cleaned, "source_view")
        candidate_index0 = _parse_index(cleaned.get("candidate_index0", ""), "candidate_index0")
        support_v10 = _parse_support(cleaned.get("support_v10", ""))
        selected_v10 = _parse_bool(cleaned.get("selected_v10", ""), "selected_v10")
        displacement = _parse_displacement(cleaned.get("max_displacement_sym_mm", ""))
        diameter = _parse_diameter(cleaned.get("nominal_diameter_mm", ""))
        recorded_labels = {
            name: _parse_bool(cleaned.get(field, ""), field)
            for name, field in LABEL_FIELDS.items()
        }
    except PilotTableError as exc:
        raise PilotTableError(f"line {line_number}: {exc}") from exc

    view_key = make_view_key(category, scene, sensor, generator, source_view)
    return PilotProposal(
        view_key=view_key,
        candidate_key=make_candidate_key(view_key, candidate_index0),
        category=category,
        scene=scene,
        sensor=sensor,
        generator=generator,
        source_view=source_view,
        candidate_index0=candidate_index0,
        support_v10=support_v10,
        selected_v10=selected_v10,
        max_displacement_sym_mm=displacement,
        nominal_diameter_mm=diameter,
        recorded_labels=recorded_labels,
        eligible=True,
    )


def _require_text(row: Mapping[str, str], field: str) -> str:
    value = row.get(field, "")
    if value == "":
        raise PilotTableError(f"missing value for {field}")
    return value


def _parse_index(value: str, field: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise PilotTableError(f"{field} must be an integer") from exc
    if number < 0:
        raise PilotTableError(f"{field} must be nonnegative")
    return number


def _parse_support(value: str) -> float:
    number = _parse_finite(value, "support_v10")
    if number < 0.0 or number > 1.0:
        raise PilotTableError("support_v10 must be in [0, 1]")
    return number


def _parse_displacement(value: str) -> float:
    number = _parse_finite(value, "max_displacement_sym_mm")
    if number < 0.0:
        raise PilotTableError("max_displacement_sym_mm must be nonnegative")
    return number


def _parse_diameter(value: str) -> float:
    number = _parse_finite(value, "nominal_diameter_mm")
    if number <= 0.0:
        raise PilotTableError("nominal_diameter_mm must be positive")
    return number


def _parse_finite(value: str, field: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise PilotTableError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise PilotTableError(f"{field} must be a finite number")
    return number


def _parse_bool(value: str, field: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes"}:
        return True
    if normalized in {"0", "false", "f", "no"}:
        return False
    raise PilotTableError(f"{field} must be a boolean")


def _validate_unique_keys(proposals: Iterable[PilotProposal]) -> None:
    candidate_keys: set[str] = set()
    for proposal in proposals:
        if proposal.candidate_key in candidate_keys:
            raise PilotTableError(f"duplicate candidate key: {proposal.candidate_key}")
        candidate_keys.add(proposal.candidate_key)

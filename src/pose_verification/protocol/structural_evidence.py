"""Decide which structural checks measured under the preceding version may be reused.

The decision reads stored records only. It opens no scene, archive or mesh and never
renders. Original evidence keeps its own identity; the result is a separate record for
the active version, and it certifies no gate by itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from pose_verification.datasets.robi_inventory import PILOT_SCENES
from pose_verification.evaluation.renderer_parity import planned_target_scenes
from pose_verification.protocol import preflight
from pose_verification.protocol.certification import (
    GEOMETRY_SETTINGS,
    REQUIRED_CATEGORIES,
    certification_fingerprint,
    require_rebound_geometry,
)
from pose_verification.protocol.freeze import HISTORICAL_LOCKS
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    REFERENCE_RENDERER_FINGERPRINT,
    REFERENCE_RENDERER_VERSION,
    REUSABLE_STRUCTURAL_CHECKS,
    TRANSFER_TARGETS,
    fingerprint,
    lookup,
    packaged_reference_renderer_specification,
    require_frozen,
)
from pose_verification.rendering.qualification import packaged_hashes

COMPATIBILITY_SCHEMA = "structural_evidence_compatibility"
REUSABLE = "reusable"
REUSABLE_AFTER_INPUT_CHECK = "reusable_after_input_check"
UNVERIFIED = "unverified"

# The only preflight outputs read here. The row-level inventory files are never opened.
PREFLIGHT_FILES = (
    "preflight.json",
    "resources.json",
    "source_identity.json",
    "inventory_reconciliation.json",
    "frame_alignment.json",
    "shared_arrangements.json",
    "visibility_encoding.json",
)
RUN_MANIFEST = "run_manifest.json"
GEOMETRY_RECORD = "geometry_certification.json"
ORIGINAL_LOCK = "lock_manifest.json"

# Written before the reserved scenes were read, and reported with this hash at that time.
RUN_MANIFEST_SHA256 = "a5cb5c3655f57ce288950612086790d4721085f8cdb31ad7b434337f86d8760f"
# Code of the original run that its lock did not cover.
RECORDED_BY_RUN = "recorded by the run manifest before the measurement"
UNLOCKED_CODE = {
    "protocol/preflight.py": (
        "1593a6c81d47b52ffc8056868900a6bdb8a84a97196b26d40aec358fa14a698c",
        RECORDED_BY_RUN,
    ),
    "cli/preflight_transfer.py": (
        "6022b66e3559edcee4707ab026b4994b73826c28ef48013c3acb1dac08755973",
        RECORDED_BY_RUN,
    ),
    "datasets/visibility.py": (
        "8821044746ee8f8c76c70c5ffe02e9a87353f06b4cf4224adc9ed64b55f2922d",
        RECORDED_BY_RUN,
    ),
    "datasets/robi_layout.py": (
        "3d23a1be3d8a4bb2d6949626771080b0b8e82a83c6cf31840a34d271944fe7f5",
        "recorded by the report and source revision; the run manifest holds an earlier hash",
    ),
}
# Imported by the preflight, but compared by value or validated again instead of by bytes.
REEVALUATED_CODE = {
    "protocol/specification.py": "its settings are compared by value between both versions",
    "protocol/certification.py": "the geometry record is validated again for this version",
}

_ENTRY = (
    "cli/preflight_transfer.py",
    "protocol/preflight.py",
    "datasets/archives.py",
    "datasets/robi.py",
    "datasets/robi_inventory.py",
    "datasets/robi_layout.py",
    "evaluation/labels.py",
)
_SCENES = (
    *_ENTRY,
    "datasets/robi_scene.py",
    "geometry/camera.py",
    "geometry/mesh.py",
    "geometry/transforms.py",
)
_GEOMETRY = (
    "evaluation/axial_labels.py",
    "evaluation/displacement.py",
    "evaluation/labels.py",
    "geometry/circles.py",
    "geometry/contours.py",
    "geometry/conventions.py",
    "geometry/headed_shaft.py",
    "geometry/mesh.py",
    "geometry/sampling.py",
    "geometry/sections.py",
    "geometry/shaft.py",
    "geometry/surface.py",
    "geometry/surface_symmetry.py",
    "geometry/symmetry.py",
    "geometry/transforms.py",
)
_LISTED_DATA = ("data.sensor", "data.generator", "data.scenes", "data.categories", "folds.plan")


@dataclass(frozen=True)
class Dependencies:
    """What one check was computed from, and what must be compared before relying on it."""

    evidence: tuple[str, ...]
    code: tuple[str, ...]
    settings: tuple[str, ...]
    inputs: tuple[str, ...] = ()


DEPENDENCIES = {
    "source_identity": Dependencies(
        evidence=("source_identity.json",),
        code=_ENTRY,
        settings=(
            "data.cad_archive_sha256",
            "data.camera_calibration",
            "data.categories",
            "folds.plan",
        ),
        inputs=("archives", "CAD members", "camera calibration"),
    ),
    "inventory_reconciliation": Dependencies(
        evidence=("inventory_reconciliation.json",),
        code=_SCENES,
        settings=(
            *_LISTED_DATA,
            "ledger",
            "geometry.camera_policy",
            "geometry.ppf_policy",
            "geometry.depth",
        ),
        inputs=("view lists", "depth", "camera metadata", "PPF proposals"),
    ),
    "axis_measurement": Dependencies(
        evidence=(GEOMETRY_RECORD, "source_identity.json"),
        code=_GEOMETRY,
        settings=GEOMETRY_SETTINGS,
    ),
    "screw_sampling": Dependencies(
        evidence=(GEOMETRY_RECORD, "source_identity.json"),
        code=_GEOMETRY,
        settings=GEOMETRY_SETTINGS,
    ),
    "frame_alignment": Dependencies(
        evidence=("frame_alignment.json",),
        code=(*_SCENES, "evaluation/alignment.py", "rendering/depth.py"),
        settings=(
            *_LISTED_DATA,
            "data.camera_calibration",
            "geometry.units",
            "geometry.frame_convention",
            "geometry.object_to_camera",
            "geometry.camera_policy",
            "geometry.ppf_policy",
            "geometry.annotation_policy",
            "geometry.generic_inverse_policy",
            "geometry.camera_inversion",
            "geometry.depth",
            "geometry.mesh",
            "geometry.renderer.near_z_mm",
            "geometry.alignment_check",
            "geometry.alignment_check_view",
        ),
        inputs=(
            "view lists",
            "depth",
            "camera metadata",
            "annotations",
            "PPF proposals",
            "CAD members",
            "camera calibration",
        ),
    ),
    "shared_arrangements": Dependencies(
        evidence=("shared_arrangements.json",),
        code=_SCENES,
        settings=(*_LISTED_DATA, "ledger.physical_scene"),
        inputs=(
            "view lists",
            "depth",
            "camera metadata",
            "annotations",
            "the same files of both development categories",
        ),
    ),
    "visibility_encoding": Dependencies(
        evidence=("visibility_encoding.json",),
        code=(*_SCENES, "datasets/visibility.py"),
        settings=(*_LISTED_DATA, "evaluation.diagnostic_bins.annotation_visibility"),
        inputs=("view lists", "camera metadata", "annotations"),
    ),
}


@dataclass(frozen=True)
class StoredRecord:
    """The hash and content of one stored JSON file. Both are ``None`` if it is unusable."""

    sha256: str | None
    payload: dict | None
    modified_ns: int | None = None


@dataclass(frozen=True)
class Origin:
    """Identities under which the reused evidence was measured."""

    lock_sha256: str = HISTORICAL_LOCKS[REFERENCE_RENDERER_VERSION]
    run_manifest_sha256: str = RUN_MANIFEST_SHA256


def read_record(path: Path) -> StoredRecord:
    path = Path(path)
    try:
        content = path.read_bytes()
        payload = json.loads(content)
        modified = path.stat().st_mtime_ns
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return StoredRecord(None, None)
    if not isinstance(payload, dict):
        return StoredRecord(None, None)
    return StoredRecord(hashlib.sha256(content).hexdigest(), payload, modified)


def read_original_evidence(
    *, preflight_dir: Path, run_manifest: Path, geometry_record: Path, original_lock: Path
) -> dict[str, StoredRecord]:
    """Read the stored records of the original measurement. Nothing else is opened."""

    return {
        **{name: read_record(Path(preflight_dir) / name) for name in PREFLIGHT_FILES},
        RUN_MANIFEST: read_record(run_manifest),
        GEOMETRY_RECORD: read_record(geometry_record),
        ORIGINAL_LOCK: read_record(original_lock),
    }


def evidence_digests(evidence: Mapping[str, StoredRecord]) -> dict[str, str]:
    """Return the digests that a lock binds, or refuse incomplete evidence."""

    absent = [name for name, record in evidence.items() if record.sha256 is None]
    if absent:
        raise ValueError(f"original evidence is missing or unreadable: {absent[0]}")
    return {name: record.sha256 for name, record in evidence.items()}


def build_compatibility_record(
    evidence: Mapping[str, StoredRecord],
    *,
    specification: Mapping[str, object],
    lock: Mapping[str, object],
    lock_sha256: str,
    geometry_record: Mapping[str, object],
    geometry_sha256: str,
    origin: Origin = Origin(),
    current_code: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Decide the reuse of each structural check for the active version."""

    require_frozen(specification)
    code = {name for item in DEPENDENCIES.values() for name in item.code}
    current = packaged_hashes(tuple(sorted(code))) if current_code is None else current_code
    shared = _origin_problems(evidence, lock, origin)
    original_code = _original_code(evidence)
    checks = []
    for condition in REUSABLE_STRUCTURAL_CHECKS:
        needs = DEPENDENCIES[condition]
        problems = [
            *shared,
            *_evidence_problems(condition, evidence, lock, specification),
            *_code_problems(needs.code, original_code, current),
            *_setting_problems(condition, needs.settings, specification),
        ]
        if condition in ("axis_measurement", "screw_sampling"):
            problems += _geometry_problems(
                evidence, geometry_record, geometry_sha256, lock, specification
            )
        if problems:
            status = UNVERIFIED
        else:
            status = REUSABLE_AFTER_INPUT_CHECK if needs.inputs else REUSABLE
        checks.append(
            {
                "condition": condition,
                "status": status,
                "problems": problems,
                "evidence": {name: evidence[name].sha256 for name in needs.evidence},
                "unchanged_code": {name: current.get(name) for name in needs.code},
                "unchanged_settings": list(needs.settings),
                "inputs_to_check_before_use": list(needs.inputs),
            }
        )
    source = evidence["source_identity.json"]
    return {
        "schema": COMPATIBILITY_SCHEMA,
        "specification_fingerprint": fingerprint(specification),
        "lock_sha256": lock_sha256,
        "geometry_record_sha256": geometry_sha256,
        "validator_sha256": packaged_hashes(
            ("protocol/preflight.py", "protocol/structural_evidence.py")
        ),
        "origin": {
            "specification_version": REFERENCE_RENDERER_VERSION,
            "specification_fingerprint": REFERENCE_RENDERER_FINGERPRINT,
            "lock_sha256": evidence[ORIGINAL_LOCK].sha256,
            "run_manifest_sha256": evidence[RUN_MANIFEST].sha256,
            "geometry_record_sha256": evidence[GEOMETRY_RECORD].sha256,
            "evidence_sha256": {name: evidence[name].sha256 for name in PREFLIGHT_FILES},
            "evidence_digest_basis": (
                "computed after the measurement; the run recorded no digest of its outputs"
            ),
            "input_archives": _original_archives(source.payload),
            "run_manifest_modified_ns": evidence[RUN_MANIFEST].modified_ns,
            "unlocked_code": {
                name: {"sha256": digest, "basis": basis}
                for name, (digest, basis) in UNLOCKED_CODE.items()
            },
        },
        "reevaluated_code": dict(REEVALUATED_CODE),
        "checks": checks,
        "limitation": (
            "the original run hashed its archives, CAD and calibration, not each extracted file; "
            "the later input check must compare every extracted file with its archive, require "
            "development and calibration files to be strictly older than the original run manifest, "
            "and for the five reserved categories of this reviewed historical run require "
            "modification and change times strictly earlier than its reviewed first-read limit of "
            "1798500492820703775 ns; it keeps the count of files not older than the manifest and "
            "cannot prove that equal files with older times were not changed and restored or that "
            "the clock was not set back"
        ),
        "certifies_gates": False,
        "authorizes_outer_run": False,
    }


def _original_archives(source: dict | None) -> dict[str, str]:
    if source is None:
        return {}
    captures = source.get("capture_archives") or {}
    found = {name: (captures.get(name) or {}).get("sha256") for name in TRANSFER_TARGETS}
    found["ppf"] = (source.get("ppf_source_archive") or {}).get("sha256")
    found["cad"] = (source.get("cad_archive") or {}).get("sha256")
    return found


def _origin_problems(
    evidence: Mapping[str, StoredRecord], lock: Mapping[str, object], origin: Origin
) -> list[str]:
    """Check that the evidence belongs to one measured transfer run of the original version."""

    absent = [
        f"original evidence is missing or unreadable: {name}"
        for name, record in evidence.items()
        if record.payload is None
    ]
    if absent:
        return absent
    report, resources = (evidence[name].payload for name in ("preflight.json", "resources.json"))
    manifest, original = evidence[RUN_MANIFEST], evidence[ORIGINAL_LOCK]
    geometry = evidence[GEOMETRY_RECORD]
    expected = (
        ("original lock", original.sha256, origin.lock_sha256),
        ("run manifest", manifest.sha256, origin.run_manifest_sha256),
        ("run manifest lock", manifest.payload.get("lock_sha256"), original.sha256),
        ("run manifest geometry record", manifest.payload.get("geometry_sha256"), geometry.sha256),
        ("run manifest scope", manifest.payload.get("transfer_scope_categories"), list(TRANSFER_TARGETS)),
        (
            "run geometry fingerprint",
            resources.get("geometry_record_fingerprint"),
            certification_fingerprint(geometry.payload),
        ),
        ("preflight schema", report.get("schema"), preflight.PREFLIGHT_SCHEMA),
        ("preflight scope", report.get("scope"), "transfer"),
        ("preflight evidence kind", report.get("evidence_kind"), "measured"),
        ("preflight transfer flag", report.get("real_transfer_check"), True),
        ("preflight categories", report.get("categories"), list(TRANSFER_TARGETS)),
        *(
            (f"{name} specification", record.get("specification_fingerprint"), REFERENCE_RENDERER_FINGERPRINT)
            for name, record in (
                ("run manifest", manifest.payload),
                ("preflight", report),
                ("resources", resources),
                ("geometry record", geometry.payload),
            )
        ),
        (
            "original lock specification",
            (original.payload.get("specification") or {}).get("fingerprint"),
            REFERENCE_RENDERER_FINGERPRINT,
        ),
        (
            "installed versions",
            (original.payload.get("dependencies") or {}).get("installed"),
            lock["dependencies"]["installed"],
        ),
    )
    problems = [f"{label} differs from the original run" for label, found, want in expected if found != want]
    recorded = manifest.payload.get("implementation_hashes_before_reserved_inspection") or {}
    for name, (digest, basis) in UNLOCKED_CODE.items():
        if basis == RECORDED_BY_RUN and recorded.get(f"src/pose_verification/{name}") != digest:
            problems.append(f"run manifest differs on {name}")
    return problems


def _original_code(evidence: Mapping[str, StoredRecord]) -> dict[str, str]:
    locked = (evidence[ORIGINAL_LOCK].payload or {}).get("source") or {}
    prefix = "src/pose_verification/"
    return {
        **{name.removeprefix(prefix): digest for name, digest in locked.items()},
        **{name: digest for name, (digest, _basis) in UNLOCKED_CODE.items()},
    }


def _code_problems(
    names: tuple[str, ...], original: Mapping[str, str], current: Mapping[str, str]
) -> list[str]:
    problems = []
    for name in names:
        if name not in original:
            problems.append(f"original identity is unknown: {name}")
        elif current.get(name) != original[name]:
            problems.append(f"code changed since the measurement: {name}")
    return problems


def _setting_problems(
    condition: str, names: tuple[str, ...], specification: Mapping[str, object]
) -> list[str]:
    base = packaged_reference_renderer_specification()
    problems = [
        f"setting changed since the measurement: {name}"
        for name in names
        if lookup(base, name) != lookup(specification, name)
    ]
    criteria = [
        next(item for item in spec["preflight_conditions"] if item["condition"] == condition)
        for spec in (base, specification)
    ]
    if criteria[0] != criteria[1]:
        problems.append("acceptance condition changed since the measurement")
    if condition == "frame_alignment" and (
        lookup(specification, "geometry.renderer.reference.implementation")
        != lookup(base, "geometry.renderer.implementation")
    ):
        problems.append("joint alignment no longer uses the original renderer")
    return problems


def _geometry_problems(
    evidence: Mapping[str, StoredRecord],
    record: Mapping[str, object],
    record_sha256: str,
    lock: Mapping[str, object],
    specification: Mapping[str, object],
) -> list[str]:
    source = evidence[GEOMETRY_RECORD]
    run_source = evidence["source_identity.json"].payload
    if source.payload is None or run_source is None:
        return []
    seen = (run_source.get("geometry_record") or {}).get("cad") or {}
    certified = source.payload.get("cad") or {}
    for category in REQUIRED_CATEGORIES:
        pair = [
            {name: (item.get(category) or {}).get(name) for name in ("member", "sha256")}
            for item in (seen, certified)
        ]
        if pair[0] != pair[1] or None in pair[0].values():
            return [f"the original run saw another CAD identity for {category}"]
    if lock["geometry_instance"]["sha256"] != record_sha256:
        return ["geometry record differs from the locked one"]
    try:
        require_rebound_geometry(record, source.payload, source.sha256, specification)
    except ValueError as exc:
        return [str(exc)]
    return []


def _evidence_problems(
    condition: str,
    evidence: Mapping[str, StoredRecord],
    lock: Mapping[str, object],
    specification: Mapping[str, object],
) -> list[str]:
    """Check integrity, the original gate and the content and coverage of one check."""

    names = DEPENDENCIES[condition].evidence
    if any(evidence[name].payload is None for name in ("preflight.json", *names)):
        return []  # Already reported for the whole run.
    digests = lock["structural_evidence"]["digests"]
    problems = [
        f"evidence differs from the locked digest: {name}"
        for name in ("preflight.json", *names)
        if evidence[name].sha256 != digests.get(name)
    ]
    payload = evidence[names[0]].payload
    source = evidence["source_identity.json"].payload or {}
    stored = [
        gate
        for gate in evidence["preflight.json"].payload.get("gates") or []
        if gate.get("condition") == condition
    ]
    if len(stored) != 1 or stored[0].get("status") != "passed":
        return [*problems, "the original gate did not pass"]
    try:
        derived = _derive_gate(condition, payload, source)
        problems += _CONTENT_CHECKS[condition](payload, specification)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        return [*problems, f"evidence is incomplete: {type(exc).__name__} {exc}"]
    if {"condition": condition, "scope": "transfer", **derived} != stored[0]:
        problems.append("the original gate does not follow from its evidence")
    return problems


def _derive_gate(condition: str, payload: dict, source: dict) -> dict[str, object]:
    """Apply the original gate rules to the stored evidence. They read no other input."""

    if condition == "source_identity":
        return preflight._source_gate(payload, "transfer", "measured")
    if condition == "inventory_reconciliation":
        return preflight._inventory_gate({"reconciliation": payload}, "transfer", "measured")
    if condition == "frame_alignment":
        return preflight._alignment_gate(payload, "transfer", "measured")
    if condition == "shared_arrangements":
        return preflight._shared_gate(payload, "transfer", "measured")
    if condition == "visibility_encoding":
        return preflight._visibility_gate(payload, "transfer", "measured")
    return preflight._geometry_gate(
        condition, source, payload, packaged_reference_renderer_specification()
    )


def _source_content(payload: dict, specification: Mapping[str, object]) -> list[str]:
    data = specification["data"]
    captures, members = payload["capture_archives"], payload["cad_members"]
    valid = (
        payload["complete"] is True
        and not payload["issues"]
        and payload["cad_archive"]["sha256"] == data["cad_archive_sha256"]
        and payload["camera_calibration"]["sha256"] == data["camera_calibration"]["sha256"]
        and set(captures) == set(members) == set(TRANSFER_TARGETS)
        and all(_is_digest(captures[name]["sha256"]) for name in TRANSFER_TARGETS)
        and all(members[name]["matches_expected"] is True for name in TRANSFER_TARGETS)
        and _is_digest(payload["ppf_source_archive"]["sha256"])
    )
    return [] if valid else ["source identities are incomplete"]


def _inventory_content(payload: dict, specification: Mapping[str, object]) -> list[str]:
    observed = payload["observed"]
    fields = ("scenes", "views", "proposals", "empty_lists")
    counts = {
        name: {field: observed["by_category"][name][field] for field in fields}
        for name in TRANSFER_TARGETS
    }
    expected = {
        name: {field: specification["data"]["categories"][name]["inventory"][field] for field in fields}
        for name in TRANSFER_TARGETS
    }
    faults = ("missing", "extra", "duplicate", "unreadable", "failures")
    valid = (
        payload["status"] == "passed"
        and payload["mismatches"] == []
        and set(observed["by_category"]) == set(TRANSFER_TARGETS)
        and counts == expected
        and not any(observed[name] for name in faults)
    )
    return [] if valid else ["inventory does not cover the recorded census"]


def _alignment_content(payload: dict, specification: Mapping[str, object]) -> list[str]:
    planned = [f"{name}|{scene}" for name, scene in planned_target_scenes(specification)]
    problems = []
    if sorted(item["scene"] for item in payload["scenes"]) != sorted(planned):
        problems.append("alignment does not cover every planned scene once")
    if payload["n_scenes"] != len(planned) or payload["n_failed"] != 0:
        problems.append("alignment counts differ from the planned scenes")
    if payload["rule"] != specification["geometry"]["alignment_check_view"]:
        problems.append("alignment used another view rule")
    if not all(
        item["status"] == "passed"
        and item["annotation_convention"] == "object_to_world"
        and item["inverted_control_worse"] is True
        and item["prediction_check"] in ("passed", "skipped_empty_or_invalid")
        and item["view_key"].startswith(item["scene"] + "|")
        for item in payload["scenes"]
    ):
        problems.append("a scene did not pass alignment with the inverted control")
    return problems


def _shared_content(payload: dict, _specification: Mapping[str, object]) -> list[str]:
    covered = {
        (category, item["scene_number"])
        for item in payload["matching_scene_numbers"]
        for category in item["categories"]
    }
    planned = {(category, scene) for category in ALL_CATEGORIES for scene in PILOT_SCENES}
    problems = []
    if covered != planned or payload["n_scenes"] != len(planned):
        problems.append("grouping does not cover every development and reserved scene")
    if payload["fold_conflicts"] or payload["issues"] or payload["similarity_threshold"] is not None:
        problems.append("grouping has conflicts, issues or another rule")
    return problems


def _visibility_content(payload: dict, specification: Mapping[str, object]) -> list[str]:
    categories = specification["data"]["categories"]
    views = sum(categories[name]["inventory"]["views"] for name in TRANSFER_TARGETS)
    valid = (
        payload["status"] == "passed"
        and payload["views_checked"] == views
        and payload["records_checked"] > 0
        and payload["n_issues"] == 0
        and payload["issues"] == []
    )
    return [] if valid else ["visibility does not cover every listed view"]


def _axis_content(payload: dict, _specification: Mapping[str, object]) -> list[str]:
    needed = ("eye_bolt_point_mm", "chrome_screw_point_mm", "gear_axis", "gear_point_mm")
    absent = [name for name in needed if payload["axis_transforms"].get(name) is None]
    return [f"axis is not recorded: {name}" for name in absent]


def _sampling_content(payload: dict, specification: Mapping[str, object]) -> list[str]:
    grid = payload["grid_sizes"]
    factor = specification["symmetry"]["conventions"]["axial_shaft_local_z"]["refinement_factor"]
    screw = payload["measurements"]["chrome_screw"]
    valid = (
        grid["chrome_screw_n"] == screw["n"] > 0
        and grid["chrome_screw_refined_n"] == factor * grid["chrome_screw_n"]
        and screw["r_max_mm"] > 0
    )
    return [] if valid else ["screw sampling is inconsistent"]


_CONTENT_CHECKS = {
    "source_identity": _source_content,
    "inventory_reconciliation": _inventory_content,
    "axis_measurement": _axis_content,
    "screw_sampling": _sampling_content,
    "frame_alignment": _alignment_content,
    "shared_arrangements": _shared_content,
    "visibility_encoding": _visibility_content,
}


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64

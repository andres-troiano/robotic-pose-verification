"""Structural transfer-data preflight without reconstruction or outcomes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi import make_candidate_key
from pose_verification.datasets.robi_inventory import (
    PILOT_GENERATOR,
    PILOT_SCENES,
    PILOT_SENSOR,
    ViewSpec,
)
from pose_verification.datasets.robi_layout import (
    ROBI_LAYOUTS,
    category_layout,
    layout_view_paths,
    listed_layout_inventory,
)
from pose_verification.datasets.robi_scene import (
    load_camera_pose_only,
    load_pose_table,
    pose_names_follow_numeric_order,
)
from pose_verification.datasets.visibility import load_visibility_records
from pose_verification.evaluation.alignment import verify_object_to_world_convention
from pose_verification.geometry.camera import load_camera_yaml, load_depth_png
from pose_verification.geometry.mesh import load_stl_mm
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    PPF_POLICY_ORIENTED,
    check_camera_transform,
    check_ppf_transform,
    check_rigid_transform,
    invert_camera_pose,
)
from pose_verification.protocol.certification import require_certified_geometry
from pose_verification.protocol.specification import (
    DEVELOPMENT_CATEGORIES,
    TRANSFER_TARGETS,
    fingerprint,
    require_frozen,
    validate_specification,
)

RESERVED_CAPTURE_ARCHIVES = {
    "chrome_screw": "Chrome_screw.zip",
    "din_connector": "DIN_connector.zip",
    "d_sub_connector": "DSub_connector.zip",
    "eye_bolt": "Eye_bolt.zip",
    "gear": "Gear.zip",
}
PPF_SOURCE_ARCHIVE = "Baseline_results.zip"

PREFLIGHT_SCHEMA = "transfer_preflight_v1"
SCOPES = ("development", "transfer", "synthetic")
EVIDENCE_KINDS = ("measured", "synthetic")
OUTCOME_COLUMN_MARKERS = (
    "outcome",
    "winner",
    "acceptable",
    "rank",
    "label",
    "score",
    "support",
)
LEDGER_VIEW_COLUMNS = ("view_key", "category", "scene", "view", "n_candidates", "empty")
LEDGER_CANDIDATE_COLUMNS = (
    "view_key",
    "candidate_key",
    "candidate_index0",
    "valid_transform",
    "transform_reasons",
)
FORBIDDEN_LEDGER_FILES = (
    "references.csv",
    "summary.json",
    "fitting_eligible_index.json",
)
DEVELOPMENT_GRAM_CENSUS = {
    "scenes": 18,
    "listed_views": 1392,
    "admitted_views": 1387,
    "excluded_views": 5,
    "empty_lists": 2,
    "original_proposals": 27677,
    "admitted_proposals": 27582,
    "invalid_admitted_proposals": 2,
    "valid_admitted_proposals": 27580,
}
RESERVED_SOURCE_CENSUS = {
    "scenes": 45,
    "listed_views": 3480,
    "original_proposals": 251219,
    "empty_lists": 24,
}


def categories_for_scope(scope: str) -> tuple[str, ...]:
    if scope == "development":
        return DEVELOPMENT_CATEGORIES
    if scope == "transfer":
        return TRANSFER_TARGETS
    if scope == "synthetic":
        return DEVELOPMENT_CATEGORIES + TRANSFER_TARGETS
    raise ValueError(f"unknown preflight scope: {scope}")


def validate_preflight_request(
    *,
    specification: Mapping[str, object],
    scope: str,
    evidence_kind: str,
    root: Path,
    output_dir: Path,
    claim_real_transfer: bool = False,
) -> dict[str, object]:
    """Validate scope and identities before any scene file is read."""

    if scope not in SCOPES:
        raise ValueError(f"unknown preflight scope: {scope}")
    if evidence_kind not in EVIDENCE_KINDS:
        raise ValueError(f"unknown evidence kind: {evidence_kind}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"refusing to overwrite {output_dir}")
    validated = validate_specification(specification)
    require_frozen(validated)
    if claim_real_transfer and (scope != "transfer" or evidence_kind != "measured"):
        raise ValueError(
            "development or synthetic evidence cannot be claimed as a real transfer check"
        )
    if scope == "transfer" and evidence_kind == "measured":
        _refuse_development_root_as_transfer(root)
    return {
        "scope": scope,
        "evidence_kind": evidence_kind,
        "categories": list(
            TRANSFER_TARGETS if scope == "transfer" else categories_for_scope(scope)
            if scope != "synthetic"
            else _present_categories(root)
        ),
        "specification_fingerprint": fingerprint(validated),
        "real_transfer_check": bool(scope == "transfer" and evidence_kind == "measured"),
        "outer_execution": "blocked",
        "training_permission": False,
        "authorizes_outer_run": False,
    }


def run_preflight(
    *,
    specification: Mapping[str, object],
    root: Path,
    output_dir: Path,
    scope: str,
    evidence_kind: str,
    geometry_record: Mapping[str, object] | None = None,
    cad_identities: Mapping[str, Mapping[str, str]] | None = None,
    ledger_dir: Path | None = None,
    claim_real_transfer: bool = False,
    cad_archive: Path | None = None,
    camera_path: Path | None = None,
) -> dict[str, object]:
    """Run the structural preflight and write private evidence."""

    request = validate_preflight_request(
        specification=specification,
        scope=scope,
        evidence_kind=evidence_kind,
        root=root,
        output_dir=output_dir,
        claim_real_transfer=claim_real_transfer,
    )
    categories = tuple(request["categories"])
    if not categories:
        raise ValueError("no categories are available for this preflight scope")
    _refuse_reserved_scene_reads(scope, categories)
    output_dir.mkdir(parents=True, exist_ok=True)

    spec = validate_specification(specification)
    camera_file = camera_path or (root / "toolkit" / "cam" / "Ensenso_DEPTH.yml")
    archive = cad_archive or (root / "archives" / "_CAD_models.zip")
    gates = {
        item["condition"]: {
            "condition": item["condition"],
            "status": "pending",
            "scope": scope,
            "evidence": [],
            "outstanding": [],
        }
        for item in spec["preflight_conditions"]
    }

    source = _check_source_identity(
        spec=spec,
        root=root,
        categories=categories,
        evidence_kind=evidence_kind,
        cad_identities=cad_identities or {},
        cad_archive=archive,
        camera_path=camera_file,
        geometry_record=geometry_record,
        scope=scope,
    )
    _write_json(output_dir / "source_identity.json", source)
    gates["source_identity"].update(_source_gate(source, scope, evidence_kind))
    gates["axis_measurement"].update(_geometry_gate("axis_measurement", source, geometry_record, spec))
    gates["screw_sampling"].update(_geometry_gate("screw_sampling", source, geometry_record, spec))

    inventory = _check_inventory(
        spec=spec,
        root=root,
        categories=categories,
        scope=scope,
        evidence_kind=evidence_kind,
        camera_path=camera_file,
    )
    _write_json(output_dir / "inventory.json", inventory["ledger"])
    _write_json(output_dir / "inventory_reconciliation.json", inventory["reconciliation"])
    _write_json(output_dir / "exclusions.json", inventory["exclusions"])
    _write_json(output_dir / "invalid_proposals.json", inventory["invalid_proposals"])
    gates["inventory_reconciliation"].update(
        _inventory_gate(inventory, scope, evidence_kind)
    )

    alignment = _check_frame_alignment(
        root=root,
        categories=categories,
        inventory=inventory,
        camera_path=camera_file,
        evidence_kind=evidence_kind,
        spec=spec,
    )
    _write_json(output_dir / "frame_alignment.json", alignment)
    gates["frame_alignment"].update(_alignment_gate(alignment, scope, evidence_kind))

    shared = _check_shared_arrangements(
        root=root,
        categories=_grouping_categories(scope, categories, root),
        inventory=inventory,
        spec=spec,
    )
    _write_json(output_dir / "shared_arrangements.json", shared)
    gates["shared_arrangements"].update(_shared_gate(shared, scope, evidence_kind))

    visibility = _check_visibility_encoding(
        root=root,
        categories=categories,
        inventory=inventory,
    )
    _write_json(output_dir / "visibility_encoding.json", visibility)
    gates["visibility_encoding"].update(_visibility_gate(visibility, scope, evidence_kind))

    ledger_comparison = None
    if ledger_dir is not None:
        ledger_comparison = compare_development_ledger(inventory["ledger"], ledger_dir)
        _write_json(output_dir / "ledger_comparison.json", ledger_comparison)

    gates["isolated_reconstruction"] = {
        "condition": "isolated_reconstruction",
        "status": "pending",
        "scope": scope,
        "evidence": [
            "this preflight stores labels apart from checks and emits no outcome summaries",
            "development reconstruction commands still write outcome summaries",
        ],
        "outstanding": [
            "implement isolated reconstruction for the reserved categories",
            "keep reconstruction outputs free of outcome summaries",
        ],
    }
    gates["bounded_memory_cache"] = {
        "condition": "bounded_memory_cache",
        "status": "pending",
        "scope": scope,
        "evidence": [
            "development bounded-memory loading exists and is not adopted for the outer runner",
        ],
        "outstanding": [
            "adopt one read-only signed cache by full key with bounded-memory batch loading",
            "implement the outer-run driver that calls require_frozen",
        ],
    }

    report = {
        "schema": PREFLIGHT_SCHEMA,
        "scope": scope,
        "evidence_kind": evidence_kind,
        "categories": list(categories),
        "specification_fingerprint": request["specification_fingerprint"],
        "real_transfer_check": bool(scope == "transfer" and evidence_kind == "measured"),
        "outer_execution": "blocked",
        "training_permission": False,
        "authorizes_outer_run": False,
        "gates": [gates[item["condition"]] for item in spec["preflight_conditions"]],
        "ledger_comparison": ledger_comparison,
        "reserved_source_census_expectations": (
            _reserved_expectations(spec) if scope != "development" else None
        ),
        "unresolved": [
            gate["condition"]
            for gate in gates.values()
            if gate["status"] in {"pending", "unresolved", "failed"}
        ],
    }
    if claim_real_transfer and not report["real_transfer_check"]:
        raise ValueError(
            "development or synthetic evidence cannot be claimed as a real transfer check"
        )
    _write_json(output_dir / "preflight.json", report)
    return report


def compare_development_ledger(
    ledger: Mapping[str, object],
    ledger_dir: Path,
) -> dict[str, object]:
    """Compare preflight keys with a development ledger without using outcome columns."""

    for name in FORBIDDEN_LEDGER_FILES:
        if (ledger_dir / name).is_file() and name == "references.csv":
            # Presence is allowed in the cohort directory; the comparison never opens it.
            pass
    views = _read_identity_csv(ledger_dir / "views.csv", LEDGER_VIEW_COLUMNS)
    candidates = _read_identity_csv(ledger_dir / "candidates.csv", LEDGER_CANDIDATE_COLUMNS)
    exclusions = json.loads((ledger_dir / "exclusions.json").read_text(encoding="utf-8"))
    admitted_keys = [row["view_key"] for row in views]
    candidate_keys = [row["candidate_key"] for row in candidates]
    excluded_keys = [item["view_key"] for item in exclusions.get("views", [])]
    observed_admitted = [
        row["view_key"] for row in ledger["views"] if row["status"] == "admitted"
    ]
    observed_candidates = [
        row["candidate_key"]
        for row in ledger["candidates"]
        if row["view_status"] == "admitted"
    ]
    observed_excluded = [row["view_key"] for row in ledger["views"] if row["status"] == "excluded"]
    mismatches = []
    if admitted_keys != observed_admitted:
        mismatches.append("admitted view keys or ordering differ")
    if candidate_keys != observed_candidates:
        mismatches.append("admitted candidate keys or ordering differ")
    if sorted(excluded_keys) != sorted(observed_excluded):
        mismatches.append("excluded view keys differ")
    return {
        "ledger_dir": str(ledger_dir),
        "opened_files": ["views.csv", "candidates.csv", "exclusions.json"],
        "unread_outcome_files": ["references.csv"],
        "identity_columns": {
            "views": list(LEDGER_VIEW_COLUMNS),
            "candidates": list(LEDGER_CANDIDATE_COLUMNS),
        },
        "n_ledger_views": len(admitted_keys),
        "n_ledger_candidates": len(candidate_keys),
        "n_ledger_exclusions": len(excluded_keys),
        "mismatches": mismatches,
        "matched": not mismatches,
    }


def reserved_inventory_expectations(specification: Mapping[str, object]) -> dict[str, object]:
    return _reserved_expectations(validate_specification(specification))


def _present_categories(root: Path) -> tuple[str, ...]:
    found = []
    for key, spec in ROBI_LAYOUTS.items():
        if (root / spec.folder).is_dir():
            found.append(key)
    return tuple(found)


def _refuse_development_root_as_transfer(root: Path) -> None:
    reserved_present = any(
        (root / ROBI_LAYOUTS[key].folder).is_dir() for key in TRANSFER_TARGETS
    )
    development_present = any(
        (root / ROBI_LAYOUTS[key].folder).is_dir() for key in DEVELOPMENT_CATEGORIES
    )
    if development_present and not reserved_present:
        raise ValueError(
            "development scene folders cannot be used as a real transfer check"
        )


def _refuse_reserved_scene_reads(scope: str, categories: Sequence[str]) -> None:
    if scope == "development" and any(category in TRANSFER_TARGETS for category in categories):
        raise ValueError("development preflight cannot open reserved categories")


def _check_source_identity(
    *,
    spec: Mapping[str, object],
    root: Path,
    categories: Sequence[str],
    evidence_kind: str,
    cad_identities: Mapping[str, Mapping[str, str]],
    cad_archive: Path,
    camera_path: Path,
    geometry_record: Mapping[str, object] | None,
    scope: str,
) -> dict[str, object]:
    issues: list[str] = []
    recorded: dict[str, object] = {
        "evidence_kind": evidence_kind,
        "cad_archive": None,
        "camera_calibration": None,
        "cad_members": {},
        "capture_archives": {},
        "ppf_source_archive": None,
        "geometry_record": None,
        "issues": issues,
    }
    expected_archive = spec["data"]["cad_archive_sha256"]
    if cad_archive.is_file():
        archive_sha = sha256_file(cad_archive)
        recorded["cad_archive"] = {
            "path": str(cad_archive),
            "sha256": archive_sha,
            "matches_specification": archive_sha == expected_archive,
        }
        if evidence_kind == "measured" and archive_sha != expected_archive:
            issues.append("CAD archive identity mismatch")
    elif evidence_kind == "measured":
        issues.append("CAD archive is missing")

    expected_camera = spec["data"]["camera_calibration"]["sha256"]
    if camera_path.is_file():
        camera_sha = sha256_file(camera_path)
        recorded["camera_calibration"] = {
            "path": str(camera_path),
            "sha256": camera_sha,
            "matches_specification": camera_sha == expected_camera,
        }
        if evidence_kind == "measured" and camera_sha != expected_camera:
            issues.append("camera calibration identity mismatch")
    else:
        issues.append("camera calibration is missing")

    for category in categories:
        recorded["cad_members"][category] = _category_cad_identity(
            root=root,
            category=category,
            spec=spec,
            cad_identities=cad_identities,
            cad_archive=cad_archive,
            evidence_kind=evidence_kind,
            issues=issues,
        )

    if geometry_record is not None:
        try:
            validated = require_certified_geometry(
                spec,
                geometry_record,
                {
                    key: cad_identities[key]
                    for key in ("chrome_screw", "eye_bolt", "gear")
                    if key in cad_identities
                }
                or None,
            )
            recorded["geometry_record"] = {
                "certified": True,
                "authorizes_outer_run": False,
                "specification_fingerprint": validated["specification_fingerprint"],
                "cad": {
                    key: {
                        "member": validated["cad"][key]["member"],
                        "sha256": validated["cad"][key]["sha256"],
                    }
                    for key in ("chrome_screw", "eye_bolt", "gear")
                },
            }
        except ValueError as exc:
            recorded["geometry_record"] = {"certified": False, "reason": str(exc)}
            issues.append(f"geometry record rejected: {exc}")
    elif evidence_kind == "measured":
        issues.append("geometry record was not supplied")

    if scope == "transfer" and evidence_kind == "measured":
        recorded["capture_archives"] = _record_capture_archives(
            root=root,
            categories=categories,
            issues=issues,
        )
        recorded["ppf_source_archive"] = _record_named_archive(
            root / "archives" / PPF_SOURCE_ARCHIVE,
            expected_sha256=None,
            issues=issues,
            missing_message="PPF source archive is missing",
        )

    recorded["issues"] = issues
    recorded["complete"] = not issues
    return recorded


def _record_capture_archives(
    *,
    root: Path,
    categories: Sequence[str],
    issues: list[str],
) -> dict[str, object]:
    recorded = {}
    for category in categories:
        name = RESERVED_CAPTURE_ARCHIVES.get(category)
        if name is None:
            continue
        recorded[category] = _record_named_archive(
            root / "archives" / name,
            expected_sha256=None,
            issues=issues,
            missing_message=f"capture archive is missing for {category}",
        )
    return recorded


def _record_named_archive(
    path: Path,
    *,
    expected_sha256: str | None,
    issues: list[str],
    missing_message: str,
) -> dict[str, object]:
    if not path.is_file():
        issues.append(missing_message)
        return {
            "path": str(path),
            "present": False,
            "sha256": None,
            "provenance": "unrecorded",
        }
    digest = sha256_file(path)
    record = {
        "path": str(path),
        "present": True,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "matches_expected": None if expected_sha256 is None else digest == expected_sha256,
        "provenance": (
            "independently pinned checksum"
            if expected_sha256 is not None
            else "newly observed complete-file byte hash"
        ),
    }
    if expected_sha256 is not None and digest != expected_sha256:
        issues.append(f"archive identity mismatch for {path.name}")
    return record


def _category_cad_identity(
    *,
    root: Path,
    category: str,
    spec: Mapping[str, object],
    cad_identities: Mapping[str, Mapping[str, str]],
    cad_archive: Path,
    evidence_kind: str,
    issues: list[str],
) -> dict[str, object]:
    category_spec = category_layout(category)
    extracted = root / "cad" / category_spec.cad_name
    reserved_copy = Path("artifacts/geometry/reserved_cad") / category_spec.cad_name
    member = f"_CAD_models/{category_spec.cad_name}"
    expected = None
    source = "unrecorded"
    if category in DEVELOPMENT_CATEGORIES:
        expected = spec["data"]["categories"][category]["cad"]["sha256"]
        source = "specification"
    elif category in cad_identities:
        expected = cad_identities[category].get("sha256")
        member = cad_identities[category].get("member", member)
        source = "recorded_preflight_identity"
    digest = None
    location = None
    if extracted.is_file():
        digest = sha256_file(extracted)
        location = str(extracted)
    elif reserved_copy.is_file() and category in TRANSFER_TARGETS:
        digest = sha256_file(reserved_copy)
        location = str(reserved_copy)
    elif cad_archive.is_file():
        digest = _hash_archive_member(cad_archive, member)
        location = f"{cad_archive}:{member}"
    record = {
        "member": member,
        "sha256": digest,
        "location": location,
        "expected_sha256": expected,
        "identity_source": source,
        "matches_expected": bool(digest and expected and digest == expected),
    }
    if evidence_kind == "measured":
        if digest is None:
            issues.append(f"CAD identity missing for {category}")
        elif expected is None:
            issues.append(f"recorded CAD identity missing for {category}")
        elif digest != expected:
            issues.append(f"CAD hash mismatch for {category}")
    return record


def _hash_archive_member(archive: Path, member: str) -> str:
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive) as handle:
        with handle.open(member) as payload:
            for chunk in iter(lambda: payload.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _check_inventory(
    *,
    spec: Mapping[str, object],
    root: Path,
    categories: Sequence[str],
    scope: str,
    evidence_kind: str,
    camera_path: Path,
) -> dict[str, object]:
    failures: list[dict[str, object]] = []
    missing: list[str] = []
    extra: list[str] = []
    duplicate: list[str] = []
    unreadable: list[dict[str, str]] = []
    views: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    invalid_proposals: list[dict[str, object]] = []
    empty_lists: list[str] = []
    scene_records: list[dict[str, object]] = []
    by_category = {
        category: {
            "scenes": 0,
            "views": 0,
            "proposals": 0,
            "empty_lists": 0,
            "admitted_views": 0,
            "excluded_views": 0,
        }
        for category in categories
    }

    missing_lists = []
    for category in categories:
        folder = category_layout(category).folder
        for scene in PILOT_SCENES:
            list_path = root / folder / f"Scene_{scene}" / PILOT_SENSOR / "list.txt"
            if not list_path.is_file():
                missing_lists.append(f"{category}|{scene}")
    if missing_lists:
        return {
            "ledger": {
                "views": [],
                "candidates": [],
                "scene_records": [],
            },
            "reconciliation": {
                "status": "unresolved",
                "reason": "scene lists are missing",
                "missing_lists": missing_lists,
                "observed": {},
            },
            "exclusions": {"n_excluded": 0, "views": []},
            "invalid_proposals": {"n_invalid": 0, "rows": []},
            "failures": [{"reason": "missing scene lists", "keys": missing_lists}],
            "complete": False,
        }

    try:
        inventory = listed_layout_inventory(root, list(categories))
    except ValueError as exc:
        return {
            "ledger": {"views": [], "candidates": [], "scene_records": []},
            "reconciliation": {
                "status": "failed",
                "reason": str(exc),
                "observed": {},
            },
            "exclusions": {"n_excluded": 0, "views": []},
            "invalid_proposals": {"n_invalid": 0, "rows": []},
            "failures": [{"reason": str(exc)}],
            "complete": False,
        }

    intrinsics = None
    if camera_path.is_file():
        try:
            intrinsics = load_camera_yaml(camera_path)
        except (OSError, KeyError, ValueError) as exc:
            unreadable.append({"path": str(camera_path), "reason": str(exc)})

    listed_by_scene: dict[tuple[str, int], list[int]] = {}
    seen_view_keys: set[str] = set()
    annotation_cache: dict[tuple[str, int], list] = {}

    for view in inventory:
        if view.view_key in seen_view_keys:
            duplicate.append(view.view_key)
        seen_view_keys.add(view.view_key)
        listed_by_scene.setdefault((view.category, view.scene), []).append(view.view)
        paths = layout_view_paths(root, view)
        view_record: dict[str, object] = {
            "view_key": view.view_key,
            "category": view.category,
            "scene": view.scene,
            "view": view.view,
            "status": "listed",
            "n_candidates": 0,
            "empty": False,
            "camera_reasons": [],
        }
        by_category[view.category]["views"] += 1

        for label, path in (
            ("depth", paths.depth),
            ("depth_meta", paths.depth_meta),
            ("predictions", paths.predictions),
            ("annotations", paths.annotations),
        ):
            if not path.is_file():
                missing.append(f"{view.view_key}:{label}")

        camera_valid = False
        if paths.depth_meta.is_file():
            try:
                camera_pose = load_camera_pose_only(paths.depth_meta)
                camera_check = check_camera_transform(camera_pose, CAMERA_POLICY_GRAM)
                view_record["camera_reasons"] = list(camera_check.reasons)
                view_record["unit_determinant_flag"] = camera_check.unit_determinant_flag
                if camera_check.valid:
                    invert_camera_pose(camera_pose, CAMERA_POLICY_GRAM)
                    camera_valid = True
                else:
                    exclusions.append(
                        {
                            "view_key": view.view_key,
                            "reason": "invalid_camera",
                            "reasons": list(camera_check.reasons),
                        }
                    )
                    view_record["status"] = "excluded"
                    by_category[view.category]["excluded_views"] += 1
            except ValueError as exc:
                unreadable.append({"path": str(paths.depth_meta), "reason": str(exc)})
                view_record["status"] = "unreadable"
        if camera_valid:
            view_record["status"] = "admitted"
            by_category[view.category]["admitted_views"] += 1

        if paths.depth.is_file() and intrinsics is not None:
            try:
                depth = load_depth_png(paths.depth, intrinsics)
                expected_shape = (
                    int(spec["geometry"]["depth"]["image_size"][1]),
                    int(spec["geometry"]["depth"]["image_size"][0]),
                )
                if evidence_kind == "measured":
                    if depth.depth_mm.shape != expected_shape:
                        failures.append(
                            {
                                "view_key": view.view_key,
                                "reason": "depth dimensions differ from the locked image size",
                            }
                        )
                    if abs(float(intrinsics.depth_unit_mm) - float(spec["geometry"]["depth"]["depth_unit_mm"])) > 0:
                        failures.append(
                            {
                                "view_key": view.view_key,
                                "reason": "depth scale differs from the locked unit",
                            }
                        )
                if not np.isfinite(depth.depth_mm).all():
                    failures.append(
                        {"view_key": view.view_key, "reason": "nonfinite depth values"}
                    )
                view_record["depth_shape"] = list(depth.depth_mm.shape)
            except (OSError, ValueError) as exc:
                unreadable.append({"path": str(paths.depth), "reason": str(exc)})
                view_record["status"] = "unreadable"

        scene_key = (view.category, view.scene)
        if scene_key not in annotation_cache and paths.annotations.is_file():
            try:
                annotations = load_pose_table(paths.annotations, checker=check_rigid_transform)
                if not annotations:
                    failures.append(
                        {
                            "scene": f"{view.category}|{view.scene}",
                            "reason": "invalid or empty annotation table",
                        }
                    )
                elif not pose_names_follow_numeric_order(annotations):
                    failures.append(
                        {
                            "scene": f"{view.category}|{view.scene}",
                            "reason": "non-numeric pose ordering",
                        }
                    )
                invalid_annotations = [
                    pose.name for pose in annotations if not pose.check.valid
                ]
                if invalid_annotations:
                    failures.append(
                        {
                            "scene": f"{view.category}|{view.scene}",
                            "reason": "invalid annotation transform",
                            "n_invalid": len(invalid_annotations),
                        }
                    )
                annotation_cache[scene_key] = annotations
            except ValueError as exc:
                unreadable.append({"path": str(paths.annotations), "reason": str(exc)})
                annotation_cache[scene_key] = []

        prediction_rows = []
        if paths.predictions.is_file():
            try:
                predictions = load_pose_table(
                    paths.predictions,
                    checker=lambda matrix: check_ppf_transform(matrix, PPF_POLICY_ORIENTED),
                )
                if predictions and not pose_names_follow_numeric_order(predictions):
                    failures.append(
                        {
                            "view_key": view.view_key,
                            "reason": "non-numeric pose ordering",
                        }
                    )
                prediction_rows = predictions
            except ValueError as exc:
                unreadable.append({"path": str(paths.predictions), "reason": str(exc)})
                view_record["status"] = "unreadable"

        view_record["n_candidates"] = len(prediction_rows)
        view_record["empty"] = paths.predictions.is_file() and len(prediction_rows) == 0
        if view_record["empty"]:
            empty_lists.append(view.view_key)
            by_category[view.category]["empty_lists"] += 1
        by_category[view.category]["proposals"] += len(prediction_rows)

        seen_indices: set[int] = set()
        transform_keys: dict[bytes, list[str]] = {}
        for pose in prediction_rows:
            if pose.index0 in seen_indices:
                duplicate.append(make_candidate_key(view.view_key, pose.index0))
            seen_indices.add(pose.index0)
            candidate_key = make_candidate_key(view.view_key, pose.index0)
            row = {
                "candidate_key": candidate_key,
                "view_key": view.view_key,
                "candidate_index0": pose.index0,
                "source_name": pose.name,
                "valid_transform": pose.check.valid,
                "transform_reasons": list(pose.check.reasons),
                "unit_determinant_flag": pose.check.unit_determinant_flag,
                "view_status": view_record["status"],
            }
            candidates.append(row)
            token = np.asarray(pose.matrix, dtype=np.float64).tobytes()
            transform_keys.setdefault(token, []).append(candidate_key)
            if not pose.check.valid:
                invalid_proposals.append(
                    {
                        "candidate_key": candidate_key,
                        "view_key": view.view_key,
                        "reasons": list(pose.check.reasons),
                        "view_status": view_record["status"],
                    }
                )
        view_record["duplicate_transform_groups"] = sum(
            1 for keys in transform_keys.values() if len(keys) > 1
        )
        views.append(view_record)

    for category, scene in listed_by_scene:
        by_category[category]["scenes"] += 1
        scene_records.append(
            _scene_file_audit(root, category, scene, listed_by_scene[(category, scene)])
        )

    for record in scene_records:
        extra.extend(record["extra"])
        missing.extend(record["missing"])

    observed = {
        "scenes": len({(row["category"], row["scene"]) for row in views}),
        "listed_views": len(views),
        "admitted_views": sum(1 for row in views if row["status"] == "admitted"),
        "excluded_views": sum(1 for row in views if row["status"] == "excluded"),
        "empty_lists": len(empty_lists),
        "original_proposals": len(candidates),
        "decoded_views": sum(1 for row in views if "depth_shape" in row),
        "admitted_proposals": sum(1 for row in candidates if row["view_status"] == "admitted"),
        "excluded_proposals": sum(1 for row in candidates if row["view_status"] == "excluded"),
        "invalid_admitted_proposals": sum(
            1
            for row in candidates
            if row["view_status"] == "admitted" and not row["valid_transform"]
        ),
        "valid_admitted_proposals": sum(
            1
            for row in candidates
            if row["view_status"] == "admitted" and row["valid_transform"]
        ),
        "by_category": by_category,
        "empty_list_keys": empty_lists,
        "missing": missing,
        "extra": extra,
        "duplicate": duplicate,
        "unreadable": unreadable,
        "failures": failures,
    }
    expected = _expected_inventory(spec, categories, scope, evidence_kind)
    mismatches = _inventory_mismatches(observed, expected, scope, evidence_kind)
    status = "passed"
    if missing or extra or duplicate or unreadable or failures:
        status = "failed"
    elif mismatches:
        status = "failed"
    elif not views:
        status = "unresolved"
    return {
        "ledger": {
            "views": views,
            "candidates": [
                {
                    "candidate_key": row["candidate_key"],
                    "view_key": row["view_key"],
                    "candidate_index0": row["candidate_index0"],
                    "valid_transform": row["valid_transform"],
                    "transform_reasons": row["transform_reasons"],
                    "view_status": row["view_status"],
                }
                for row in candidates
            ],
            "scene_records": scene_records,
        },
        "reconciliation": {
            "status": status,
            "observed": observed,
            "expected": expected,
            "mismatches": mismatches,
        },
        "exclusions": {"n_excluded": len(exclusions), "views": exclusions},
        "invalid_proposals": {
            "n_invalid": len(invalid_proposals),
            "rows": invalid_proposals,
        },
        "failures": failures,
        "complete": status == "passed",
        "annotation_cache_keys": [f"{category}|{scene}" for category, scene in annotation_cache],
    }


def _scene_file_audit(
    root: Path,
    category: str,
    scene: int,
    listed: Sequence[int],
) -> dict[str, object]:
    spec = category_layout(category)
    depth_dir = root / spec.folder / f"Scene_{scene}" / PILOT_SENSOR / "Depth"
    prediction_dir = (
        root / "baseline" / PILOT_SENSOR / spec.folder / PILOT_GENERATOR / f"Scene{scene}"
    )
    listed_set = set(listed)
    extra = []
    missing = []
    if depth_dir.is_dir():
        depth_ids = _ids_from_names(depth_dir.glob("DEPTH_view_*.png"), prefix="DEPTH_view_")
        meta_ids = _ids_from_names(depth_dir.glob("DEPTH_view_*.json"), prefix="DEPTH_view_")
        extra.extend(
            f"{category}|{scene}|depth|{view_id}"
            for view_id in sorted(depth_ids - listed_set)
        )
        extra.extend(
            f"{category}|{scene}|depth_meta|{view_id}"
            for view_id in sorted(meta_ids - listed_set)
        )
        missing.extend(
            f"{category}|{scene}|depth|{view_id}"
            for view_id in sorted(listed_set - depth_ids)
        )
        missing.extend(
            f"{category}|{scene}|depth_meta|{view_id}"
            for view_id in sorted(listed_set - meta_ids)
        )
    if prediction_dir.is_dir():
        prediction_ids = _ids_from_names(prediction_dir.glob("view_*.json"), prefix="view_")
        extra.extend(
            f"{category}|{scene}|predictions|{view_id}"
            for view_id in sorted(prediction_ids - listed_set)
        )
        missing.extend(
            f"{category}|{scene}|predictions|{view_id}"
            for view_id in sorted(listed_set - prediction_ids)
        )
    return {
        "scene": f"{category}|{scene}",
        "listed_views": list(listed),
        "extra": extra,
        "missing": missing,
    }


def _ids_from_names(paths, prefix: str) -> set[int]:
    found: set[int] = set()
    for path in paths:
        name = path.name
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :].split(".", 1)[0]
        if suffix.isdigit():
            found.add(int(suffix))
    return found


def _expected_inventory(
    spec: Mapping[str, object],
    categories: Sequence[str],
    scope: str,
    evidence_kind: str,
) -> dict[str, object]:
    by_category = {}
    scenes = views = proposals = empty = 0
    for category in categories:
        inventory = spec["data"]["categories"][category]["inventory"]
        by_category[category] = dict(inventory)
        scenes += int(inventory["scenes"])
        views += int(inventory["views"])
        proposals += int(inventory["proposals"])
        empty += int(inventory["empty_lists"])
    expected = {
        "scenes": scenes,
        "listed_views": views,
        "original_proposals": proposals,
        "empty_lists": empty,
        "by_category": by_category,
        "exclusion_counts": "not inferred",
    }
    if scope == "development" and evidence_kind == "measured":
        expected.update(
            {
                "admitted_views": DEVELOPMENT_GRAM_CENSUS["admitted_views"],
                "excluded_views": DEVELOPMENT_GRAM_CENSUS["excluded_views"],
                "admitted_proposals": DEVELOPMENT_GRAM_CENSUS["admitted_proposals"],
                "invalid_admitted_proposals": DEVELOPMENT_GRAM_CENSUS[
                    "invalid_admitted_proposals"
                ],
                "valid_admitted_proposals": DEVELOPMENT_GRAM_CENSUS[
                    "valid_admitted_proposals"
                ],
            }
        )
    return expected


def _inventory_mismatches(
    observed: Mapping[str, object],
    expected: Mapping[str, object],
    scope: str,
    evidence_kind: str,
) -> list[str]:
    if evidence_kind != "measured":
        return []
    mismatches = []
    for field in ("scenes", "listed_views", "original_proposals", "empty_lists"):
        if observed.get(field) != expected.get(field):
            mismatches.append(field)
    if scope == "development":
        for field in (
            "admitted_views",
            "excluded_views",
            "admitted_proposals",
            "invalid_admitted_proposals",
            "valid_admitted_proposals",
        ):
            if observed.get(field) != expected.get(field):
                mismatches.append(field)
    for category, inventory in expected["by_category"].items():
        observed_category = observed["by_category"].get(category, {})
        if observed_category.get("views") != inventory["views"]:
            mismatches.append(f"{category}.views")
        if observed_category.get("proposals") != inventory["proposals"]:
            mismatches.append(f"{category}.proposals")
        if observed_category.get("empty_lists") != inventory["empty_lists"]:
            mismatches.append(f"{category}.empty_lists")
    return mismatches


def _check_frame_alignment(
    *,
    root: Path,
    categories: Sequence[str],
    inventory: Mapping[str, object],
    camera_path: Path,
    evidence_kind: str,
    spec: Mapping[str, object],
) -> dict[str, object]:
    views = inventory["ledger"]["views"]
    if not views:
        return {
            "status": "unresolved",
            "reason": "inventory is unavailable",
            "scenes": [],
        }
    if not camera_path.is_file():
        return {"status": "unresolved", "reason": "camera calibration is missing", "scenes": []}
    try:
        intrinsics = load_camera_yaml(camera_path)
    except (OSError, KeyError, ValueError) as exc:
        return {"status": "failed", "reason": str(exc), "scenes": []}

    scenes = []
    failures = []
    meshes = {}
    annotations = {}
    for category in categories:
        for scene in PILOT_SCENES:
            admitted = [
                row
                for row in views
                if row["category"] == category
                and row["scene"] == scene
                and row["status"] == "admitted"
            ]
            scene_key = f"{category}|{scene}"
            if not admitted:
                record = {
                    "scene": scene_key,
                    "status": "unresolved",
                    "reason": "no admitted view",
                }
                scenes.append(record)
                failures.append(scene_key)
                continue
            chosen = min(admitted, key=lambda row: int(row["view"]))
            view = ViewSpec(
                category=category,
                scene=scene,
                sensor=PILOT_SENSOR,
                generator=PILOT_GENERATOR,
                view=int(chosen["view"]),
            )
            paths = layout_view_paths(root, view)
            try:
                if category not in meshes:
                    meshes[category] = _load_category_mesh(root, category)
                if (category, scene) not in annotations:
                    annotations[(category, scene)] = load_pose_table(
                        paths.annotations, checker=check_rigid_transform
                    )
                camera_pose = load_camera_pose_only(paths.depth_meta)
                depth = load_depth_png(paths.depth, intrinsics)
                stored_annotations = [
                    pose.matrix
                    for pose in annotations[(category, scene)]
                    if pose.check.valid
                ]
                if not stored_annotations:
                    raise ValueError("annotation alignment has no valid placement")
                annotation_diagnostics = verify_object_to_world_convention(
                    meshes[category],
                    camera_pose,
                    stored_annotations,
                    depth,
                    intrinsics,
                    family="annotation",
                    camera_policy=CAMERA_POLICY_GRAM,
                )
                predictions = load_pose_table(
                    paths.predictions,
                    checker=lambda matrix: check_ppf_transform(matrix, PPF_POLICY_ORIENTED),
                )
                valid_predictions = [pose.matrix for pose in predictions if pose.check.valid]
                prediction_status = "skipped_empty_or_invalid"
                if valid_predictions:
                    verify_object_to_world_convention(
                        meshes[category],
                        camera_pose,
                        valid_predictions,
                        depth,
                        intrinsics,
                        pose_check=lambda matrix: check_ppf_transform(
                            matrix, PPF_POLICY_ORIENTED
                        ),
                        family="prediction",
                        camera_policy=CAMERA_POLICY_GRAM,
                    )
                    prediction_status = "passed"
                inverted_worse = _inverted_control_worse(annotation_diagnostics)
                record = {
                    "scene": scene_key,
                    "view_key": view.view_key,
                    "status": "passed" if inverted_worse else "failed",
                    "annotation_convention": "object_to_world",
                    "inverted_control_worse": inverted_worse,
                    "prediction_check": prediction_status,
                }
                if record["status"] != "passed":
                    failures.append(scene_key)
            except (OSError, ValueError, RuntimeError) as exc:
                record = {
                    "scene": scene_key,
                    "view_key": view.view_key,
                    "status": "failed",
                    "reason": str(exc),
                }
                failures.append(scene_key)
            scenes.append(record)
    status = "passed" if scenes and not failures else ("unresolved" if not scenes else "failed")
    return {
        "status": status,
        "rule": spec["geometry"]["alignment_check_view"],
        "n_scenes": len(scenes),
        "n_failed": len(failures),
        "scenes": scenes,
    }


def _inverted_control_worse(diagnostics) -> bool:
    primary = next(
        stats for stats in diagnostics if stats.name == "stored_as_object_to_world"
    )
    inverted = next(
        stats
        for stats in diagnostics
        if stats.name == "stored_as_object_to_world_inverted_object"
    )
    if primary.median_abs_residual_mm is None:
        return False
    if inverted.median_abs_residual_mm is None:
        return True
    return inverted.median_abs_residual_mm > primary.median_abs_residual_mm


def _load_category_mesh(root: Path, category: str):
    spec = category_layout(category)
    extracted = root / "cad" / spec.cad_name
    if extracted.is_file():
        return load_stl_mm(extracted)
    reserved = Path("artifacts/geometry/reserved_cad") / spec.cad_name
    if reserved.is_file():
        return load_stl_mm(reserved)
    raise FileNotFoundError(f"CAD mesh missing for {category}")


def _grouping_categories(
    scope: str,
    categories: Sequence[str],
    root: Path,
) -> tuple[str, ...]:
    ordered = list(categories)
    if scope == "transfer":
        for category in DEVELOPMENT_CATEGORIES:
            folder = category_layout(category).folder
            if (root / folder).is_dir() and category not in ordered:
                ordered.insert(0, category)
    return tuple(ordered)


def _check_shared_arrangements(
    *,
    root: Path,
    categories: Sequence[str],
    inventory: Mapping[str, object],
    spec: Mapping[str, object],
) -> dict[str, object]:
    if not categories:
        return {
            "status": "unresolved",
            "reason": "no categories are available for grouping",
            "scene_number_is_not_identity": True,
            "distinct_names_are_not_independence": True,
        }
    records = []
    by_annotation: dict[str, list[str]] = {}
    by_placements: dict[str, list[str]] = {}
    by_cameras: dict[str, list[str]] = {}
    by_captures: dict[str, list[str]] = {}
    issues = []
    listed_from_inventory = {
        (row["category"], int(row["scene"])): []
        for row in inventory["ledger"]["views"]
    }
    for row in inventory["ledger"]["views"]:
        listed_from_inventory.setdefault((row["category"], int(row["scene"])), []).append(
            int(row["view"])
        )
    for category in categories:
        folder = category_layout(category).folder
        for scene in PILOT_SCENES:
            scene_key = f"{category}|{scene}"
            annotation_path = root / folder / f"Scene_{scene}" / "GT_world2obj.json"
            list_path = root / folder / f"Scene_{scene}" / PILOT_SENSOR / "list.txt"
            listed = listed_from_inventory.get((category, scene))
            if listed is None:
                if not list_path.is_file():
                    issues.append(f"missing scene list for {scene_key}")
                    continue
                try:
                    listed = _listed_view_ids(list_path)
                except ValueError as exc:
                    issues.append(f"unreadable scene list for {scene_key}: {exc}")
                    continue
            if not annotation_path.is_file():
                issues.append(f"missing annotations for {scene_key}")
                continue
            try:
                placement_sha = _placement_signature(annotation_path)
            except ValueError as exc:
                issues.append(f"unreadable placements for {scene_key}: {exc}")
                continue
            annotation_sha = sha256_file(annotation_path)
            camera_signature = _sequence_signature(
                root,
                category,
                scene,
                listed,
                kind="camera",
            )
            capture_signature = _sequence_signature(
                root,
                category,
                scene,
                listed,
                kind="depth",
            )
            record = {
                "scene": scene_key,
                "category": category,
                "annotation_sha256": annotation_sha,
                "placement_sha256": placement_sha,
                "camera_sequence_sha256": camera_signature,
                "capture_sequence_sha256": capture_signature,
                "n_listed_views": len(listed),
            }
            records.append(record)
            by_annotation.setdefault(annotation_sha, []).append(scene_key)
            by_placements.setdefault(f"{category}|{placement_sha}", []).append(scene_key)
            if camera_signature is not None:
                by_cameras.setdefault(camera_signature, []).append(scene_key)
            if capture_signature is not None:
                by_captures.setdefault(capture_signature, []).append(scene_key)

    shared_annotations = {
        digest: keys for digest, keys in by_annotation.items() if len(keys) > 1
    }
    shared_placements = {
        digest: keys for digest, keys in by_placements.items() if len(keys) > 1
    }
    shared_cameras = {digest: keys for digest, keys in by_cameras.items() if len(keys) > 1}
    shared_captures = {
        digest: keys for digest, keys in by_captures.items() if len(keys) > 1
    }
    cross_category_placements = _cross_category_placement_matches(records)
    fold_conflicts = []
    for keys in shared_annotations.values():
        fold_conflicts.append(_arrangement_conflict(keys, "copied annotation file"))
    for keys in shared_placements.values():
        fold_conflicts.append(
            _arrangement_conflict(keys, "identical parsed placement set")
        )
    for keys in shared_captures.values():
        fold_conflicts.append(_arrangement_conflict(keys, "repeated ordinary-depth capture"))
    for keys in cross_category_placements:
        fold_conflicts.append(
            {
                "scenes": keys,
                "reason": (
                    "identical parsed placement set spans categories and would cross "
                    "a fold boundary"
                ),
            }
        )
    matching_numbers = []
    scene_numbers = {}
    for record in records:
        category, scene = record["scene"].split("|")
        scene_numbers.setdefault(scene, []).append(category)
    for scene, cats in scene_numbers.items():
        if len(cats) > 1:
            matching_numbers.append({"scene_number": int(scene), "categories": cats})

    status = "passed"
    finding = "no shared arrangements detected by the recorded checks"
    if issues:
        status = "failed"
        finding = None
    elif fold_conflicts:
        status = "failed"
        finding = None
    elif not records:
        status = "unresolved"
        finding = None
    return {
        "status": status,
        "n_scenes": len(records),
        "categories": list(categories),
        "scene_number_is_not_identity": True,
        "distinct_names_are_not_independence": True,
        "camera_sequence_alone_is_not_identity": True,
        "file_hashes_alone_are_not_independence": True,
        "matching_scene_numbers": matching_numbers,
        "shared_annotation_files": shared_annotations,
        "shared_placement_sets": shared_placements,
        "shared_camera_sequences": shared_cameras,
        "shared_capture_sequences": shared_captures,
        "cross_category_placement_matches": cross_category_placements,
        "fold_conflicts": fold_conflicts,
        "issues": issues,
        "finding": finding,
        "physical_independence_claimed": False,
        "similarity_threshold": None,
        "protocol_grouping": spec["ledger"]["physical_scene"],
        "limitations": [
            "individual reused parts are not tracked",
            "non-identical layouts remain unresolved without a frozen similarity rule",
            "a common camera sequence, calibration, scene index or part model is not identity",
        ],
    }


def _listed_view_ids(path: Path) -> list[int]:
    from pose_verification.datasets.robi_inventory import parse_listed_view_ids

    return parse_listed_view_ids(path)


def _placement_signature(path: Path) -> str:
    poses = load_pose_table(path, checker=check_rigid_transform)
    if not poses:
        raise ValueError("empty annotation table")
    tokens = sorted(np.asarray(pose.matrix, dtype=np.float64).tobytes() for pose in poses)
    digest = hashlib.sha256()
    digest.update(len(tokens).to_bytes(4, "little"))
    for token in tokens:
        digest.update(token)
    return digest.hexdigest()


def _sequence_signature(
    root: Path,
    category: str,
    scene: int,
    listed: Sequence[int],
    *,
    kind: str,
) -> str | None:
    folder = category_layout(category).folder
    digest = hashlib.sha256()
    found = 0
    for view_id in listed:
        if kind == "camera":
            path = (
                root
                / folder
                / f"Scene_{scene}"
                / PILOT_SENSOR
                / "Depth"
                / f"DEPTH_view_{view_id}.json"
            )
            if not path.is_file():
                return None
            pose = load_camera_pose_only(path)
            digest.update(np.asarray(pose, dtype=np.float64).tobytes())
        else:
            path = (
                root
                / folder
                / f"Scene_{scene}"
                / PILOT_SENSOR
                / "Depth"
                / f"DEPTH_view_{view_id}.png"
            )
            if not path.is_file():
                return None
            digest.update(sha256_file(path).encode("ascii"))
        found += 1
    if found == 0:
        return None
    return digest.hexdigest()


def _cross_category_placement_matches(records: Sequence[Mapping[str, object]]) -> list[list[str]]:
    by_placement: dict[str, list[str]] = {}
    for record in records:
        by_placement.setdefault(str(record["placement_sha256"]), []).append(str(record["scene"]))
    matches = []
    for keys in by_placement.values():
        categories = {key.split("|", 1)[0] for key in keys}
        if len(keys) > 1 and len(categories) > 1:
            matches.append(keys)
    return matches


def _arrangement_conflict(keys: Sequence[str], kind: str) -> dict[str, object]:
    categories = {key.split("|", 1)[0] for key in keys}
    if len(categories) > 1:
        reason = f"{kind} spans categories and would cross a fold boundary"
    else:
        reason = f"{kind} repeats within a category"
    return {"scenes": list(keys), "reason": reason}


def _check_visibility_encoding(
    *,
    root: Path,
    categories: Sequence[str],
    inventory: Mapping[str, object],
) -> dict[str, object]:
    views = inventory["ledger"]["views"]
    if not views:
        return {"status": "unresolved", "reason": "inventory is unavailable", "views": 0}
    issues = []
    n_records = 0
    n_views = 0
    for row in views:
        view = ViewSpec(
            category=row["category"],
            scene=int(row["scene"]),
            sensor=PILOT_SENSOR,
            generator=PILOT_GENERATOR,
            view=int(row["view"]),
        )
        paths = layout_view_paths(root, view)
        n_views += 1
        try:
            records = load_visibility_records(paths.depth_meta)
            annotations = load_pose_table(paths.annotations, checker=check_rigid_transform)
        except ValueError as exc:
            issues.append({"view_key": view.view_key, "reason": str(exc)})
            continue
        expected_names = {_visibility_name(pose.name) for pose in annotations}
        seen = set()
        for record in records:
            n_records += 1
            if len(record) != 1:
                issues.append(
                    {
                        "view_key": view.view_key,
                        "reason": "visibility record must contain one field",
                    }
                )
                continue
            name, value = next(iter(record.items()))
            if name in seen:
                issues.append(
                    {"view_key": view.view_key, "reason": "duplicate visibility field"}
                )
            seen.add(name)
            if name not in expected_names:
                issues.append(
                    {
                        "view_key": view.view_key,
                        "reason": "visibility field does not match an annotation identity",
                    }
                )
            if not _is_unit_interval_fraction(value):
                issues.append(
                    {
                        "view_key": view.view_key,
                        "reason": "visibility is not a fraction in [0, 1]",
                    }
                )
        missing = sorted(expected_names - seen)
        if missing:
            issues.append(
                {
                    "view_key": view.view_key,
                    "reason": "missing visibility fields",
                    "n_missing": len(missing),
                }
            )
    status = "passed" if not issues else "failed"
    return {
        "status": status,
        "views_checked": n_views,
        "records_checked": n_records,
        "n_issues": len(issues),
        "issues": issues[:50],
        "encoding": "annotation visibility is a fraction in [0, 1]",
    }


def _visibility_name(annotation_name: str) -> str:
    suffix = annotation_name.rsplit("_", 1)[-1]
    return f"object_{suffix}_visibility"


def _is_unit_interval_fraction(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and 0.0 <= number <= 1.0


def _source_gate(source: Mapping[str, object], scope: str, evidence_kind: str) -> dict[str, object]:
    outstanding = []
    status = "passed" if source.get("complete") else "unresolved"
    if evidence_kind == "synthetic":
        status = "synthetic_only"
        outstanding.append("synthetic identities cannot satisfy the measured source_identity gate")
    if scope == "development":
        outstanding.append("reserved capture archive identities remain unrecorded")
        if status == "passed":
            status = "development_rehearsal"
    if scope == "transfer" and evidence_kind == "measured" and not source.get("capture_archives"):
        outstanding.append("reserved capture archive identities are recorded only when those archives are opened")
    elif scope == "transfer" and evidence_kind == "measured":
        outstanding.extend(
            issue for issue in source.get("issues") or [] if "archive" in issue
        )
    return {
        "status": status,
        "evidence": [
            "CAD archive, camera calibration and category CAD identities were checked",
            "geometry certification was validated when a record was supplied",
            "capture and PPF archive identities were recorded when those files were present",
        ],
        "outstanding": outstanding + [
            issue
            for issue in source.get("issues") or []
            if issue not in outstanding
        ],
        "scope": scope,
    }


def _geometry_gate(
    condition: str,
    source: Mapping[str, object],
    geometry_record: Mapping[str, object] | None,
    spec: Mapping[str, object],
) -> dict[str, object]:
    record = source.get("geometry_record") or {}
    certified = bool(record.get("certified"))
    outstanding = []
    status = "passed" if certified else "unresolved"
    if not certified:
        outstanding.append("certified CAD geometry record is required")
    evidence = [
        "version 3 geometry record binds Chrome screw, Eye bolt and Gear measurements",
        f"specification fingerprint {fingerprint(spec)}",
    ]
    if geometry_record is None:
        evidence = ["geometry record was not supplied to this run"]
    return {
        "status": status,
        "evidence": evidence,
        "outstanding": outstanding,
    }


def _inventory_gate(inventory: Mapping[str, object], scope: str, evidence_kind: str) -> dict[str, object]:
    status = inventory["reconciliation"]["status"]
    outstanding = []
    if evidence_kind == "synthetic":
        status = "synthetic_only" if status == "passed" else status
        outstanding.append("synthetic inventory cannot satisfy the reserved census")
    if scope == "development" and status == "passed":
        status = "development_rehearsal"
        outstanding.append("reserved inventory remains unopened")
    return {
        "status": status,
        "evidence": [
            f"listed views {inventory['reconciliation'].get('observed', {}).get('listed_views')}",
            f"original proposals {inventory['reconciliation'].get('observed', {}).get('original_proposals')}",
        ],
        "outstanding": outstanding + list(inventory["reconciliation"].get("mismatches") or []),
        "scope": scope,
    }


def _alignment_gate(alignment: Mapping[str, object], scope: str, evidence_kind: str) -> dict[str, object]:
    status = alignment.get("status", "unresolved")
    outstanding = []
    if evidence_kind == "synthetic" and status == "passed":
        status = "synthetic_only"
    if scope == "development" and status == "passed":
        status = "development_rehearsal"
        outstanding.append("reserved scenes were not opened")
    if status != "passed" and status != "development_rehearsal" and status != "synthetic_only":
        outstanding.append("every scene must pass the locked object-to-world check")
    return {
        "status": status,
        "evidence": [
            f"scenes checked {alignment.get('n_scenes', 0)}",
            "inverted-object control required on the lowest admitted listed view",
        ],
        "outstanding": outstanding,
        "scope": scope,
    }


def _shared_gate(shared: Mapping[str, object], scope: str, evidence_kind: str) -> dict[str, object]:
    status = shared.get("status", "unresolved")
    outstanding = [
        "physical independence is not claimed",
        "individual reused parts are not tracked",
        "no new similarity threshold was introduced",
    ]
    if shared.get("fold_conflicts"):
        status = "failed"
        outstanding.append("shared arrangements would cross a fold boundary or repeat")
    if evidence_kind == "synthetic" and status == "passed":
        status = "synthetic_only"
        outstanding.append("synthetic grouping cannot satisfy the reserved shared_arrangements gate")
    if scope == "development" and status == "passed":
        status = "development_rehearsal"
        outstanding.append("reserved arrangements were not opened")
    if scope != "transfer" or evidence_kind != "measured":
        if "reserved arrangements were not opened" not in outstanding:
            outstanding.append("reserved arrangements were not opened")
    evidence = [
        "scene numbers were not treated as shared identity",
        "distinct category names were not treated as independence",
        "a common camera sequence was not treated as a shared arrangement",
        f"scenes checked {shared.get('n_scenes', 0)}",
    ]
    if shared.get("finding"):
        evidence.append(str(shared["finding"]))
    return {
        "status": status,
        "evidence": evidence,
        "outstanding": outstanding,
        "scope": scope,
    }


def _visibility_gate(visibility: Mapping[str, object], scope: str, evidence_kind: str) -> dict[str, object]:
    status = visibility.get("status", "unresolved")
    outstanding = []
    if evidence_kind == "synthetic" and status == "passed":
        status = "synthetic_only"
        outstanding.append("synthetic visibility cannot confirm reserved encoding")
    if scope == "development" and status == "passed":
        status = "development_rehearsal"
        outstanding.append("reserved visibility records were not opened")
    if status == "failed":
        outstanding.append("visibility encoding issues remain")
    return {
        "status": status,
        "evidence": [
            f"views checked {visibility.get('views_checked', 0)}",
            f"records checked {visibility.get('records_checked', 0)}",
        ],
        "outstanding": outstanding,
        "scope": scope,
    }


def _reserved_expectations(spec: Mapping[str, object]) -> dict[str, object]:
    by_category = {}
    for category in TRANSFER_TARGETS:
        inventory = spec["data"]["categories"][category]["inventory"]
        by_category[category] = {
            "scenes": inventory["scenes"],
            "views": inventory["views"],
            "proposals": inventory["proposals"],
            "empty_lists": inventory["empty_lists"],
            "exclusion_counts": "not inferred",
            "observed_in_this_task": False,
        }
    return {
        "scenes": RESERVED_SOURCE_CENSUS["scenes"],
        "listed_views": RESERVED_SOURCE_CENSUS["listed_views"],
        "original_proposals": RESERVED_SOURCE_CENSUS["original_proposals"],
        "empty_lists": RESERVED_SOURCE_CENSUS["empty_lists"],
        "by_category": by_category,
        "note": "source counts before validation; not observed reserved evidence",
    }


def _read_identity_csv(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"ledger file not found: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        index = {name: header.index(name) for name in columns}
        rows = []
        for raw in reader:
            rows.append({name: raw[index[name]] for name in columns})
    return rows


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

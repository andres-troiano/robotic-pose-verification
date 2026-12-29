"""Small synthetic records shaped like the stored structural evidence. No scene is involved."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json

from pose_verification.datasets.robi_inventory import PILOT_SCENES
from pose_verification.evaluation.renderer_parity import planned_target_scenes
from pose_verification.protocol import preflight, structural_evidence as reuse
from pose_verification.protocol.certification import (
    CERTIFICATION_SCHEMA,
    REQUIRED_CATEGORIES,
    certification_fingerprint,
    rebind_geometry_certification,
)
from pose_verification.protocol.freeze import installed_versions
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    REFERENCE_RENDERER_FINGERPRINT,
    TRANSFER_TARGETS,
    fingerprint,
    packaged_reference_renderer_specification,
    packaged_specification,
)

LOCK_SHA256 = "a" * 64


def digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def geometry_source() -> dict[str, object]:
    base = packaged_reference_renderer_specification()
    factor = base["symmetry"]["conventions"]["axial_shaft_local_z"]["refinement_factor"]
    return {
        "schema": CERTIFICATION_SCHEMA,
        "evidence_kind": "cad",
        "procedure_id": base["symmetry"]["procedure_id"],
        "specification_fingerprint": REFERENCE_RENDERER_FINGERPRINT,
        "units": base["symmetry"]["units"],
        "cad": {name: {"sha256": digest(name), "member": f"{name}.stl"} for name in REQUIRED_CATEGORIES},
        "measurements": {
            **{name: {} for name in REQUIRED_CATEGORIES},
            "chrome_screw": {"n": 10, "r_max_mm": 4.0},
        },
        "axis_transforms": {
            "eye_bolt_point_mm": [0.0, 0.0, 0.0],
            "chrome_screw_point_mm": [0.1, 0.2, 0.0],
            "gear_axis": [0.0, 0.0, 1.0],
            "gear_point_mm": [0.0, 0.0, 0.0],
        },
        "grid_sizes": {"chrome_screw_n": 10, "chrome_screw_refined_n": 10 * factor},
        "certified": True,
        "authorizes_outer_run": False,
    }


def _payloads() -> dict[str, dict]:
    spec = packaged_reference_renderer_specification()
    data = spec["data"]
    source = {
        "complete": True,
        "issues": [],
        "cad_archive": {"sha256": data["cad_archive_sha256"]},
        "camera_calibration": {"sha256": data["camera_calibration"]["sha256"]},
        "capture_archives": {name: {"sha256": digest(name)} for name in TRANSFER_TARGETS},
        "cad_members": {name: {"matches_expected": True} for name in TRANSFER_TARGETS},
        "ppf_source_archive": {"sha256": digest("ppf")},
        "geometry_record": {"certified": True, "cad": geometry_source()["cad"]},
    }
    fields = ("scenes", "views", "proposals", "empty_lists")
    inventory = {
        "status": "passed",
        "mismatches": [],
        "observed": {
            "by_category": {
                name: {item: data["categories"][name]["inventory"][item] for item in fields}
                for name in TRANSFER_TARGETS
            },
            **{name: [] for name in ("missing", "extra", "duplicate", "unreadable", "failures")},
        },
    }
    scenes = [f"{name}|{scene}" for name, scene in planned_target_scenes(spec)]
    alignment = {
        "status": "passed",
        "rule": spec["geometry"]["alignment_check_view"],
        "n_scenes": len(scenes),
        "n_failed": 0,
        "scenes": [
            {
                "scene": scene,
                "status": "passed",
                "annotation_convention": "object_to_world",
                "inverted_control_worse": True,
                "prediction_check": "passed",
                "view_key": f"{scene}|Ensenso|PPF|0",
            }
            for scene in scenes
        ],
    }
    shared = {
        "status": "passed",
        "n_scenes": len(ALL_CATEGORIES) * len(PILOT_SCENES),
        "matching_scene_numbers": [
            {"scene_number": scene, "categories": list(ALL_CATEGORIES)} for scene in PILOT_SCENES
        ],
        "fold_conflicts": [],
        "issues": [],
        "similarity_threshold": None,
        "finding": "no shared arrangements detected by the recorded checks",
    }
    visibility = {
        "status": "passed",
        "views_checked": sum(
            data["categories"][name]["inventory"]["views"] for name in TRANSFER_TARGETS
        ),
        "records_checked": 5,
        "n_issues": 0,
        "issues": [],
    }
    return {
        "source_identity.json": source,
        "inventory_reconciliation.json": inventory,
        "frame_alignment.json": alignment,
        "shared_arrangements.json": shared,
        "visibility_encoding.json": visibility,
        reuse.GEOMETRY_RECORD: geometry_source(),
    }


@dataclass
class Case:
    """Editable evidence. ``record`` seals it again unless a test tampers after sealing."""

    payloads: dict[str, dict] = field(default_factory=_payloads)
    absent: tuple[str, ...] = ()
    tampered: dict[str, dict] = field(default_factory=dict)
    code: dict[str, str] = field(default_factory=dict)
    geometry: dict | None = None
    modified_ns: int = 1_000

    def evidence(self):
        payloads = copy.deepcopy(self.payloads)
        payloads.setdefault("preflight.json", _report(payloads))
        geometry = payloads[reuse.GEOMETRY_RECORD]
        payloads.setdefault(
            "resources.json",
            {
                "specification_fingerprint": REFERENCE_RENDERER_FINGERPRINT,
                "geometry_record_fingerprint": certification_fingerprint(geometry),
            },
        )
        prefix = "src/pose_verification/"
        locked = {
            name
            for needs in reuse.DEPENDENCIES.values()
            for name in needs.code
            if name not in reuse.UNLOCKED_CODE
        }
        payloads.setdefault(
            reuse.ORIGINAL_LOCK,
            {
                "specification": {"fingerprint": REFERENCE_RENDERER_FINGERPRINT},
                "dependencies": {"installed": installed_versions()},
                "source": {prefix + name: digest(name) for name in sorted(locked)},
            },
        )
        payloads.setdefault(
            reuse.RUN_MANIFEST,
            {
                "specification_fingerprint": REFERENCE_RENDERER_FINGERPRINT,
                "lock_sha256": digest(payloads[reuse.ORIGINAL_LOCK]),
                "geometry_sha256": digest(geometry),
                "transfer_scope_categories": list(TRANSFER_TARGETS),
                "implementation_hashes_before_reserved_inspection": {
                    prefix + name: value
                    for name, (value, basis) in reuse.UNLOCKED_CODE.items()
                    if basis == reuse.RECORDED_BY_RUN
                },
            },
        )
        return {
            name: reuse.StoredRecord(digest(payload), payload, self.modified_ns)
            for name, payload in payloads.items()
        }

    def build(self, specification=None) -> tuple[dict, dict]:
        """Return the compatibility record and the lock it was built with."""

        specification = specification or packaged_specification()
        sealed = self.evidence()
        origin = reuse.Origin(
            lock_sha256=sealed[reuse.ORIGINAL_LOCK].sha256,
            run_manifest_sha256=sealed[reuse.RUN_MANIFEST].sha256,
        )
        source = sealed[reuse.GEOMETRY_RECORD]
        geometry = self.geometry or rebind_geometry_certification(
            geometry_source(), digest(geometry_source()), specification
        )
        lock = {
            "dependencies": {"installed": installed_versions()},
            "structural_evidence": {"digests": {k: v.sha256 for k, v in sealed.items()}},
            "geometry_instance": {"sha256": digest(geometry)},
        }
        evidence = dict(sealed)
        for name, payload in self.tampered.items():
            evidence[name] = reuse.StoredRecord(digest(payload), payload, self.modified_ns)
        for name in self.absent:
            evidence[name] = reuse.StoredRecord(None, None)
        assert source.payload is not None
        record = reuse.build_compatibility_record(
            evidence,
            specification=specification,
            lock=lock,
            lock_sha256=LOCK_SHA256,
            geometry_record=geometry,
            geometry_sha256=digest(geometry),
            origin=origin,
            current_code={**current_code(), **self.code},
        )
        return record, lock


def current_code() -> dict[str, str]:
    names = {name for needs in reuse.DEPENDENCIES.values() for name in needs.code}
    return {
        name: reuse.UNLOCKED_CODE[name][0] if name in reuse.UNLOCKED_CODE else digest(name)
        for name in names
    }


def _report(payloads: dict) -> dict[str, object]:
    source = payloads["source_identity.json"]
    gates = []
    for condition, needs in reuse.DEPENDENCIES.items():
        try:
            derived = reuse._derive_gate(condition, payloads[needs.evidence[0]], source)
        except (KeyError, TypeError, AttributeError):
            derived = {"status": "passed"}
        gates.append({"condition": condition, "scope": "transfer", **derived})
    for name in ("isolated_reconstruction", "bounded_memory_cache"):
        gates.append({"condition": name, "scope": "transfer", "status": "pending"})
    return {
        "schema": preflight.PREFLIGHT_SCHEMA,
        "scope": "transfer",
        "evidence_kind": "measured",
        "real_transfer_check": True,
        "categories": list(TRANSFER_TARGETS),
        "specification_fingerprint": REFERENCE_RENDERER_FINGERPRINT,
        "gates": gates,
    }


def active_identities() -> dict[str, str]:
    return {
        "specification_fingerprint": fingerprint(packaged_specification()),
        "lock_sha256": LOCK_SHA256,
    }

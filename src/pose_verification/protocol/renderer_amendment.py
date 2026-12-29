"""Inactive draft that would let isolated reconstruction use the compiled rasterizer.

The draft is a proposal for review. It is not a specification the installed
validator accepts, it does not select a renderer and it cannot authorize a run.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib

from pose_verification.evaluation.renderer_parity import (
    MAX_CHECKS_PER_SCENE,
    PARITY_RULE,
    planned_target_scenes,
)
from pose_verification.evaluation.run_guard import DEPTH_SHA256, SPEC_FINGERPRINT
from pose_verification.protocol.specification import (
    VERSION,
    canonical_json,
    fingerprint,
    validate_specification,
)
from pose_verification.rendering.qualification import QUALIFICATION, packaged_hashes

DRAFT_SCHEMA = "renderer_amendment_draft"
COMPILED_RENDERER = "pose_verification.rendering.compiled.render_depth_compiled"

# Permitted differences from the active specification. Everything else must be identical.
PERMITTED_CHANGES = {
    "version": "modified",
    "status": "modified",
    "unresolved_choices": "modified",
    "geometry.renderer.implementation": "modified",
    "geometry.renderer.scope": "added",
    "geometry.renderer.reference": "added",
    "geometry.renderer.qualification": "added",
    "geometry.renderer.execution_guard": "added",
    "geometry.renderer.reserved_parity": "added",
    "execution.integrity_checks": "modified",
}

EXECUTION_GUARD = {
    "check": (
        "scope, source, binding, library, build record, reference, host and the local "
        "qualification record are verified before the library is loaded or output is written; "
        "a missing or different value stops the run"
    ),
    "library_load": "each process loads exactly the bytes it hashed",
    "operator_attestation": (
        "required before activation, because the original records do not identify the machine"
    ),
    "compilation": "never implicit",
    "fallback": "none; no renderer is substituted for a run, category, view or proposal",
    "resume": "only with the same specification fingerprint and renderer qualification",
    "reference_runs": "the Python renderer runs under its own specification and run identity",
    "development_features": (
        "fresh outputs of the configured renderer for both development categories; features "
        "produced under an earlier specification are read-only comparison references, with no "
        "relabeling, reuse bridge or mixing"
    ),
    "comparison_records": "never enter features, labels, fitting, predictions or decisions",
}

UNRESOLVED_CHOICES = [
    {
        "choice": "operator_host_attestation",
        "detail": (
            "The original records do not name the chip or identify the machine. The operator must "
            "attest that this is the original machine before activation."
        ),
    },
    {
        "choice": "preflight_reissue",
        "detail": (
            "The checked preflight belongs to the current version. Whether the whole preflight is "
            "repeated after a freeze is not decided."
        ),
    },
]

EVIDENCE = {
    "development_comparison": {
        "valid_proposals": 27580,
        "mismatches": 0,
        "categories": ["tube_fitting", "zigzag"],
        "host": "one Apple M4",
        "run_manifest_sha256": "a541722080cbf14c9a5ea1e795a87abba0097c1ccc940e67bcc50b1071d719f9",
        "validation_sha256": "913972133177c451dd060fcc04e8198009520df4e9c35ed9a6ed4b410a1209df",
        "assembly": "used one shared label file and a separately started pooling stage",
    },
    "timing_pilot": {
        "poses": 336,
        "complete_path_speedup": 6.40,
        "run_manifest_sha256": "72b49662d20f04ae0d0247bb96eeab42c44e0acab7f2b3edcbbb66ae083cba5e",
        "recorded_binding_sha256": "0b6f858ad142b45067a192639594bc5559a252514aeb090068fde15d74c49ccd",
        "binding_note": "differs from the qualified binding by a later non-numerical edit",
    },
    "assembly_follow_up": {
        "inputs": "synthetic fixtures only",
        "covers": "corrected resumed pooling and one label folder per category",
    },
}

# Files that determine the values of an isolated proposal, relative to the package.
CALL_PATH = (
    "datasets/inference_view.py",
    "evaluation/alignment.py",
    "evaluation/eligibility.py",
    "evaluation/evidence_cache.py",
    "evaluation/feature_store.py",
    "evaluation/feature_worker.py",
    "evaluation/isolated_features.py",
    "evaluation/reconstruction_schedule.py",
    "evaluation/renderer_dispatch.py",
    "evaluation/renderer_parity.py",
    "evaluation/support.py",
    "geometry/camera.py",
    "geometry/mesh.py",
    "geometry/transforms.py",
    "models/spatial_maps.py",
    "rendering/compare.py",
    "rendering/compiled.py",
    "rendering/depth.py",
    "rendering/qualification.py",
    "rendering/triangle_depth.cpp",
)


class AmendmentError(ValueError):
    """Raised when the draft is not exactly the reviewed one."""


def semantic_diff(current: object, proposed: object, path: str = "") -> list[dict[str, object]]:
    """List every added, removed and modified setting. Lists are compared as one value."""

    if isinstance(current, Mapping) and isinstance(proposed, Mapping):
        found = []
        for key in sorted(set(current) | set(proposed)):
            child = f"{path}.{key}" if path else str(key)
            if key not in current:
                found.append({"field": child, "change": "added", "proposed": proposed[key]})
            elif key not in proposed:
                found.append({"field": child, "change": "removed", "current": current[key]})
            else:
                found.extend(semantic_diff(current[key], proposed[key], child))
        return found
    if canonical_json(current) == canonical_json(proposed):
        return []
    return [{"field": path, "change": "modified", "current": current, "proposed": proposed}]


def require_amendment_scope(
    current: Mapping[str, object], proposed: Mapping[str, object]
) -> list[dict[str, object]]:
    """Return the diff, or refuse it if it is not exactly the permitted set of changes."""

    diff = semantic_diff(current, proposed)
    found = {item["field"]: item["change"] for item in diff}
    unrelated = sorted(name for name in found if found[name] != PERMITTED_CHANGES.get(name))
    if unrelated:
        raise AmendmentError(f"unrelated change: {found[unrelated[0]]} {unrelated[0]}")
    absent = sorted(set(PERMITTED_CHANGES) - set(found))
    if absent:
        raise AmendmentError(f"expected change is absent: {absent[0]}")
    expected = proposed_values(current)
    for item in diff:
        other = semantic_diff(expected[item["field"]], item["proposed"], item["field"])
        if other:
            raise AmendmentError(f"proposed value differs on {other[0]['field']}")
    return diff


def proposed_values(current: Mapping[str, object]) -> dict[str, object]:
    """Return the exact proposed value of every permitted change."""

    renderer = current["geometry"]["renderer"]
    return copy.deepcopy(
        {
            "version": VERSION + 1,
            "status": "draft",
            "unresolved_choices": UNRESOLVED_CHOICES,
            "geometry.renderer.implementation": COMPILED_RENDERER,
            "geometry.renderer.scope": (
                "valid proposals of isolated reconstruction in development and reserved "
                "categories; the joint alignment check stays on the reference"
            ),
            "geometry.renderer.reference": {
                "implementation": renderer["implementation"],
                "sha256": DEPTH_SHA256,
            },
            "geometry.renderer.qualification": QUALIFICATION,
            "geometry.renderer.execution_guard": EXECUTION_GUARD,
            "geometry.renderer.reserved_parity": PARITY_RULE,
            "execution.integrity_checks": {
                "rule": current["execution"]["integrity_checks"],
                "exception": _parity_exception(current),
            },
        }
    )


def _parity_exception(current: Mapping[str, object]) -> dict[str, object]:
    """Word the single exception to the reserved integrity rule."""

    n_scenes = len(planned_target_scenes(current))
    return {
        "applies_to": "geometry.renderer.reserved_parity only; the rule holds everywhere else",
        "allows": "exact comparison of the two renderers on the predeclared sample",
        "planned_scenes": n_scenes,
        "max_checks_per_scene": MAX_CHECKS_PER_SCENE,
        "max_checks": n_scenes * MAX_CHECKS_PER_SCENE,
        "renderer_choice": (
            "fixed from synthetic and development evidence before any reserved check"
        ),
        "authorization": "a separately authorized run under this version once it is frozen",
        "decided_by": ["equality", "coverage"],
        "excludes": [
            "labels",
            "timing",
            "tuning",
            "alternative selection",
            "performance summaries",
        ],
        "failure": "stops before publishing features or fitting; no change of renderer",
        "later_changes": (
            "explicit review and disclosure under execution.post_freeze_corrections"
        ),
    }


def build_draft(specification: Mapping[str, object]) -> dict[str, object]:
    """Derive the draft from the active specification without reading data or a binary."""

    current = validate_specification(specification)
    if fingerprint(current) != SPEC_FINGERPRINT:
        raise AmendmentError("the draft must start from the active specification")
    proposed = copy.deepcopy(current)
    for field, value in proposed_values(current).items():
        *parents, name = field.split(".")
        target = proposed
        for parent in parents:
            target = target[parent]
        target[name] = value
    body = {
        "schema": DRAFT_SCHEMA,
        "runnable": False,
        "current": {"version": VERSION, "fingerprint": SPEC_FINGERPRINT},
        # Copied so that editing the proposal in memory cannot also edit its recorded diff.
        "diff": copy.deepcopy(require_amendment_scope(current, proposed)),
        "proposed": proposed,
        "call_path_sha256": packaged_hashes(CALL_PATH),
        "evidence": copy.deepcopy(EVIDENCE),
    }
    return {**body, "draft_digest": draft_digest(body)}


def draft_digest(draft: Mapping[str, object]) -> str:
    """Hash a draft in its own domain, so it never equals a specification fingerprint."""

    body = {name: value for name, value in draft.items() if name != "draft_digest"}
    return hashlib.sha256(DRAFT_SCHEMA.encode() + b"\n" + canonical_json(body)).hexdigest()


def check_draft(draft: Mapping[str, object], specification: Mapping[str, object]) -> None:
    """Refuse a stored draft that differs from the one derived from the active specification."""

    expected = build_draft(specification)
    if not isinstance(draft, Mapping) or not isinstance(draft.get("proposed"), Mapping):
        raise AmendmentError("stored draft has no proposed specification")
    require_amendment_scope(specification, draft["proposed"])
    differing = semantic_diff(expected, draft)
    if differing:
        raise AmendmentError(f"stored draft differs on {differing[0]['field']}")

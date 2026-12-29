"""Inactive draft that would let isolated reconstruction use the compiled rasterizer.

The draft is a proposal for review. It is not a specification the installed
validator accepts, it does not select a renderer and it cannot authorize a run.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
from importlib import resources
import json
from pathlib import Path
import platform

from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation.renderer_parity import PARITY_RULE
from pose_verification.evaluation.run_guard import (
    CANDIDATE_SOURCE_SHA256,
    COMPILED_BINDING_SHA256,
    DEPTH_SHA256,
    PILOT_LIBRARY_SHA256,
    SPEC_FINGERPRINT,
)
from pose_verification.protocol.specification import (
    VERSION,
    canonical_json,
    fingerprint,
    validate_specification,
)
from pose_verification.rendering.compiled import COMPILE_FLAGS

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
}

QUALIFICATION = {
    "source": {"file": "rendering/triangle_depth.cpp", "sha256": CANDIDATE_SOURCE_SHA256},
    "binding": {"file": "rendering/compiled.py", "sha256": COMPILED_BINDING_SHA256},
    "library_sha256": PILOT_LIBRARY_SHA256,
    "build_record_sha256": "052a67084b82f34d6a5fc3f52b1df1e1942d490c6281fd891317fc5e0847efa7",
    "build": {
        "compiler": "clang++",
        "compiler_version": [
            "Apple clang version 21.0.0 (clang-2100.4.1.1)",
            "Target: arm64-apple-darwin27.2.0",
            "Thread model: posix",
        ],
        "flags": [*COMPILE_FLAGS, "-dynamiclib"],
        "architecture": "arm64",
    },
}

EXECUTION_GUARD = {
    "check": (
        "source, binding, library, build record, architecture and reference are verified "
        "before any computation or output write; a missing or different value stops the run"
    ),
    "compilation": "never implicit",
    "fallback": "none; no renderer is substituted for a run, category, view or proposal",
    "resume": "only with the same specification fingerprint and renderer qualification",
    "other_builds": "require their own development comparison and synthetic boundary tests",
    "reference_runs": "the Python renderer runs under its own specification and run identity",
    "development_features": (
        "fresh outputs of the configured renderer; features produced under another "
        "specification are comparison references and never inputs"
    ),
    "comparison_records": "never enter features, labels, fitting, predictions or decisions",
}

UNRESOLVED_CHOICES = [
    {
        "choice": "reserved_parity_rule",
        "detail": (
            "execution.integrity_checks allows keys, shapes, finiteness, ranges and hashes only. "
            "An exact comparison of reserved values is a further kind of check and needs an "
            "explicit decision."
        ),
    },
    {
        "choice": "development_feature_reuse",
        "detail": (
            "No current reader can accept features that keep an earlier specification identity. "
            "The draft requires fresh development outputs unless such a record is approved."
        ),
    },
    {
        "choice": "build_source_link",
        "detail": (
            "The build record names the source by path without its hash. The link from source to "
            "library rests on the pilot manifest."
        ),
    },
    {
        "choice": "qualified_host_scope",
        "detail": (
            "The comparison ran on one Apple M4. Whether the same library needs new boundary "
            "tests on another arm64 host is not fixed."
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
    "evaluation/support.py",
    "geometry/camera.py",
    "geometry/mesh.py",
    "geometry/transforms.py",
    "models/spatial_maps.py",
    "rendering/compiled.py",
    "rendering/depth.py",
    "rendering/triangle_depth.cpp",
)


class AmendmentError(ValueError):
    """Raised when the draft or its build evidence is not exactly the reviewed one."""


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
    return diff


def build_draft(specification: Mapping[str, object]) -> dict[str, object]:
    """Derive the draft from the active specification without reading data or a binary."""

    current = validate_specification(specification)
    if fingerprint(current) != SPEC_FINGERPRINT:
        raise AmendmentError("the draft must start from the active specification")
    proposed = copy.deepcopy(current)
    proposed["version"] = VERSION + 1
    proposed["status"] = "draft"
    proposed["unresolved_choices"] = copy.deepcopy(UNRESOLVED_CHOICES)
    proposed["geometry"]["renderer"].update(
        {
            "implementation": COMPILED_RENDERER,
            "scope": (
                "valid proposals of isolated reconstruction in development and reserved "
                "categories; the joint alignment check stays on the reference"
            ),
            "reference": {
                "implementation": current["geometry"]["renderer"]["implementation"],
                "sha256": DEPTH_SHA256,
            },
            "qualification": copy.deepcopy(QUALIFICATION),
            "execution_guard": dict(EXECUTION_GUARD),
            "reserved_parity": copy.deepcopy(PARITY_RULE),
        }
    )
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


def packaged_hashes(files: tuple[str, ...]) -> dict[str, str]:
    package = resources.files("pose_verification")
    return {
        name: hashlib.sha256(package.joinpath(name).read_bytes()).hexdigest() for name in files
    }


def build_problems(
    qualification: Mapping[str, object],
    *,
    library: Path | None,
    build_record: Path | None,
    architecture: str | None = None,
) -> list[str]:
    """Compare files with a qualification. The library is hashed and never loaded."""

    source, binding = qualification["source"], qualification["binding"]
    installed = packaged_hashes((source["file"], binding["file"], "rendering/depth.py"))
    problems = []
    if installed[source["file"]] != source["sha256"]:
        problems.append("rasterizer source differs from the qualified source")
    if installed[binding["file"]] != binding["sha256"]:
        problems.append("binding differs from the qualified binding")
    if installed["rendering/depth.py"] != DEPTH_SHA256:
        problems.append("reference renderer differs from the locked source")
    if (architecture or platform.machine()) != qualification["build"]["architecture"]:
        problems.append("machine architecture differs from the qualified build")
    if library is None or not Path(library).is_file():
        problems.append("compiled library is missing")
    elif sha256_file(Path(library)) != qualification["library_sha256"]:
        problems.append("compiled library differs from the qualified library")
    problems.extend(_record_problems(qualification, build_record))
    return problems


def require_qualified_build(
    qualification: Mapping[str, object],
    *,
    library: Path | None,
    build_record: Path | None,
    architecture: str | None = None,
) -> None:
    """Stop before any computation or write unless every build identity matches."""

    problems = build_problems(
        qualification, library=library, build_record=build_record, architecture=architecture
    )
    if problems:
        raise AmendmentError("; ".join(problems))


def _record_problems(qualification: Mapping[str, object], path: Path | None) -> list[str]:
    if path is None or not Path(path).is_file():
        return ["build record is missing"]
    problems = []
    if sha256_file(Path(path)) != qualification["build_record_sha256"]:
        problems.append("build record differs from the qualified record")
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return [*problems, "build record is not valid JSON"]
    candidate = record.get("candidate") if isinstance(record, dict) else None
    if not isinstance(candidate, dict):
        return [*problems, "build record is incomplete: candidate"]
    found = {
        **{name: candidate.get(name) for name in ("compiler", "compiler_version", "flags")},
        "architecture": record.get("architecture"),
        "library_sha256": record.get("candidate_library_sha256"),
    }
    expected = {**qualification["build"], "library_sha256": qualification["library_sha256"]}
    for name, value in expected.items():
        if found[name] is None:
            problems.append(f"build record is incomplete: {name}")
        elif found[name] != value:
            problems.append(f"build record differs on {name}")
    return problems

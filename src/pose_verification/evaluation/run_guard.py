"""Identity, scope and manifest checks for isolated reconstruction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
import platform
import shutil
import sys
from pathlib import Path

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.inference_view import require_development_scope
from pose_verification.protocol.specification import (
    fingerprint,
    load_specification,
    require_frozen,
    validate_specification,
)
from pose_verification.rendering.compiled import COMPILE_FLAGS, candidate_source_path
from pose_verification.rendering.depth import render_depth
from pose_verification.rendering.observer import default_renderer_is_python

DESIGN_SHA256 = "6caf573b4793bc2ef9d702fa982408b16d109865668524816e2389cb14e133a6"
SPEC_FINGERPRINT = "a7aaf4a915e387eb991a511348c1dd95e76d2777370d4aa138d1bb3d92727ad5"
LOCK_SHA256 = "60223f6b7004bdfa0258f9ac56689f95e0bab975674cf4569a60f1cd07148e6f"
DEPTH_SHA256 = "60c2d98b384a8cee5b1f9ae420716c1a52f63c20cc6ce9614a569bd5648f2d42"
CANDIDATE_SOURCE_SHA256 = "f41d5d356121f8b541d0e782ff6a1c9794a71a697bc31b27343a6b5c82251041"
COMPILED_BINDING_SHA256 = "b3a2bbf0a4c171065f495d721be11404ee290c9a8c56065a9cd169e8db26677b"
PILOT_LIBRARY_SHA256 = "8a91475e5be8e124ae0a27a7555a4dc68d5714684a41ab66f6ffa536780a9932"
EXPECTED_LOCKED_SOURCES = 88
MIN_FREE_BYTES = 20 * 1024**3


class IdentityError(ValueError):
    """Raised when a locked identity does not match."""


def verify_locked_identities(
    *,
    workspace: Path,
    specification_path: Path,
    lock_path: Path,
    design_path: Path,
) -> dict[str, object]:
    workspace = Path(workspace)
    design_hash = sha256_file(design_path)
    if design_hash != DESIGN_SHA256:
        raise IdentityError("design SHA-256 does not match the frozen identity")
    specification = load_specification(specification_path)
    validate_specification(specification)
    require_frozen(specification)
    spec_fingerprint = fingerprint(specification)
    if spec_fingerprint != SPEC_FINGERPRINT:
        raise IdentityError("active specification fingerprint does not match")
    lock_hash = sha256_file(lock_path)
    if lock_hash != LOCK_SHA256:
        raise IdentityError("lock SHA-256 does not match the frozen identity")
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    sources = lock.get("source", {})
    if len(sources) != EXPECTED_LOCKED_SOURCES:
        raise IdentityError("lock inventory does not contain 88 sources")
    mismatches = []
    for relative, expected in sources.items():
        path = workspace / relative
        if not path.is_file() or sha256_file(path) != expected:
            mismatches.append(relative)
    if mismatches:
        raise IdentityError(f"locked source hash conflict: {mismatches[0]}")
    depth_path = workspace / "src/pose_verification/rendering/depth.py"
    if sha256_file(depth_path) != DEPTH_SHA256:
        raise IdentityError("rendering/depth.py SHA-256 does not match the lock")
    if not default_renderer_is_python() or render_depth.__module__ != (
        "pose_verification.rendering.depth"
    ):
        raise IdentityError("default renderer import is not the locked Python implementation")
    return {
        "design_sha256": design_hash,
        "specification_fingerprint": spec_fingerprint,
        "lock_sha256": lock_hash,
        "depth_sha256": DEPTH_SHA256,
        "n_locked_sources": len(sources),
        "locked_sources_match": True,
        "default_renderer": "pose_verification.rendering.depth.render_depth",
    }


def verify_candidate_identities(
    *,
    workspace: Path,
    library_path: Path | None,
    compile_record_path: Path | None,
) -> dict[str, object]:
    source = candidate_source_path()
    binding = workspace / "src/pose_verification/rendering/compiled.py"
    payload = {
        "source_sha256": sha256_file(source),
        "binding_sha256": sha256_file(binding),
        "expected_source_sha256": CANDIDATE_SOURCE_SHA256,
        "expected_binding_sha256": COMPILED_BINDING_SHA256,
        "library_path": None if library_path is None else str(library_path),
        "qualified": False,
        "reason": None,
    }
    if payload["source_sha256"] != CANDIDATE_SOURCE_SHA256:
        payload["reason"] = "candidate source hash does not match the pilot report"
        return payload
    if payload["binding_sha256"] != COMPILED_BINDING_SHA256:
        payload["reason"] = "candidate binding hash does not match the pilot report"
        return payload
    if library_path is None or not Path(library_path).is_file():
        payload["reason"] = "candidate library is unavailable"
        return payload
    library_hash = sha256_file(Path(library_path))
    payload["library_sha256"] = library_hash
    if compile_record_path is not None and Path(compile_record_path).is_file():
        record = json.loads(Path(compile_record_path).read_text(encoding="utf-8"))
        flags = record.get("candidate", {}).get("flags") or record.get("flags") or []
        required = set(COMPILE_FLAGS) | {"-dynamiclib"}
        if not required.issubset(set(flags)):
            payload["reason"] = "candidate compile flags are incomplete"
            return payload
        if "-ffast-math" in flags or "-ffp-contract=fast" in flags:
            payload["reason"] = "candidate compile flags enable fast-math or contraction"
            return payload
        payload["compiler"] = record.get("candidate", {}).get("compiler")
        payload["compiler_version"] = record.get("candidate", {}).get("compiler_version")
        payload["flags"] = flags
    if library_hash != PILOT_LIBRARY_SHA256:
        payload["reason"] = "candidate library hash differs from the pilot binary"
        payload["library_reused"] = False
    else:
        payload["library_reused"] = True
    payload["qualified"] = payload.get("reason") is None
    if payload["qualified"] is False and payload.get("reason") is None:
        payload["reason"] = "candidate identity is incomplete"
    return payload


SCIENTIFIC_CODE = (
    "src/pose_verification/datasets/inference_view.py",
    "src/pose_verification/evaluation/eligibility.py",
    "src/pose_verification/evaluation/evidence_cache.py",
    "src/pose_verification/evaluation/feature_store.py",
    "src/pose_verification/evaluation/feature_worker.py",
    "src/pose_verification/evaluation/isolated_features.py",
    "src/pose_verification/evaluation/observer_evidence.py",
    "src/pose_verification/evaluation/renderer_dispatch.py",
    "src/pose_verification/evaluation/support.py",
    "src/pose_verification/rendering/depth.py",
)
CANDIDATE_CODE = (
    "src/pose_verification/rendering/compare.py",
    "src/pose_verification/rendering/compiled.py",
    "src/pose_verification/rendering/observer.py",
    "src/pose_verification/rendering/triangle_depth.cpp",
)
# These may change between invocations of one run. Each invocation records them.
SCHEDULING_CODE = (
    "src/pose_verification/cli/reconstruct_features.py",
    "src/pose_verification/evaluation/reconstruction_schedule.py",
    "src/pose_verification/evaluation/run_accounting.py",
    "src/pose_verification/evaluation/run_guard.py",
    "src/pose_verification/evaluation/run_telemetry.py",
    "src/pose_verification/thread_limits.py",
)
RENDERER_CHECK_CODE = (
    "src/pose_verification/datasets/synthetic_scenes.py",
    "src/pose_verification/evaluation/renderer_parity.py",
    "src/pose_verification/evaluation/renderer_rehearsal.py",
    "src/pose_verification/rendering/qualification.py",
)
DOWNSTREAM_CODE = (
    "src/pose_verification/evaluation/cache_consume.py",
    "src/pose_verification/evaluation/label_store.py",
    "src/pose_verification/evaluation/reconcile_features.py",
)
INPUT_FIELDS = (
    "scope",
    "specification_fingerprint",
    "lock_sha256",
    "design_sha256",
    "depth_sha256",
    "ordered_view_keys",
    "camera_policy",
    "renderer",
    "renderer_identity",
    "smoke_only",
    "skip_candidate",
    "preflight_sha256",
)


def code_hashes(workspace: Path, relatives: tuple[str, ...]) -> dict[str, str]:
    workspace = Path(workspace)
    return {name: sha256_file(workspace / name) for name in relatives}


def identity_record(
    *,
    workspace: Path,
    manifest: Mapping[str, object],
    candidate: Mapping[str, object],
) -> dict[str, object]:
    return {
        "scientific": code_hashes(workspace, SCIENTIFIC_CODE),
        "candidate": {
            "code": code_hashes(workspace, CANDIDATE_CODE),
            "library_sha256": candidate.get("library_sha256"),
            "source_sha256": candidate.get("source_sha256"),
            "binding_sha256": candidate.get("binding_sha256"),
            "qualified": bool(candidate.get("qualified")),
        },
        "inputs": {field: manifest.get(field) for field in INPUT_FIELDS},
    }


def invocation_record(
    *,
    workspace: Path,
    first_manifest: Mapping[str, object],
    execution: Mapping[str, object],
) -> dict[str, object]:
    """Describe the code of one invocation and its changes since the run was created."""

    code = {
        "feature_affecting": code_hashes(workspace, SCIENTIFIC_CODE + CANDIDATE_CODE),
        "scheduling": code_hashes(workspace, SCHEDULING_CODE),
        "renderer_checks": code_hashes(workspace, RENDERER_CHECK_CODE),
        "downstream": code_hashes(workspace, DOWNSTREAM_CODE),
    }
    recorded = first_manifest.get("code") or {}
    return {
        "schema": "reconstruction_invocation_v1",
        "code": code,
        "changed_since_first": {
            group: [name for name, value in hashes.items() if recorded.get(name) != value]
            for group, hashes in code.items()
        },
        "execution": dict(execution),
    }


def require_matching_manifest(stored: Mapping[str, object], current: Mapping[str, object]) -> None:
    require_resume_identity(stored, current)


def require_resume_identity(stored: Mapping[str, object], current: Mapping[str, object]) -> None:
    stored_identity = stored.get("identity")
    current_identity = current.get("identity")
    if not isinstance(stored_identity, Mapping) or not isinstance(current_identity, Mapping):
        raise IdentityError(
            "stored run manifest lacks scientific, candidate and input identity groups"
        )
    _require_hash_group(
        "scientific implementation",
        stored_identity.get("scientific"),
        current_identity.get("scientific"),
    )
    stored_candidate = stored_identity.get("candidate")
    current_candidate = current_identity.get("candidate")
    if not isinstance(stored_candidate, Mapping) or not isinstance(current_candidate, Mapping):
        raise IdentityError("stored run manifest lacks candidate identity")
    _require_hash_group(
        "candidate implementation",
        stored_candidate.get("code"),
        current_candidate.get("code"),
    )
    for field in ("library_sha256", "source_sha256", "binding_sha256", "qualified"):
        if stored_candidate.get(field) != current_candidate.get(field):
            raise IdentityError(f"stored candidate identity differs on {field}")
    stored_inputs = stored_identity.get("inputs")
    current_inputs = current_identity.get("inputs")
    if not isinstance(stored_inputs, Mapping) or not isinstance(current_inputs, Mapping):
        raise IdentityError("stored run manifest lacks input identity")
    for field in INPUT_FIELDS:
        if stored_inputs.get(field) != current_inputs.get(field):
            raise IdentityError(f"stored input identity differs on {field}")


def _require_hash_group(label: str, stored: object, current: object) -> None:
    if not isinstance(stored, Mapping) or not isinstance(current, Mapping):
        raise IdentityError(f"stored {label} hashes are missing")
    if set(stored) != set(current):
        raise IdentityError(f"stored {label} hash inventory differs")
    for name, expected in stored.items():
        if current.get(name) != expected:
            raise IdentityError(f"stored {label} differs on {name}")


def check_disk_space(path: Path, *, minimum_bytes: int = MIN_FREE_BYTES) -> dict[str, int]:
    usage = shutil.disk_usage(path)
    if usage.free < minimum_bytes:
        raise RuntimeError(
            f"insufficient free disk space: {usage.free} bytes available, "
            f"{minimum_bytes} required"
        )
    return {"free_bytes": int(usage.free), "total_bytes": int(usage.total)}


def environment_record() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "processor": platform.processor(),
        "thread_limits": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }


def ordered_plan(view_keys: Sequence[str], *, scope: str) -> dict[str, object]:
    require_development_scope(scope)
    keys = list(view_keys)
    if len(keys) != len(set(keys)):
        raise IdentityError("ordered key plan contains duplicates")
    return {
        "scope": scope,
        "n_views": len(keys),
        "ordered_view_keys": keys,
    }

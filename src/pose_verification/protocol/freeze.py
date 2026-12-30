"""Lock manifest of the active specification and the separate record that issues it.

The lock hashes every package file. The issuance record names the lock by hash, so it
is the one package file the lock cannot contain. Issuing a version grants no permission
to read data or to start a run.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import metadata, resources
import json
from pathlib import Path
import platform

from pose_verification.datasets.archives import sha256_file
from pose_verification.protocol.certification import certification_fingerprint
from pose_verification.protocol.renderer_amendment import require_amendment_scope
from pose_verification.protocol.specification import (
    CORRECTED_FINGERPRINT,
    CORRECTED_VERSION,
    DRAFT_FINGERPRINT,
    DRAFT_VERSION,
    PRECEDING_FINGERPRINT,
    PRECEDING_VERSION,
    PREVIOUS_FINGERPRINT,
    PREVIOUS_VERSION,
    REFERENCE_RENDERER_FINGERPRINT,
    REFERENCE_RENDERER_VERSION,
    SPECIFICATION_FILE,
    VERSION,
    fingerprint,
    require_frozen,
)

LOCK_SCHEMA = "transfer_lock_manifest"
ISSUANCE_SCHEMA = "transfer_lock_issuance"
ISSUANCE_FILE = "issued_lock.json"
PACKAGE = "src/pose_verification"
SOURCE_SUFFIXES = (".py", ".cpp", ".json")
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")
DISTRIBUTIONS = ("numpy", "scikit-learn", "torch", "pillow")
HISTORICAL_LOCKS = {
    DRAFT_VERSION: "1099757864fe5dd6d14c419b21024533e773e8b087765a14778d8c3c9864c3b6",
    PREVIOUS_VERSION: "e6e464aee420b314a39f1b99e3c8074654f87e68586dbe8b6a8387146ce83cd3",
    REFERENCE_RENDERER_VERSION: "60223f6b7004bdfa0258f9ac56689f95e0bab975674cf4569a60f1cd07148e6f",
    PRECEDING_VERSION: "3e0f0aa728fc5a552485792fb7a0b72769d37193b4c73ac08fe90da15cd27011",
    CORRECTED_VERSION: "6e7ba0156052e23c00e83f223d097519cad2200cf978bc85da458cc8a66c3010",
}
HISTORICAL_FINGERPRINTS = {
    DRAFT_VERSION: DRAFT_FINGERPRINT,
    PREVIOUS_VERSION: PREVIOUS_FINGERPRINT,
    REFERENCE_RENDERER_VERSION: REFERENCE_RENDERER_FINGERPRINT,
    PRECEDING_VERSION: PRECEDING_FINGERPRINT,
    CORRECTED_VERSION: CORRECTED_FINGERPRINT,
}
# Identities that a run enforces itself, because they belong to one machine or one run.
ENFORCED_BY_RUN = (
    "local qualification record and operator attestation",
    "host properties and compiled library bytes",
    "input file hashes of every view",
    "ordered view keys and run options",
    "parity evidence of the run",
)
PENDING_REQUIREMENTS = (
    "structural evidence compatibility record",
    "identity of the current reserved inputs",
    "additional scene folder check",
    "isolated_reconstruction",
    "bounded_memory_cache",
    "geometry.renderer.reserved_parity",
    "review of the reserved reconstruction and outer runner code",
)


class LockError(ValueError):
    """Raised when a lock cannot be built, verified or issued."""


def package_sources(workspace: Path) -> dict[str, str]:
    """Hash every package file that can affect execution, except the issuance record."""

    workspace = Path(workspace)
    return {
        path.relative_to(workspace).as_posix(): sha256_file(path)
        for path in sorted((workspace / PACKAGE).rglob("*"))
        if path.is_file() and path.suffix in SOURCE_SUFFIXES and path.name != ISSUANCE_FILE
    }


def installed_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        **{name: metadata.version(name) for name in DISTRIBUTIONS},
    }


def build_lock(
    *,
    workspace: Path,
    specification: Mapping[str, object],
    design_sha256: str,
    geometry_record: Mapping[str, object],
    geometry_sha256: str,
    structural_evidence: Mapping[str, str],
) -> dict[str, object]:
    """Describe the exact implementation of a frozen specification. No data is read."""

    require_frozen(specification)
    if geometry_record.get("specification_fingerprint") != fingerprint(specification):
        raise LockError("the geometry record belongs to another specification")
    workspace = Path(workspace)
    return {
        "schema": LOCK_SCHEMA,
        "status": specification["status"],
        "specification": {
            "path": f"{PACKAGE}/protocol/{SPECIFICATION_FILE}",
            "version": specification["version"],
            "fingerprint": fingerprint(specification),
        },
        "historical": [
            {
                "version": version,
                "fingerprint": HISTORICAL_FINGERPRINTS[version],
                "lock_sha256": lock_sha256,
            }
            for version, lock_sha256 in HISTORICAL_LOCKS.items()
        ],
        "changes_from_preceding_version": [
            {"field": item["field"], "change": item["change"]}
            for item in require_amendment_scope(specification)
        ],
        "design_sha256": design_sha256,
        "geometry_instance": {
            "sha256": geometry_sha256,
            "certification_fingerprint": certification_fingerprint(geometry_record),
            "rebound_from": geometry_record.get("rebound_from"),
            "authorizes_outer_run": False,
        },
        "structural_evidence": {
            "digests": dict(structural_evidence),
            "digest_basis": (
                "computed when this lock was built, not when the evidence was measured"
            ),
        },
        "source": package_sources(workspace),
        "dependencies": {
            **{name: sha256_file(workspace / name) for name in DEPENDENCY_FILES},
            "installed": installed_versions(),
        },
        "not_locked": {
            f"{PACKAGE}/protocol/{ISSUANCE_FILE}": "holds the hash of this lock",
        },
        "enforced_by_run": list(ENFORCED_BY_RUN),
        "pending_requirements": list(PENDING_REQUIREMENTS),
        "authorizes_outer_run": False,
    }


def lock_problems(
    lock: Mapping[str, object], *, workspace: Path, specification: Mapping[str, object]
) -> list[str]:
    """Compare a lock with the source tree, dependencies and specification."""

    workspace = Path(workspace)
    problems = []
    if lock.get("schema") != LOCK_SCHEMA or lock.get("status") != "frozen":
        problems.append("lock is not a frozen lock manifest")
    recorded = lock.get("specification") or {}
    if (recorded.get("version"), recorded.get("fingerprint")) != (
        VERSION,
        fingerprint(specification),
    ):
        problems.append("lock belongs to another specification")
    sources = lock.get("source") or {}
    if not sources:
        problems.append("lock lists no sources")
    current = package_sources(workspace)
    problems += [
        f"locked source hash conflict: {name}"
        for name, expected in sources.items()
        if current.get(name) != expected
    ]
    dependencies = lock.get("dependencies") or {}
    for name in DEPENDENCY_FILES:
        path = workspace / name
        if not path.is_file() or sha256_file(path) != dependencies.get(name):
            problems.append(f"dependency file differs from the lock: {name}")
    if dependencies.get("installed") != installed_versions():
        problems.append("installed versions differ from the lock")
    return problems


def unlisted_sources(lock: Mapping[str, object], workspace: Path) -> list[str]:
    """Name package files added after the lock. They were not reviewed with it."""

    return sorted(set(package_sources(workspace)) - set(lock["source"]))


def issuance_record(lock: Mapping[str, object], lock_sha256: str) -> dict[str, object]:
    return {
        "schema": ISSUANCE_SCHEMA,
        "version": lock["specification"]["version"],
        "specification_fingerprint": lock["specification"]["fingerprint"],
        "lock_sha256": lock_sha256,
        "authorizes_outer_run": False,
    }


def record_bytes(payload: object) -> bytes:
    """Return the one stored form of a protocol record."""

    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def packaged_issuance() -> dict[str, object]:
    """Return the record of the issued lock, or refuse a version that was only staged."""

    path = resources.files("pose_verification.protocol").joinpath(ISSUANCE_FILE)
    if not path.is_file():
        raise LockError(f"specification version {VERSION} has not been issued")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != ISSUANCE_SCHEMA or payload.get("version") != VERSION:
        raise LockError("the issued lock belongs to another specification version")
    return payload

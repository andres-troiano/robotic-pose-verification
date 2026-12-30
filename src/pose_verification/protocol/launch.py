"""Decide whether transfer may start. A frozen specification alone never allows it.

The decision takes records supplied by the caller and opens no data. The outer driver
calls ``require_transfer_launch`` before it opens a label, fits a model or reuses a fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pose_verification.datasets.category_plan import TRANSFER
from pose_verification.evaluation.renderer_parity import (
    COMPARISON_CODE,
    planned_target_scenes,
    summarize_parity,
)
from pose_verification.protocol.original_run_timing import measurement_limit
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    fingerprint,
    lookup,
    require_frozen,
)
from pose_verification.protocol.structural_evidence import COMPATIBILITY_SCHEMA, UNVERIFIED
from pose_verification.rendering.qualification import packaged_hashes

OUTSTANDING_GATES = ("isolated_reconstruction", "bounded_memory_cache")


class LaunchBlocked(ValueError):
    """Raised while any mandatory evidence, gate or check is missing."""


def require_transfer_launch(**evidence) -> None:
    """Stop unless ``transfer_launch_problems`` finds nothing."""

    problems = transfer_launch_problems(**evidence)
    if problems:
        raise LaunchBlocked("; ".join(problems))


def transfer_launch_problems(
    *,
    specification: Mapping[str, object],
    lock_sha256: str,
    compatibility: Mapping[str, object] | None,
    expected_compatibility: Mapping[str, object] | None,
    input_check: Mapping[str, object] | None = None,
    additional_scenes: Sequence[str] | None = None,
    gates: Mapping[str, Mapping[str, object]] | None = None,
    expected_gates: Mapping[str, Mapping[str, object]] | None = None,
    parity: Mapping[str, object] | None = None,
    unlisted_sources: Sequence[str] = (),
) -> list[str]:
    """List everything that still blocks transfer.

    ``expected_compatibility`` must be derived again from the original evidence, and
    ``expected_gates`` from the prepared outputs, so a stored record is accepted only if
    it is still what that evidence supports. A status alone never passes a gate.
    ``additional_scenes`` is ``None`` until the folder check has run.
    """

    require_frozen(specification)
    active = {"specification_fingerprint": fingerprint(specification), "lock_sha256": lock_sha256}
    problems = [
        *compatibility_problems(compatibility, expected_compatibility, active),
        *input_problems(input_check, compatibility, specification, active),
    ]
    if additional_scenes is None:
        problems.append("additional scene folders have not been checked")
    elif additional_scenes:
        problems.append(f"unplanned scene folder: {additional_scenes[0]}")
    for name in OUTSTANDING_GATES:
        gate = (gates or {}).get(name)
        if gate is None or gate.get("status") != "passed":
            problems.append(f"outstanding gate: {name}")
        elif not _bound(gate, active):
            problems.append(f"gate belongs to another version: {name}")
        elif gate.get("scope") != TRANSFER:
            problems.append(f"{gate.get('scope')} gate cannot stand in for transfer: {name}")
        elif gate != (expected_gates or {}).get(name):
            problems.append(f"gate is not supported by the prepared outputs: {name}")
    problems += parity_problems(parity, specification)
    problems += [f"package file was added after the lock: {name}" for name in unlisted_sources]
    return problems


def identity_problems(identities: Mapping[str, object], active: Mapping[str, object]) -> list[str]:
    """Require the running code to be exactly what the issued lock lists."""

    problems = []
    if (
        identities.get("locked_sources_match") is not True
        or not active["lock_sha256"]
        or identities.get("specification_fingerprint") != active["specification_fingerprint"]
    ):
        problems.append("the running code is not verified against the issued lock")
    unlisted = identities.get("unlisted_sources")
    if unlisted is None:
        problems.append("package files outside the lock were not checked")
    else:
        problems += [f"package file was added after the lock: {name}" for name in unlisted]
    return problems


def planned_input_files(specification: Mapping[str, object]) -> int:
    """Count CAD, two files per scene, three per view and one calibration."""

    return 1 + sum(
        1 + 2 * item["inventory"]["scenes"] + 3 * item["inventory"]["views"]
        for item in lookup(specification, "data.categories").values()
    )


def _bound(record: Mapping[str, object], active: Mapping[str, str]) -> bool:
    return all(record.get(name) == value for name, value in active.items())


def compatibility_problems(
    record: Mapping[str, object] | None,
    expected: Mapping[str, object] | None,
    active: Mapping[str, str],
) -> list[str]:
    if record is None:
        return ["structural evidence has no compatibility record for this version"]
    if record.get("schema") != COMPATIBILITY_SCHEMA or not _bound(record, active):
        return ["structural evidence belongs to another version or is not a compatibility record"]
    if expected is None or record != expected:
        return ["compatibility record is not supported by the original evidence"]
    return [
        f"structural check is unverified: {item['condition']}: {item['problems'][0]}"
        for item in record["checks"]
        if item["status"] == UNVERIFIED
    ]


def input_problems(
    check: Mapping[str, object] | None,
    compatibility: Mapping[str, object] | None,
    specification: Mapping[str, object],
    active: Mapping[str, str],
) -> list[str]:
    if check is None:
        return ["current inputs have not been compared with the original identities"]
    if not _bound(check, active):
        return ["input check belongs to another version"]
    problems = [f"input check: {problem}" for problem in check["problems"]]
    if set(check["categories"]) != set(ALL_CATEGORIES):
        problems.append("input check does not cover every category")
    origin = (compatibility or {}).get("origin") or {}
    original = origin.get("input_archives") or {}
    if not original or any(check["archives"].get(name) != value for name, value in original.items()):
        problems.append("input check used other archive identities")
    if check["n_files"] != planned_input_files(specification):
        problems.append("input check does not cover every planned file")
    if not _older_than_the_run(check, origin):
        problems.append("an input was modified after the original measurement began")
    return problems


def _older_than_the_run(check: Mapping[str, object], origin: Mapping[str, object]) -> bool:
    """Apply the manifest time to every file, except where the reviewed run has its own limit."""

    started, latest = origin.get("run_manifest_modified_ns"), check["latest_modified_ns"]
    limit = measurement_limit(origin)
    if limit is None:
        return None not in (started, latest) and latest < started
    times = check.get("times") or {}
    manifest, measured = times.get("run_manifest_rule"), times.get("measurement_rule")
    if not manifest or not measured:
        return False
    found = [manifest["latest_modified_ns"], measured["latest_modified_ns"], measured["latest_changed_ns"]]
    return (
        None not in found
        and manifest["n_files"] + measured["n_files"] == check["n_files"]
        and latest == max(found[:2])
        and found[0] < started
        and max(found[1:]) < limit["before_ns"]
    )


def parity_problems(
    evidence: Mapping[str, object] | None,
    specification: Mapping[str, object],
    *,
    scope: str = TRANSFER,
) -> list[str]:
    """Check stored parity evidence. Launching always uses the default scope."""

    if evidence is None:
        return ["reserved renderer parity is missing"]
    if evidence.get("scope") != scope:
        return [f"{evidence.get('scope')} parity cannot stand in for reserved parity"]
    if evidence.get("specification_fingerprint") != fingerprint(specification):
        return ["reserved renderer parity belongs to another version"]
    if evidence.get("comparison_code") != packaged_hashes(COMPARISON_CODE):
        return ["comparison code changed since the reserved parity check"]
    selection = evidence["selection"]
    scenes = [(item["category"], item["scene"]) for item in selection["scenes"]]
    if scenes != planned_target_scenes(specification):
        return ["reserved renderer parity does not cover the planned scenes"]
    limit = specification["execution"]["integrity_checks"]["exception"]["max_checks"]
    if len(selection["candidate_keys"]) > limit:
        return ["reserved renderer parity exceeds the predeclared sample"]
    result = summarize_parity(selection, evidence["comparisons"])
    if result != evidence.get("result") or result["passed"] is not True:
        return ["reserved renderer parity did not pass"]
    return []

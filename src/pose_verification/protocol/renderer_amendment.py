"""Permitted differences between the reference-renderer version and the active one."""

from __future__ import annotations

from collections.abc import Mapping

from pose_verification.protocol.specification import (
    build_specification,
    canonical_json,
    packaged_reference_renderer_specification,
)

# Identity of the version itself. A frozen version has the same status and no open choice.
VERSION_CHANGES = {"version": "modified"}
# The scientific and execution changes reviewed for the compiled renderer.
RENDERER_CHANGES = {
    "geometry.renderer.implementation": "modified",
    "geometry.renderer.scope": "added",
    "geometry.renderer.reference": "added",
    "geometry.renderer.qualification": "added",
    "geometry.renderer.execution_guard": "added",
    "geometry.renderer.reserved_parity": "added",
    "execution.integrity_checks": "modified",
}
# The resolved policy for structural checks measured under the preceding version.
EVIDENCE_CHANGES = {"execution.structural_evidence": "added"}
PERMITTED_CHANGES = {**VERSION_CHANGES, **RENDERER_CHANGES, **EVIDENCE_CHANGES}


class AmendmentError(ValueError):
    """Raised when a version differs from its base by anything but the reviewed changes."""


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


def require_amendment_scope(proposed: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the diff from the base version, or refuse anything but the reviewed changes."""

    diff = semantic_diff(packaged_reference_renderer_specification(), proposed)
    found = {item["field"]: item["change"] for item in diff}
    unrelated = sorted(name for name in found if found[name] != PERMITTED_CHANGES.get(name))
    if unrelated:
        raise AmendmentError(f"unrelated change: {found[unrelated[0]]} {unrelated[0]}")
    absent = sorted(set(PERMITTED_CHANGES) - set(found))
    if absent:
        raise AmendmentError(f"expected change is absent: {absent[0]}")
    differing = semantic_diff(build_specification(), proposed)
    if differing:
        raise AmendmentError(f"proposed value differs on {differing[0]['field']}")
    return diff

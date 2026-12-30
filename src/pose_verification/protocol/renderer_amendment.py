"""Permitted differences between the preceding frozen version and the active one."""

from __future__ import annotations

from collections.abc import Mapping

from pose_verification.protocol.specification import (
    build_specification,
    canonical_json,
    packaged_preceding_specification,
)

# The reviewed post-freeze correction above the preceding frozen version.
PERMITTED_CHANGES = {
    "version": "modified",
    "execution.structural_evidence.before_use": "modified",
}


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
    """Return the diff from the preceding version, or refuse anything but the reviewed changes."""

    diff = semantic_diff(packaged_preceding_specification(), proposed)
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

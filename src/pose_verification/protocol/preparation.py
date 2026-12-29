"""Decide whether seven-category features may be prepared.

This is a narrower permission than launching an outer fold. The reconstruction and cache
gates and the reserved renderer comparison are products of preparation, so they are
listed here as pending and stay mandatory in ``require_transfer_launch``.

No reviewed command writes the input receipts for real data yet. Preparation in transfer
scope is therefore always blocked, whatever evidence is supplied.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, category_plan
from pose_verification.datasets.synthetic_scenes import SyntheticInputReceipt, synthetic_tree_sha256
from pose_verification.evaluation.renderer_dispatch import PYTHON_IDENTITY, RendererSelection
from pose_verification.preprocessing.storage import fingerprint as content_fingerprint
from pose_verification.protocol.launch import (
    OUTSTANDING_GATES,
    LaunchBlocked,
    compatibility_problems,
    input_problems,
)
from pose_verification.protocol.specification import fingerprint, lookup, require_frozen

PENDING_AFTER_PREPARATION = ("reserved_renderer_parity", *OUTSTANDING_GATES)
UNAVAILABLE_COMMANDS = (
    "no reviewed command compares the current inputs with their archives",
    "no reviewed command records the check for additional scene folders",
)


@dataclass(frozen=True)
class PreparationEvidence:
    """Records needed before the first scene is read.

    ``expected_compatibility`` must be derived again from the original evidence.
    ``inputs`` is a ``SyntheticInputReceipt`` for generated files.
    """

    compatibility: Mapping[str, object] | None = None
    expected_compatibility: Mapping[str, object] | None = None
    inputs: object = None


def require_feature_preparation(
    *,
    scope: str,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence | None,
) -> dict[str, object]:
    """Stop on any problem, then return the record that binds a run to this evidence."""

    problems = feature_preparation_problems(
        scope=scope,
        specification=specification,
        identities=identities,
        selection=selection,
        evidence=evidence,
    )
    if problems:
        raise LaunchBlocked("; ".join(problems))
    return {
        "schema": "feature_preparation",
        "scope": scope,
        "specification_fingerprint": identities["specification_fingerprint"],
        "lock_sha256": identities["lock_sha256"],
        "renderer_identity": dict(selection.identity),
        "compatibility_sha256": content_fingerprint(evidence.compatibility),
        "inputs": evidence.inputs.record,
        "pending": list(PENDING_AFTER_PREPARATION),
        "authorizes_outer_run": False,
    }


def feature_preparation_problems(
    *,
    scope: str,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence | None,
) -> list[str]:
    """List everything that blocks feature preparation. No file is opened."""

    require_frozen(specification)
    if scope not in ("transfer", SYNTHETIC_TRANSFER):
        return [f"feature preparation does not apply to {scope} scope"]
    if not isinstance(evidence, PreparationEvidence):
        return ["preparation evidence is missing or untyped"]
    active = {
        "specification_fingerprint": fingerprint(specification),
        "lock_sha256": identities.get("lock_sha256"),
    }
    problems = [
        *_identity_problems(identities, active),
        *_renderer_problems(scope, selection, specification),
        *compatibility_problems(evidence.compatibility, evidence.expected_compatibility, active),
    ]
    if scope == SYNTHETIC_TRANSFER:
        return problems + _synthetic_input_problems(evidence.inputs, active)
    return problems + _real_input_problems(evidence, specification, active)


def _identity_problems(identities: Mapping[str, object], active: Mapping[str, object]) -> list[str]:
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


def _renderer_problems(
    scope: str, selection: RendererSelection, specification: Mapping[str, object]
) -> list[str]:
    if scope == "transfer":
        # ``RendererSelection`` is not evidence of an attested build for reserved data.
        return ["no renderer selection exists for reserved data"]
    if selection.scope != scope:
        return [f"renderer was selected for {selection.scope} scope"]
    if not selection.compiled:
        # Clean clones have no compiled build and exercise the path with the reference.
        return [] if dict(selection.identity) == PYTHON_IDENTITY else ["unknown reference renderer"]
    if selection.identity.get("implementation") != lookup(
        specification, "geometry.renderer.implementation"
    ):
        return ["features require the configured compiled renderer"]
    return []


def _synthetic_input_problems(receipt: object, active: Mapping[str, object]) -> list[str]:
    if not isinstance(receipt, SyntheticInputReceipt):
        return ["generated inputs have no typed receipt"]
    problems = []
    if (
        receipt.specification_fingerprint != active["specification_fingerprint"]
        or receipt.lock_sha256 != active["lock_sha256"]
    ):
        problems.append("input receipt belongs to another version")
    if receipt.scope != SYNTHETIC_TRANSFER:
        problems.append("input receipt does not cover every category")
    elif receipt.tree_sha256 != synthetic_tree_sha256(category_plan(SYNTHETIC_TRANSFER)):
        problems.append("input receipt describes other files")
    if receipt.additional_scenes:
        problems.append(f"unplanned scene folder: {receipt.additional_scenes[0]}")
    return problems


def _real_input_problems(
    evidence: PreparationEvidence,
    specification: Mapping[str, object],
    active: Mapping[str, object],
) -> list[str]:
    check = evidence.inputs
    if check is not None and not isinstance(check, Mapping):
        found = ["synthetic or untyped input evidence cannot qualify real inputs"]
    else:
        found = input_problems(check, evidence.compatibility, specification, active)
    return [*found, *UNAVAILABLE_COMMANDS]

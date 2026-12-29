"""Decide whether seven-category features may be prepared.

This is a narrower permission than launching an outer fold. The reconstruction and cache
gates and the reserved renderer comparison are products of preparation, so they are
listed here as pending and stay mandatory in ``require_transfer_launch``.

The order is fixed: issued lock, input receipt, preparation, renderer comparison,
features, labels, launch. No step needs the product of a later one.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, TRANSFER, category_plan
from pose_verification.datasets.input_receipt import InputReceipt
from pose_verification.datasets.synthetic_scenes import (
    SyntheticInputReceipt,
    synthetic_anchors,
    synthetic_tree_sha256,
)
from pose_verification.evaluation.renderer_dispatch import PYTHON_IDENTITY, RendererSelection
from pose_verification.preprocessing.storage import fingerprint as content_fingerprint
from pose_verification.protocol.input_verification import (
    active_version,
    geometry_problems,
    receipt_problems,
    recorded_anchors,
)
from pose_verification.protocol.launch import (
    OUTSTANDING_GATES,
    LaunchBlocked,
    compatibility_problems,
    identity_problems,
    input_problems,
)
from pose_verification.protocol.specification import lookup, require_frozen
from pose_verification.protocol.structural_evidence import StoredRecord
from pose_verification.rendering.qualification import QUALIFICATION

PENDING_AFTER_PREPARATION = ("reserved_renderer_parity", *OUTSTANDING_GATES)


@dataclass(frozen=True)
class PreparationEvidence:
    """Records needed before the first scene is read.

    ``expected_compatibility`` must be derived again from the original evidence.
    ``inputs`` is an ``InputReceipt``. Generated files may also use a
    ``SyntheticInputReceipt``. ``geometry`` is the stored certificate, which transfer needs.
    """

    compatibility: Mapping[str, object] | None = None
    expected_compatibility: Mapping[str, object] | None = None
    inputs: object = None
    geometry: StoredRecord | None = None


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
        "geometry_record_sha256": evidence.compatibility["geometry_record_sha256"],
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
    if scope not in (TRANSFER, SYNTHETIC_TRANSFER):
        return [f"feature preparation does not apply to {scope} scope"]
    if not isinstance(evidence, PreparationEvidence):
        return ["preparation evidence is missing or untyped"]
    active = active_version(specification, identities)
    problems = [
        *identity_problems(identities, active),
        *_renderer_problems(scope, selection, specification),
        *compatibility_problems(evidence.compatibility, evidence.expected_compatibility, active),
    ]
    if scope == SYNTHETIC_TRANSFER:
        return problems + _synthetic_input_problems(evidence, active)
    return problems + _real_input_problems(evidence, specification, active)


def _renderer_problems(
    scope: str, selection: RendererSelection, specification: Mapping[str, object]
) -> list[str]:
    if selection.scope != scope:
        return [f"renderer was selected for {selection.scope} scope"]
    if scope == TRANSFER and (
        not (selection.compiled and selection.attested)
        or selection.identity.get("library_sha256") != QUALIFICATION["library_sha256"]
    ):
        return ["reserved features require the attested build of the compiled renderer"]
    if not selection.compiled:
        # Clean clones have no compiled build and exercise the path with the reference.
        return [] if dict(selection.identity) == PYTHON_IDENTITY else ["unknown reference renderer"]
    if selection.identity.get("implementation") != lookup(
        specification, "geometry.renderer.implementation"
    ):
        return ["features require the configured compiled renderer"]
    return []


def _synthetic_input_problems(
    evidence: PreparationEvidence, active: Mapping[str, object]
) -> list[str]:
    receipt = evidence.inputs
    if isinstance(receipt, InputReceipt):
        plan = category_plan(SYNTHETIC_TRANSFER)
        if evidence.compatibility is None:
            return []  # Already reported.
        reference = evidence.compatibility["origin"]["run_manifest_modified_ns"]
        return receipt_problems(
            receipt,
            plan=plan,
            anchors=synthetic_anchors(plan, reference),
            active=active,
            compatibility=evidence.compatibility,
        )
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
    receipt, compatibility = evidence.inputs, evidence.compatibility
    problems = geometry_problems(specification, compatibility, evidence.geometry)
    if not isinstance(receipt, InputReceipt):
        return [*problems, "synthetic or untyped input evidence cannot qualify real inputs"]
    if problems or compatibility is None:
        return problems
    try:
        anchors = recorded_anchors(specification, compatibility, evidence.geometry.payload)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"original input identities are incomplete: {exc}"]
    found = receipt_problems(
        receipt,
        plan=category_plan(TRANSFER),
        anchors=anchors,
        active=active,
        compatibility=compatibility,
    )
    # The launch rule applies here as well, so both permissions accept the same check.
    return found or input_problems(receipt.input_check, compatibility, specification, active)

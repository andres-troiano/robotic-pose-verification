"""Derive the two gates that depend on finished features, before any model is fitted.

A gate is never stated by a caller. It is derived from the stored development and reserved
runs every time it is needed, and a stored gate only counts if it equals that result. No
label is opened and no outcome is computed here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import (
    DEVELOPMENT_PLAN,
    TRANSFER,
    CategoryPlan,
    ScopeError,
    category_plan,
)
from pose_verification.evaluation.cache_consume import (
    CacheSource,
    JoinedCache,
    open_joined_cache,
    unsigned_is_derived,
)
from pose_verification.evaluation.development_source import development_cache
from pose_verification.evaluation.prepared_ledger import (
    PreparedLedger,
    label_free_cohort,
    read_prepared_ledger,
)
from pose_verification.evaluation.renderer_dispatch import RendererSelection
from pose_verification.evaluation.renderer_parity import select_parity_sample
from pose_verification.evaluation.renderer_rehearsal import PARITY_FILE
from pose_verification.evaluation.reserved_features import (
    MANIFEST_FILE,
    PREPARATION_FILE,
    SUMMARY_FILE,
    accept_prepared_evidence,
    label_provenance,
    prepared_inputs,
    specification_counts,
)
from pose_verification.evaluation.source_inventory import require_source_inventory
from pose_verification.geometry.transforms import CAMERA_POLICY_GRAM
from pose_verification.models.signed_reader import SignedTensorMapping, file_identity
from pose_verification.models.spatial_cache import _array_sha256
from pose_verification.models.spatial_cnn import BATCH_SIZE
from pose_verification.preprocessing.cohort_cache import CACHE_FOLDER
from pose_verification.preprocessing.storage import (
    IntegrityError,
    fingerprint,
    read_json,
    write_json_once,
)
from pose_verification.protocol.folds import Cohort, folds_from_specification
from pose_verification.protocol.input_verification import (
    VerifiedInputs,
    active_version,
    issued_version,
)
from pose_verification.protocol.launch import OUTSTANDING_GATES, parity_problems
from pose_verification.protocol.preparation import PreparationEvidence

GATE_SCHEMA = "transfer_gate"
SUMMARY_FIELDS = {
    "status",
    "scope",
    "evidence_kind",
    "n_listed_views",
    "n_excluded_views",
    "n_fitting_keys",
    "cohort_fingerprint",
    "cache_content_fingerprint",
    "gates_marked_complete",
    "authorizes_outer_run",
}
RECONSTRUCTION_CHECKS = (
    "current input metadata and scene folders match the receipt",
    "both runs belong to this specification, lock, renderer and receipt",
    "both cohorts are complete, unbounded and free of labels",
    "ledgers equal their shards in listed order",
    "counts, flags and eligibility agree for every proposal",
    "reserved renderer parity is complete, exact and recomputed from the ledger",
    "every admitted view holds exactly its listed proposals, read again from the verified inputs",
    "every excluded view has a camera pose that the camera rule refuses",
    "listed inventory of all seven categories, with excluded views, matches the specification",
)
CACHE_CHECKS = (
    "stored maps, ledger counts and tensor hashes agree in both stores",
    "every eligible proposal has one tensor, in plan order, in the store that owns it",
    "the stores are read-only memory maps and neither is copied",
    "every tensor was read once through the joined reader in bounded batches",
    "unsigned maps are derived on demand",
    "each fold divides the keys into fitting and target categories",
)
MEMORY_STATEMENT = (
    "operational check of bounded access only; peak memory at full scale was not measured"
)


@dataclass(frozen=True)
class PreparedTransfer:
    """Verified prepared outputs and the gates that they support."""

    preparation: Mapping[str, object]
    parity: Mapping[str, object]
    gates: Mapping[str, Mapping[str, object]]
    cohort: Cohort
    tensors: SignedTensorMapping
    label_provenance: Mapping[str, object]


def derive_prepared_transfer(
    *,
    scope: str,
    root: Path,
    features_dir: Path,
    development_dir: Path,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence,
) -> PreparedTransfer:
    """Verify every prepared output again. Any problem raises, so a gate is never failed."""

    plan = category_plan(scope)
    if not plan.reserved:
        raise ScopeError(f"{scope} scope has no transfer gates")
    if scope == TRANSFER and active_version(specification, identities) != issued_version():
        raise IntegrityError("prepared outputs do not belong to the issued lock")
    features_dir, development_dir = Path(features_dir), Path(development_dir)
    record, development = accept_prepared_evidence(
        plan, Path(root), development_dir, specification, identities, selection, evidence
    )
    preparation = {**record, "development": development}
    summary = _require_feature_run(features_dir, plan, preparation, identities, selection, evidence)
    ledgers = (
        read_prepared_ledger(
            development_dir,
            evidence.inputs.inventory(DEVELOPMENT_PLAN.categories),
            selection.identity,
            DEVELOPMENT_PLAN,
        ),
        read_prepared_ledger(
            features_dir, evidence.inputs.inventory(plan.reserved), selection.identity, plan
        ),
    )
    parity = _require_parity(features_dir, plan, specification, selection, ledgers[1], evidence)
    inputs = VerifiedInputs(
        prepared_inputs(evidence.inputs, features_dir, preparation),
        scope=scope,
        renderer_identity=selection.identity,
    )
    listed = require_source_inventory(Path(root), plan, ledgers, inputs)
    census = _require_census(plan, specification, summary, ledgers, listed)
    joined = open_joined_cache(
        reserved=CacheSource(features_dir / CACHE_FOLDER, features_dir / "cohort"),
        development=development_cache(development_dir),
        plan=plan,
        camera_policy=CAMERA_POLICY_GRAM,
    )
    cache = _require_cache(joined, ledgers, summary, development, plan, specification)
    binding = {
        "schema": GATE_SCHEMA,
        "status": "passed",
        "scope": scope,
        "evidence_kind": preparation["inputs"]["kind"],
        "specification_fingerprint": preparation["specification_fingerprint"],
        "lock_sha256": preparation["lock_sha256"],
        "renderer_identity": preparation["renderer_identity"],
        "inputs": preparation["inputs"],
        "compatibility_sha256": preparation["compatibility_sha256"],
        "geometry_record_sha256": preparation["geometry_record_sha256"],
        "preparation_sha256": fingerprint(preparation),
        "parity_sha256": parity["evidence_sha256"],
        "development": development,
        "reserved": {
            "run_dir": str(features_dir.resolve()),
            "run_manifest_sha256": sha256_file(features_dir / MANIFEST_FILE),
            "summary_sha256": sha256_file(features_dir / SUMMARY_FILE),
            "cohort_fingerprint": ledgers[1].fingerprint,
            "cache": file_identity(features_dir / CACHE_FOLDER),
        },
        "authorizes_outer_run": False,
    }
    gates = {
        "isolated_reconstruction": {
            **binding,
            "gate": "isolated_reconstruction",
            "checks": list(RECONSTRUCTION_CHECKS),
            "observed": {
                "listed": listed,
                "census": census,
                "parity_proposals": parity["result"]["n_compared"],
            },
        },
        "bounded_memory_cache": {
            **binding,
            "gate": "bounded_memory_cache",
            "checks": list(CACHE_CHECKS),
            "observed": cache,
            "memory": MEMORY_STATEMENT,
        },
    }
    return PreparedTransfer(
        preparation=preparation,
        parity=parity,
        gates=gates,
        cohort=label_free_cohort(ledgers),
        tensors=joined.tensors,
        label_provenance=label_provenance(preparation, ledgers[1].fingerprint),
    )


def write_gate_records(output_dir: Path, gates: Mapping[str, Mapping[str, object]]) -> list[str]:
    """Publish both records for review in a new private folder."""

    if set(gates) != set(OUTSTANDING_GATES):
        raise IntegrityError("both gates are needed")
    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700)
    for name in OUTSTANDING_GATES:
        write_json_once(output_dir / f"{name}.json", gates[name])
    return [str(output_dir / f"{name}.json") for name in OUTSTANDING_GATES]


def read_gate_records(folder: Path) -> dict[str, dict[str, object]]:
    """Read stored records without judging them. An absent record stays outstanding."""

    paths = {name: Path(folder) / f"{name}.json" for name in OUTSTANDING_GATES}
    return {name: read_json(path) for name, path in paths.items() if path.is_file()}


def _require_feature_run(
    features_dir: Path,
    plan: CategoryPlan,
    preparation: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence,
) -> dict[str, object]:
    if read_json(features_dir / PREPARATION_FILE) != preparation:
        raise IntegrityError("features were prepared from other evidence")
    manifest, summary = (read_json(features_dir / name) for name in (MANIFEST_FILE, SUMMARY_FILE))
    kind = preparation["inputs"]["kind"]
    inventory = evidence.inputs.inventory(plan.reserved)
    expected = {
        "scope": plan.scope,
        "evidence_kind": kind,
        "rendered_categories": list(plan.reserved),
        **{
            name: identities[name]
            for name in ("specification_fingerprint", "lock_sha256", "design_sha256", "depth_sha256")
        },
        "ordered_view_keys": [view.view_key for view in inventory],
        "camera_policy": CAMERA_POLICY_GRAM,
        "renderer_identity": dict(selection.identity),
        "smoke_only": False,
        "bounded_views_per_category": None,
        "preparation_sha256": fingerprint(preparation),
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise IntegrityError(f"feature run cannot be used: it differs on {name}")
    if (
        set(summary) != SUMMARY_FIELDS
        or summary["status"] != "complete"
        or (summary["scope"], summary["evidence_kind"]) != (plan.scope, kind)
    ):
        raise IntegrityError("feature run is not a complete run without outcome summaries")
    return summary


def _require_parity(
    features_dir: Path,
    plan: CategoryPlan,
    specification: Mapping[str, object],
    selection: RendererSelection,
    ledger: PreparedLedger,
    evidence: PreparationEvidence,
) -> dict[str, object]:
    """Check the stored comparison and select its sample again from the reserved ledger."""

    stored = read_json(features_dir / PARITY_FILE)
    body = {name: value for name, value in stored.items() if name != "evidence_sha256"}
    if stored.get("evidence_sha256") != fingerprint(body):
        raise IntegrityError("parity evidence was changed after it was written")
    problems = parity_problems(stored, specification, scope=plan.scope)
    if problems:
        raise IntegrityError(problems[0])
    if (
        stored.get("renderer_identity") != dict(selection.identity)
        or stored.get("native_calls") != len(stored["comparisons"])
    ):
        raise IntegrityError("parity evidence belongs to another renderer or is incomplete")
    counts = {view.view_key: 0 for view in ledger.views}
    for row in ledger.rows:
        counts[row["view_key"]] += 1
    views = [
        {
            "view_key": view.view_key,
            "view_status": "admitted" if view.view_key in counts else "excluded",
            "n_proposals": counts.get(view.view_key),
        }
        for view in evidence.inputs.inventory(plan.reserved)
    ]
    proposals = [
        {
            "candidate_key": row["candidate_key"],
            "view_key": row["view_key"],
            "candidate_index0": int(row["candidate_index0"]),
            "valid_transform": row["valid_transform"] == "True",
            "transform_reasons": [item for item in row["transform_reasons"].split(",") if item],
        }
        for row in ledger.rows
    ]
    if select_parity_sample(views, proposals, planned_scenes=plan.reserved_scenes) != stored["selection"]:
        raise IntegrityError("parity sample does not come from the prepared ledger")
    return stored


def _require_census(
    plan: CategoryPlan,
    specification: Mapping[str, object],
    summary: Mapping[str, object],
    ledgers: Sequence[PreparedLedger],
    listed: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, int]]:
    """Compare the listed inventory with the specification and count the admitted material.

    The specification counts excluded views too, so it is compared with the source lists and
    not with the ledgers, which hold no proposal of an excluded view.
    """

    reserved = ledgers[1]
    if (
        summary["cohort_fingerprint"] != reserved.fingerprint
        or summary["n_fitting_keys"] != len(reserved.eligible_keys)
        or summary["n_excluded_views"] != len(reserved.excluded)
        or summary["n_listed_views"] != len(reserved.views) + len(reserved.excluded)
    ):
        raise IntegrityError("feature summary differs from the prepared ledger")
    # Generated files have their own size, so only transfer has recorded counts.
    recorded = specification_counts(specification) if plan.scope == TRANSFER else listed
    for name in plan.categories:
        if dict(listed[name]) != dict(recorded[name]):
            raise IntegrityError(f"prepared inventory of {name} differs from the specification")
    return {
        name: ledger.census(name)
        for ledger, names in zip(ledgers, (DEVELOPMENT_PLAN.categories, plan.reserved), strict=True)
        for name in names
    }


def _require_cache(
    joined: JoinedCache,
    ledgers: Sequence[PreparedLedger],
    summary: Mapping[str, object],
    development: Mapping[str, object],
    plan: CategoryPlan,
    specification: Mapping[str, object],
) -> dict[str, object]:
    """Read the joined stores as training will, in bounded batches and without a copy."""

    parts = joined.parts
    for part, ledger in zip(parts, ledgers, strict=True):
        if tuple(part.keys) != ledger.eligible_keys:
            raise IntegrityError("signed cache does not hold exactly the eligible proposals")
        if not isinstance(part.tensors, np.memmap) or part.tensors.flags.writeable:
            raise IntegrityError("signed cache is not a read-only memory map")
    if {name: parts[0].receipt[name] for name in development["cache"]} != development["cache"]:
        raise IntegrityError("development cache changed after the features were prepared")
    content = [[key, parts[1].index["identities"][key]["tensor_sha256"]] for key in parts[1].keys]
    if fingerprint(content) != summary["cache_content_fingerprint"]:
        raise IntegrityError("reserved cache differs from the validated preprocessing run")
    keys = list(joined.tensors)
    if keys != [key for ledger in ledgers for key in ledger.eligible_keys]:
        raise IntegrityError("joined cache is not in plan order")
    recorded = {
        key: item["tensor_sha256"] for part in parts for key, item in part.index["identities"].items()
    }
    largest = 0
    for start in range(0, len(keys), BATCH_SIZE):
        largest = max(largest, _read_batch(joined.tensors, keys[start : start + BATCH_SIZE], recorded))
    return {
        "stores": {
            name: {"n_keys": len(part.keys), "tensor_bytes": part.receipt["tensor_bytes"]}
            for name, part in zip(("development", "reserved"), parts, strict=True)
        },
        "n_keys": len(keys),
        "batch_keys": BATCH_SIZE,
        "largest_batch_bytes": largest,
        "folds": {
            fold.target: _require_fold_access(joined, keys, fold.training, fold.target, recorded)
            for fold in folds_from_specification(specification)
        },
        "duplicated_tensor_bytes": 0,
    }


def _require_fold_access(
    joined: JoinedCache,
    keys: Sequence[str],
    training: Sequence[str],
    target: str,
    recorded: Mapping[str, str],
) -> dict[str, int]:
    """Open both views of one fold and read their first, middle and last batch."""

    parts = {
        "fitting_keys": [key for key in keys if joined.category_of[key] in training],
        "target_keys": [key for key in keys if joined.category_of[key] == target],
    }
    if len(parts["fitting_keys"]) + len(parts["target_keys"]) != len(keys):
        raise IntegrityError(f"fold {target} does not divide the cache")
    for selected in parts.values():
        view = joined.tensors.subset(selected)
        last = max(0, len(selected) - BATCH_SIZE)
        for start in sorted({0, last // 2, last}):
            _read_batch(view, selected[start : start + BATCH_SIZE], recorded)
    if {joined.category_of[key] for key in parts["fitting_keys"]} != set(training):
        raise IntegrityError(f"fold {target} has a category without an eligible proposal")
    return {name: len(selected) for name, selected in parts.items()}


def _read_batch(
    tensors: Mapping[str, np.ndarray], keys: Sequence[str], recorded: Mapping[str, str]
) -> int:
    if not keys:
        return 0
    batch = np.stack([tensors[key] for key in keys])
    for key, tensor in zip(keys, batch, strict=True):
        if _array_sha256(tensor) != recorded[key]:
            raise IntegrityError(f"joined cache returns another tensor for {key}")
        if not unsigned_is_derived(tensor):
            raise IntegrityError(f"unsigned map is not derived from the signed one for {key}")
    return int(batch.nbytes)

"""Prepare features and labels of the reserved categories from verified inputs.

One path serves transfer scope and its generated counterpart. The scopes differ only in
their evidence, renderer and geometry requirements. The two development categories come
from their own finished run and are never rendered here. Features and labels are separate
calls, and neither starts an outer fold or reports an outcome.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
from pathlib import Path

from pose_verification.datasets.category_plan import (
    TRANSFER,
    CategoryPlan,
    ScopeError,
    category_plan,
)
from pose_verification.datasets.inference_view import inference_paths
from pose_verification.datasets.input_receipt import InputReceipt
from pose_verification.datasets.robi_inventory import PILOT_SCENES, ViewSpec
from pose_verification.datasets.robi_scene import load_pose_table
from pose_verification.evaluation.development_source import require_development_features
from pose_verification.evaluation.feature_store import (
    assemble_feature_cohort,
    require_cohort_sources,
    require_one_renderer,
)
from pose_verification.evaluation.label_store import write_label_store
from pose_verification.evaluation.reconstruction_schedule import reconstruct_views
from pose_verification.evaluation.renderer_dispatch import RendererSelection
from pose_verification.evaluation.renderer_rehearsal import PARITY_FILE, require_parity
from pose_verification.evaluation.run_guard import (
    CANDIDATE_CODE,
    DOWNSTREAM_CODE,
    RENDERER_CHECK_CODE,
    SCHEDULING_CODE,
    SCIENTIFIC_CODE,
    IdentityError,
    check_disk_space,
    code_hashes,
    environment_record,
    identity_record,
    invocation_record,
    require_resume_identity,
)
from pose_verification.evaluation.run_telemetry import RunTelemetry
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    PPF_POLICY_ORIENTED,
    check_ppf_transform,
)
from pose_verification.preprocessing.cohort_cache import pool_cohort
from pose_verification.preprocessing.coordinator import process_dispatcher, serial_dispatcher
from pose_verification.preprocessing.storage import (
    IntegrityError,
    fingerprint,
    read_json,
    write_json_once,
)
from pose_verification.protocol.input_verification import (
    PreparedInputs,
    VerifiedInputs,
    require_current_inputs,
)
from pose_verification.protocol.preparation import PreparationEvidence, require_feature_preparation

PREPARATION_FILE = "feature_preparation.json"
MANIFEST_FILE = "run_manifest.json"
SUMMARY_FILE = "summary.json"
COUNT_FIELDS = ("scenes", "views", "proposals", "empty_lists")


def prepare_reserved_features(
    *,
    scope: str,
    root: Path,
    output_dir: Path,
    development_dir: Path,
    workspace: Path,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence,
    expected_counts: Mapping[str, Mapping[str, int]],
    workers: int = 1,
    resume: bool = False,
    max_new_views: int | None = None,
    time_budget_seconds: float | None = None,
) -> dict[str, object]:
    """Check the evidence, compare the renderers, then build one reserved signed cache.

    ``expected_counts`` holds the recorded scenes, views, proposals and empty lists of
    each reserved category. Nothing is written until the evidence, the current files and
    the development run were accepted, and no feature before the comparison passed.
    """

    plan = category_plan(scope)
    if not plan.reserved:
        raise ScopeError(f"{scope} scope has no reserved categories")
    root, output_dir, workspace = Path(root), Path(output_dir), Path(workspace)
    record, development = accept_prepared_evidence(
        plan, root, development_dir, specification, identities, selection, evidence
    )
    receipt: InputReceipt = evidence.inputs
    for source in (root, Path(development_dir)):
        if output_dir.resolve().is_relative_to(source.resolve()):
            raise IdentityError("the output directory must be outside the input directories")
    if not resume and output_dir.exists():
        raise IdentityError(f"refusing to reuse existing run directory {output_dir}")
    inventory = receipt.inventory(plan.reserved)
    preparation = {**record, "development": development}
    manifest = _manifest(plan, inventory, identities, selection, preparation, workspace)
    if resume:
        _require_same_run(output_dir, inventory, selection, manifest)
    else:
        check_disk_space(workspace)
        output_dir.mkdir(parents=True)
        write_json_once(output_dir / PREPARATION_FILE, preparation)
        write_json_once(output_dir / MANIFEST_FILE, manifest)
    prepared = _prepared_inputs(receipt, output_dir, preparation)
    _record_invocation(output_dir, workspace, workers, max_new_views, time_budget_seconds)
    inputs = VerifiedInputs(prepared, scope=scope, renderer_identity=selection.identity)
    _require_source_counts(root, plan, inventory, inputs, expected_counts)

    authorized = replace(selection, inputs=prepared)
    if selection.compiled:
        require_parity(
            output_dir / PARITY_FILE,
            root=root,
            inventory=inventory,
            meshes={},
            intrinsics=None,
            selection=authorized,
            specification_fingerprint=str(identities["specification_fingerprint"]),
        )
    shards = output_dir / "shards"
    shards.mkdir(exist_ok=True)
    schedule = reconstruct_views(
        root=root,
        shards_dir=shards,
        views=inventory,
        meshes={},
        intrinsics=None,
        library_path=None,
        observer_dir=None,
        provenance=None,
        workers=workers,
        resume=resume,
        max_new_views=max_new_views,
        time_budget_seconds=time_budget_seconds,
        telemetry=RunTelemetry(output_dir, workers=workers),
        log=lambda message: print(message, flush=True),
        progress_every=50,
        renderer=authorized,
    )
    if not schedule["reconstruction_complete"]:
        return {
            "status": "partial",
            "stop_reason": schedule["stop_reason"],
            "remaining_views": len(schedule["remaining_view_keys"]),
            "authorizes_outer_run": False,
        }
    return _finish(output_dir, plan, inventory, selection, workspace, workers, manifest)


def write_reserved_labels(
    *,
    scope: str,
    root: Path,
    features_dir: Path,
    development_dir: Path,
    output_dir: Path,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence,
    generated_geometry: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Label all seven categories in a new store, apart from every feature output.

    The evidence is checked again and must be what the finished feature run recorded.
    Transfer labels use the certified record of that evidence. ``generated_geometry``
    describes generated parts and is refused in transfer scope.
    """

    plan = category_plan(scope)
    if (scope == TRANSFER) == (generated_geometry is not None):
        raise ScopeError("only generated parts take a separate geometry record")
    features_dir = Path(features_dir)
    record, development = accept_prepared_evidence(
        plan, Path(root), development_dir, specification, identities, selection, evidence
    )
    preparation = {**record, "development": development}
    if read_json(features_dir / PREPARATION_FILE) != preparation:
        raise IntegrityError("features were prepared from other evidence")
    summary = read_json(features_dir / SUMMARY_FILE)
    if summary.get("status") != "complete":
        raise IntegrityError("labels need a complete feature run")
    receipt: InputReceipt = evidence.inputs
    require_cohort_sources(
        features_dir / "cohort",
        features_dir / "shards",
        receipt.inventory(plan.reserved),
        selection.identity,
        plan=plan,
    )
    admitted = [
        key
        for folder in (Path(development_dir), features_dir)
        for key in read_json(folder / "cohort" / "cohort_manifest.json")["admitted_view_keys"]
    ]
    return write_label_store(
        root=Path(root),
        inventory=receipt.inventory(plan.categories),
        admitted_keys=admitted,
        output_dir=output_dir,
        plan=plan,
        geometry=evidence.geometry.payload if scope == TRANSFER else generated_geometry,
        specification=specification,
        inputs=VerifiedInputs(
            _prepared_inputs(receipt, features_dir, preparation),
            scope=scope,
            renderer_identity=selection.identity,
        ),
        provenance=label_provenance(preparation, str(summary["cohort_fingerprint"])),
    )


def label_provenance(
    preparation: Mapping[str, object], cohort_fingerprint: str
) -> dict[str, object]:
    """Name the evidence that a label partition depends on."""

    return {
        **{
            name: preparation[name]
            for name in ("specification_fingerprint", "lock_sha256", "geometry_record_sha256")
        },
        "preparation_sha256": fingerprint(preparation),
        "reserved_cohort_fingerprint": cohort_fingerprint,
    }


def specification_counts(specification: Mapping[str, object]) -> dict[str, dict[str, int]]:
    """Return the frozen inventory counts of the reserved categories."""

    categories = specification["data"]["categories"]
    return {
        name: {field: categories[name]["inventory"][field] for field in COUNT_FIELDS}
        for name in category_plan(TRANSFER).reserved
    }


def accept_prepared_evidence(
    plan: CategoryPlan,
    root: Path,
    development_dir: Path,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    selection: RendererSelection,
    evidence: PreparationEvidence,
) -> tuple[dict[str, object], dict[str, object]]:
    """Check evidence first, then file metadata, then the development run.

    Every step that uses prepared outputs starts here, so stale evidence stops all of them.
    """

    record = require_feature_preparation(
        scope=plan.scope,
        specification=specification,
        identities=identities,
        selection=selection,
        evidence=evidence,
    )
    if not isinstance(evidence.inputs, InputReceipt):
        raise IdentityError("reserved features need a receipt from the archive comparison")
    require_current_inputs(evidence.inputs, root, plan)
    development = require_development_features(
        development_dir,
        receipt=evidence.inputs,
        identities=identities,
        renderer_identity=selection.identity,
    )
    return record, development


def _prepared_inputs(
    receipt: InputReceipt, folder: Path, preparation: Mapping[str, object]
) -> PreparedInputs:
    return PreparedInputs(
        receipt_path=receipt.path,
        receipt_sha256=receipt.sha256,
        preparation_path=str((folder / PREPARATION_FILE).resolve()),
        preparation_sha256=fingerprint(preparation),
    )


def _manifest(
    plan: CategoryPlan,
    inventory: Sequence[ViewSpec],
    identities: Mapping[str, object],
    selection: RendererSelection,
    preparation: Mapping[str, object],
    workspace: Path,
) -> dict[str, object]:
    manifest = {
        "scope": plan.scope,
        "evidence_kind": preparation["inputs"]["kind"],
        "rendered_categories": list(plan.reserved),
        **{
            name: identities[name]
            for name in ("specification_fingerprint", "lock_sha256", "design_sha256", "depth_sha256")
        },
        "ordered_view_keys": [view.view_key for view in inventory],
        "camera_policy": CAMERA_POLICY_GRAM,
        "renderer": selection.identity["implementation"],
        "renderer_identity": dict(selection.identity),
        "smoke_only": False,
        "bounded_views_per_category": None,
        "skip_candidate": True,
        "preparation_sha256": fingerprint(preparation),
        "environment": environment_record(),
        "code": code_hashes(
            workspace,
            SCIENTIFIC_CODE + CANDIDATE_CODE + SCHEDULING_CODE + RENDERER_CHECK_CODE + DOWNSTREAM_CODE,
        ),
        "marks_transfer_gates_complete": False,
        "authorizes_outer_run": False,
    }
    return {
        **manifest,
        "identity": identity_record(workspace=workspace, manifest=manifest, candidate={}),
    }


def _require_same_run(
    output_dir: Path,
    inventory: Sequence[ViewSpec],
    selection: RendererSelection,
    manifest: Mapping[str, object],
) -> None:
    if not (output_dir / MANIFEST_FILE).is_file():
        raise IdentityError("cannot resume without a stored run manifest")
    require_resume_identity(read_json(output_dir / MANIFEST_FILE), manifest)
    published = require_one_renderer(output_dir / "shards", inventory, selection.identity)
    if selection.compiled and published and not (output_dir / PARITY_FILE).is_file():
        raise IdentityError("compiled features exist without their parity evidence")


def _record_invocation(output_dir: Path, workspace: Path, workers: int, views, seconds) -> None:
    folder = output_dir / "invocations"
    folder.mkdir(exist_ok=True)
    write_json_once(
        folder / f"{len(list(folder.glob('*.json'))) + 1:04d}.json",
        invocation_record(
            workspace=workspace,
            first_manifest=read_json(output_dir / MANIFEST_FILE),
            execution={
                "workers": workers, "max_new_views": views, "time_budget_seconds": seconds,
            },
        ),
    )


def _require_source_counts(
    root: Path,
    plan: CategoryPlan,
    inventory: Sequence[ViewSpec],
    inputs: VerifiedInputs,
    expected: Mapping[str, Mapping[str, int]],
) -> None:
    """Compare the listed proposals with the recorded inventory. No pose is evaluated."""

    for category in plan.reserved:
        views = [view for view in inventory if view.category == category]
        sizes = []
        for view in views:
            path = inference_paths(root, view, plan=plan)["predictions"]
            inputs.authorize(root, [path])
            sizes.append(
                len(
                    load_pose_table(
                        path, checker=lambda matrix: check_ppf_transform(matrix, PPF_POLICY_ORIENTED)
                    )
                )
            )
        found = {
            "scenes": len({view.scene for view in views}),
            "views": len(views),
            "proposals": sum(sizes),
            "empty_lists": sizes.count(0),
        }
        if found != dict(expected[category]) or found["scenes"] != len(PILOT_SCENES):
            raise IntegrityError(f"{category} inventory differs from the recorded counts")


def _finish(
    output_dir: Path,
    plan: CategoryPlan,
    inventory: Sequence[ViewSpec],
    selection: RendererSelection,
    workspace: Path,
    workers: int,
    manifest: Mapping[str, object],
) -> dict[str, object]:
    cohort_dir, shards = output_dir / "cohort", output_dir / "shards"
    if (cohort_dir / "cohort_manifest.json").is_file():
        require_cohort_sources(cohort_dir, shards, inventory, selection.identity, plan=plan)
    else:
        assemble_feature_cohort(
            output_dir=cohort_dir,
            shards_dir=shards,
            inventory=inventory,
            renderer=selection.identity,
            plan=plan,
        )
    pooled = pool_cohort(
        output_dir=output_dir,
        cohort_dir=cohort_dir,
        source_root=workspace,
        camera_policy=CAMERA_POLICY_GRAM,
        scope_plan=plan,
        dispatcher=lambda bundle_dir, run_dir: (
            serial_dispatcher(bundle_dir, run_dir)
            if workers == 1
            else process_dispatcher(bundle_dir, run_dir, workers)
        ),
    )
    cohort = read_json(cohort_dir / "cohort_manifest.json")
    summary = {
        "status": "complete",
        "scope": plan.scope,
        "evidence_kind": manifest["evidence_kind"],
        "n_listed_views": cohort["n_listed_views"],
        "n_excluded_views": cohort["n_excluded_views"],
        "n_fitting_keys": cohort["n_fitting_keys"],
        "cohort_fingerprint": cohort["fingerprint"],
        "cache_content_fingerprint": pooled["pooling"]["content_fingerprint"],
        "gates_marked_complete": False,
        "authorizes_outer_run": False,
    }
    if (output_dir / SUMMARY_FILE).is_file():
        if read_json(output_dir / SUMMARY_FILE) != json.loads(json.dumps(summary)):
            raise IntegrityError("stored summary differs from the current outputs")
    else:
        write_json_once(output_dir / SUMMARY_FILE, summary)
    return summary


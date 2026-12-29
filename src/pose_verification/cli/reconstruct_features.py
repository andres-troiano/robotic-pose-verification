"""Reconstruct isolated features of development data or synthetic fixtures."""

from __future__ import annotations

from pose_verification.thread_limits import THREAD_ENV, apply_thread_limits

apply_thread_limits()

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import (
    DEVELOPMENT_PLAN,
    SYNTHETIC_TRANSFER,
    CategoryPlan,
    category_plan,
)
from pose_verification.datasets.inference_view import (
    listed_feature_inventory,
    require_development_scope,
)
from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    PILOT_SCENES,
    development_view_inventory,
    smoke_additional_views,
)
from pose_verification.datasets.synthetic_scenes import (
    synthetic_input_receipt,
    verify_synthetic_tree,
)
from pose_verification.evaluation.cache_consume import consume_development_cache
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.feature_store import (
    BOUNDED_COVERAGE,
    FULL_COVERAGE,
    assemble_feature_cohort,
    require_cohort_sources,
    require_full_cohort,
    require_one_renderer,
)
from pose_verification.evaluation.label_store import (
    compare_label_rows,
    read_label_rows,
    require_partitioned_labels,
    write_label_store,
)
from pose_verification.evaluation.reconcile_features import (
    DEVELOPMENT_CENSUS,
    category_counts,
    compare_feature_ledger,
    compare_native_maps,
    compare_signed_caches,
    key_coverage,
    reconcile_census,
    recorded_census,
    rows_of_views,
)
from pose_verification.evaluation.reconstruction_schedule import reconstruct_views
from pose_verification.evaluation.renderer_dispatch import (
    Rehearsal,
    RendererSelection,
    activate_development_renderer,
)
from pose_verification.evaluation.renderer_rehearsal import PARITY_FILE, require_parity
from pose_verification.evaluation.run_accounting import (
    carry_recorded_work,
    load_receipts,
    pooling_work,
    reconstruction_work,
)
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
    ordered_plan,
    require_resume_identity,
    verify_candidate_identities,
    verify_locked_identities,
)
from pose_verification.evaluation.run_telemetry import RunTelemetry
from pose_verification.geometry.camera import load_camera_yaml
from pose_verification.geometry.mesh import load_stl_mm
from pose_verification.geometry.transforms import CAMERA_POLICY_GRAM
from pose_verification.preprocessing.bundle import build_bundle, load_bundle
from pose_verification.preprocessing.coordinator import execute_plan, process_dispatcher, serial_dispatcher
from pose_verification.preprocessing.plan import build_plan
from pose_verification.preprocessing.reader import assemble_signed_cache
from pose_verification.preprocessing.storage import IntegrityError, fingerprint, write_json_once
from pose_verification.protocol.preparation import require_feature_preparation
from pose_verification.protocol.specification import packaged_specification
from pose_verification.rendering.observer import default_renderer_is_python

SMOKE_EDGE_VIEWS = (
    "zigzag|5|Ensenso|PPF|46",
    "zigzag|1|Ensenso|PPF|3",
    "tube_fitting|1|Ensenso|PPF|68",
    "zigzag|1|Ensenso|PPF|10",
    "tube_fitting|1|Ensenso|PPF|10",
)
MAX_BOUNDED_VIEWS = 5
STOP_REQUEST = {"reason": None}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reconstruct isolated development features with the frozen compiled renderer, or "
            "synthetic features with the Python reference. Labels stay outside the feature path "
            "and reserved data cannot be selected."
        )
    )
    parser.add_argument("--scope", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--specification", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--design", type=Path, default=Path("internal/project_design.md"))
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--preflight-dir", type=Path, default=None)
    parser.add_argument("--historical-cohort", type=Path, default=None)
    parser.add_argument("--historical-cache", type=Path, default=None)
    parser.add_argument("--library", type=Path, default=None, help="qualified compiled library")
    parser.add_argument("--build-record", type=Path, default=None)
    parser.add_argument(
        "--local-record", type=Path, default=None, help="attested local qualification record"
    )
    parser.add_argument(
        "--rehearse-views",
        type=int,
        default=None,
        help=(
            "development only: run the whole path on this many views of each category and "
            "compare them with the historical outputs; the result is never a full cohort"
        ),
    )
    parser.add_argument("--candidate-library", type=Path, default=None)
    parser.add_argument("--compile-record", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-candidate", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-new-views", type=int, default=None)
    parser.add_argument("--time-budget-seconds", type=float, default=None)
    parser.add_argument("--reconstruction-only", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    return parser


def main(argv: list[str] | None = None, *, rehearsal: Rehearsal | None = None) -> int:
    """Run the command. ``rehearsal`` is for the synthetic tree and has no command-line flag."""

    args = _parser().parse_args(argv)
    apply_thread_limits()
    # Seven categories are reachable only by code that supplies a rehearsal and its evidence.
    generated = ("synthetic",) if rehearsal is None else ("synthetic", SYNTHETIC_TRANSFER)
    try:
        if args.scope not in generated:
            require_development_scope(args.scope)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.synthetic and args.scope not in generated:
        print("synthetic outputs cannot qualify a real run", file=sys.stderr)
        return 1
    if rehearsal is not None and (args.scope not in generated or not args.skip_candidate):
        print("a rehearsal requires synthetic scope without a candidate observer", file=sys.stderr)
        return 1
    if rehearsal is not None and rehearsal.selection.scope != args.scope:
        print("the rehearsal renderer was selected for another scope", file=sys.stderr)
        return 1
    problem = (
        _renderer_request_problem(args)
        or _bounded_request_problem(args)
        or _generated_request_problem(args)
    )
    if problem:
        print(problem, file=sys.stderr)
        return 1
    if args.workers < 1 or args.workers > 4:
        print("workers must be between 1 and 4", file=sys.stderr)
        return 1
    if args.max_new_views is not None and args.max_new_views < 0:
        print("max-new-views must be non-negative", file=sys.stderr)
        return 1
    if args.time_budget_seconds is not None and args.time_budget_seconds <= 0:
        print("time-budget-seconds must be positive", file=sys.stderr)
        return 1
    if args.progress_every < 1:
        print("progress-every must be positive", file=sys.stderr)
        return 1
    try:
        return _run(args, rehearsal)
    except (IdentityError, ValueError, OSError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _renderer_request_problem(args: argparse.Namespace) -> str | None:
    build = (args.library, args.build_record, args.local_record)
    if args.scope == "development":
        if args.candidate_library is not None or args.compile_record is not None:
            return "development features use the compiled renderer and have no candidate observer"
        if any(value is None for value in build):
            return "development scope requires --library, --build-record and --local-record"
    elif any(value is not None for value in build):
        return "a compiled build is accepted here in development scope only"
    return None


def _bounded_request_problem(args: argparse.Namespace) -> str | None:
    if args.rehearse_views is None:
        return None
    if args.scope != "development" or args.smoke_only:
        return "rehearse-views requires development scope without smoke-only"
    if not 1 <= args.rehearse_views <= MAX_BOUNDED_VIEWS:
        return f"rehearse-views must be between 1 and {MAX_BOUNDED_VIEWS}"
    if args.historical_cohort is None or args.historical_cache is None:
        return "rehearse-views requires --historical-cohort and --historical-cache"
    return None


def _generated_request_problem(args: argparse.Namespace) -> str | None:
    if args.scope != SYNTHETIC_TRANSFER:
        return None
    history = (args.preflight_dir, args.historical_cohort, args.historical_cache)
    if args.smoke_only or any(value is not None for value in history):
        return "smoke runs, preflights and historical outputs belong to development only"
    return None


def _prepare_generated_run(
    args: argparse.Namespace,
    rehearsal: Rehearsal,
    plan: CategoryPlan,
    identities: Mapping[str, object],
) -> dict[str, object]:
    """Check the evidence, then the authorized tree, before the first scene is loaded."""

    record = require_feature_preparation(
        scope=args.scope,
        specification=packaged_specification(),
        identities=identities,
        selection=rehearsal.selection,
        evidence=rehearsal.preparation,
    )
    current = synthetic_input_receipt(
        args.root,
        plan,
        specification_fingerprint=str(identities["specification_fingerprint"]),
        lock_sha256=str(identities["lock_sha256"]),
    )
    if current != rehearsal.preparation.inputs:
        raise IdentityError("input receipt does not describe the current files")
    return record


def _run(args: argparse.Namespace, rehearsal: Rehearsal | None) -> int:
    started = time.perf_counter()
    scope_plan = category_plan(args.scope)
    workspace = args.workspace.resolve()
    identities = verify_locked_identities(
        workspace=workspace,
        specification_path=args.specification,
        lock_path=args.lock,
        design_path=args.design if args.design.is_absolute() else workspace / args.design,
    )
    # The renderer is activated before any scene is read, output is created or library is loaded.
    if args.scope == "development":
        selection = activate_development_renderer(
            scope=args.scope,
            identities=identities,
            library=args.library,
            build_record=args.build_record,
            local_record=args.local_record,
        )
    else:
        selection = RendererSelection() if rehearsal is None else rehearsal.selection
    preflight_sha256 = _development_preflight(args.preflight_dir, identities)
    candidate = {"qualified": False, "reason": "candidate comparison skipped"}
    library_path = None
    if not args.skip_candidate and args.scope != "development":
        library_path = args.candidate_library
        compile_record = args.compile_record
        candidate = verify_candidate_identities(
            workspace=workspace,
            library_path=library_path,
            compile_record_path=compile_record,
        )
        if not candidate.get("qualified") and library_path is not None:
            print(
                f"withholding candidate qualification: {candidate.get('reason')}",
                flush=True,
            )
            library_path = None

    output_dir = args.output_dir
    manifest_path = output_dir / "run_manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise IdentityError("cannot resume without a stored run manifest")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise IdentityError(f"refusing to reuse existing run directory {output_dir}")

    preparation = None
    if scope_plan.reserved:
        preparation = _prepare_generated_run(args, rehearsal, scope_plan, identities)
    elif rehearsal is not None:
        verify_synthetic_tree(args.root)
    if args.historical_cohort is not None:
        require_full_cohort(args.historical_cohort)
    disk = check_disk_space(workspace)
    inventory = listed_feature_inventory(args.root, scope=args.scope)
    if args.rehearse_views is not None:
        inventory = _first_views(inventory, args.rehearse_views)
    plan = ordered_plan([view.view_key for view in inventory], scope=args.scope)
    full_development = args.scope == "development" and args.rehearse_views is None
    smoke_keys = _smoke_keys(inventory) if full_development else []
    selected = (
        [view for view in inventory if view.view_key in set(smoke_keys)]
        if args.smoke_only
        else inventory
    )
    if args.smoke_only and args.scope != "development":
        raise IdentityError("smoke-only reconstruction requires development scope")

    manifest = {
        "scope": args.scope,
        "evidence_kind": "measured" if args.scope == "development" else "synthetic",
        "specification_fingerprint": identities["specification_fingerprint"],
        "lock_sha256": identities["lock_sha256"],
        "design_sha256": identities["design_sha256"],
        "depth_sha256": identities["depth_sha256"],
        "ordered_view_keys": plan["ordered_view_keys"],
        "smoke_view_keys": smoke_keys,
        "smoke_only": bool(args.smoke_only),
        "bounded_views_per_category": args.rehearse_views,
        "skip_candidate": bool(args.skip_candidate or library_path is None),
        "camera_policy": CAMERA_POLICY_GRAM,
        "renderer": selection.identity["implementation"],
        "renderer_identity": dict(selection.identity),
        "workers": args.workers,
        "candidate": candidate,
        "preflight_dir": None if args.preflight_dir is None else str(args.preflight_dir),
        "environment": environment_record(),
        "disk": disk,
        "feature_dependencies": [
            "CAD",
            "ordinary depth",
            "camera metadata pose",
            "intrinsics",
            "PPF predictions",
            "view lists",
        ],
        "validation_only_dependencies": (
            []
            if scope_plan.reserved
            else ["annotations", "historical cohort", "historical cache", "candidate library"]
        ),
        "code": code_hashes(
            workspace,
            SCIENTIFIC_CODE
            + CANDIDATE_CODE
            + SCHEDULING_CODE
            + RENDERER_CHECK_CODE
            + DOWNSTREAM_CODE,
        ),
        "execution": {
            "workers": args.workers,
            "max_new_views": args.max_new_views,
            "time_budget_seconds": args.time_budget_seconds,
            "reconstruction_only": bool(args.reconstruction_only),
            "progress_every": args.progress_every,
        },
        "authorizes_outer_run": False,
        "marks_transfer_gates_complete": False,
        "qualifies_real_run": args.scope == "development" and args.rehearse_views is None,
        "unlisted_sources": identities.get("unlisted_sources", []),
        "preflight_sha256": preflight_sha256,
        "preparation_sha256": None if preparation is None else fingerprint(preparation),
    }
    manifest["identity"] = identity_record(
        workspace=workspace, manifest=manifest, candidate=candidate
    )

    if args.resume:
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
        require_resume_identity(stored, manifest)
        require_partitioned_labels(output_dir / "labels")
        published = require_one_renderer(output_dir / "shards", inventory, selection.identity)
        if selection.compiled and published and not (output_dir / PARITY_FILE).is_file():
            raise IdentityError("compiled features exist without their parity evidence")
    else:
        stored = manifest
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json_once(manifest_path, manifest)
        write_json_once(output_dir / "ordered_plan.json", plan)
        if preparation is not None:
            write_json_once(output_dir / "feature_preparation.json", preparation)
    invocations = output_dir / "invocations"
    invocations.mkdir(exist_ok=True)
    write_json_once(
        invocations / f"{len(list(invocations.glob('*.json'))) + 1:04d}.json",
        invocation_record(
            workspace=workspace, first_manifest=stored, execution=manifest["execution"]
        ),
    )

    log_path = output_dir / "progress.log"
    _log(
        log_path,
        (
            f"start scope={args.scope} views={len(selected)} workers={args.workers} "
            f"max_new_views={args.max_new_views} time_budget_s={args.time_budget_seconds} "
            f"reconstruction_only={bool(args.reconstruction_only)}"
        ),
    )
    telemetry = RunTelemetry(output_dir, workers=args.workers)
    telemetry.sample(event="start")

    if scope_plan.reserved:
        # Each view loads its own mesh and camera after its generated files are checked.
        meshes, intrinsics = {}, None
    else:
        meshes = _load_meshes(args.root, inventory)
        intrinsics = load_camera_yaml(args.root / "toolkit" / "cam" / "Ensenso_DEPTH.yml")
    shards_dir = output_dir / "shards"
    observer_dir = output_dir / "observer"
    shards_dir.mkdir(exist_ok=True)
    if library_path is not None:
        observer_dir.mkdir(exist_ok=True)

    if selection.compiled:
        require_parity(
            output_dir / PARITY_FILE,
            root=args.root,
            inventory=inventory,
            meshes=meshes,
            intrinsics=intrinsics,
            selection=selection,
            specification_fingerprint=identities["specification_fingerprint"],
        )

    provenance = {
        "library_sha256": candidate.get("library_sha256"),
        "source_sha256": candidate.get("source_sha256"),
        "binding_sha256": candidate.get("binding_sha256"),
        "compare_sha256": manifest["identity"]["candidate"]["code"][
            "src/pose_verification/rendering/compare.py"
        ],
        "observer_sha256": manifest["identity"]["candidate"]["code"][
            "src/pose_verification/rendering/observer.py"
        ],
    }

    previous_handlers = _install_stop_handlers()
    reconstruct_started = time.perf_counter()
    telemetry.stage = "reconstruction"
    try:
        schedule = reconstruct_views(
            root=args.root,
            shards_dir=shards_dir,
            views=selected,
            meshes=meshes,
            intrinsics=intrinsics,
            library_path=None if library_path is None else str(library_path),
            observer_dir=None if library_path is None else str(observer_dir),
            provenance=provenance,
            workers=args.workers,
            resume=args.resume,
            max_new_views=args.max_new_views,
            time_budget_seconds=args.time_budget_seconds,
            telemetry=telemetry,
            log=lambda message: _log(log_path, message),
            progress_every=args.progress_every,
            stop_check=lambda: STOP_REQUEST["reason"],
            renderer=selection,
        )
    finally:
        _restore_stop_handlers(previous_handlers)
        STOP_REQUEST["reason"] = None
    reconstruct_s = time.perf_counter() - reconstruct_started
    receipts = schedule["receipts"]
    receipts_path = output_dir / "reconstruction_receipts.json"
    recorded = carry_recorded_work(receipts, load_receipts(receipts_path))
    _write_json(receipts_path, recorded)
    telemetry.sample(
        event="reconstruction_stop",
        extra={
            "stop_reason": schedule["stop_reason"],
            "reconstruction_complete": schedule["reconstruction_complete"],
            "time_budget_overrun_s": schedule["time_budget_overrun_s"],
            "remaining_views": len(schedule["remaining_view_keys"]),
        },
    )

    first = next((item["first_failure"] for item in receipts if item.get("first_failure")), None)
    if first is not None:
        _write_json(output_dir / "first_candidate_failure.json", first)
        status = _status_payload(
            args,
            schedule,
            reconstruct_s=reconstruct_s,
            status="failed",
            assembled=False,
        )
        _write_json(output_dir / "run_status.json", status)
        print(json.dumps(status, indent=2), flush=True)
        return 1

    if args.smoke_only:
        summary = {
            "smoke_only": True,
            "n_views": len(selected),
            "receipts": len(receipts),
            "reconstruct_s": reconstruct_s,
            "candidate_qualified": bool(candidate.get("qualified")),
            "default_renderer_python": default_renderer_is_python(),
            "status": "complete" if schedule["reconstruction_complete"] else "partial",
        }
        _write_json(output_dir / "smoke_summary.json", summary)
        _write_json(
            output_dir / "run_status.json",
            _status_payload(
                args,
                schedule,
                reconstruct_s=reconstruct_s,
                status=summary["status"],
                assembled=False,
            ),
        )
        _log(log_path, json.dumps(summary))
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    if not schedule["reconstruction_complete"] or args.reconstruction_only:
        status_name = (
            "reconstruction_complete"
            if schedule["reconstruction_complete"]
            else "partial"
        )
        status = _status_payload(
            args,
            schedule,
            reconstruct_s=reconstruct_s,
            status=status_name,
            assembled=False,
        )
        _write_json(output_dir / "run_status.json", status)
        print(json.dumps(status, indent=2), flush=True)
        return 0

    assembled = _assemble_and_maybe_validate(
        args=args,
        output_dir=output_dir,
        inventory=inventory,
        shards_dir=shards_dir,
        meshes=meshes,
        receipts=receipts,
        recorded=recorded,
        workspace=workspace,
        library_path=library_path,
        candidate=candidate,
        started=started,
        reconstruct_started=reconstruct_started,
        reconstruct_s=reconstruct_s,
        log_path=log_path,
        telemetry=telemetry,
        rehearsal=rehearsal,
        selection=selection,
    )
    status = _status_payload(
        args,
        schedule,
        reconstruct_s=reconstruct_s,
        status="complete" if assembled.get("ok") else "failed",
        assembled=True,
    )
    status["validation_matched"] = assembled.get("matched")
    _write_json(output_dir / "run_status.json", status)
    return 0 if assembled.get("ok") else 1


def _assemble_and_maybe_validate(
    *,
    args,
    output_dir: Path,
    inventory,
    shards_dir: Path,
    meshes,
    receipts,
    recorded,
    workspace: Path,
    library_path,
    candidate,
    started: float,
    reconstruct_started: float,
    reconstruct_s: float,
    log_path: Path,
    telemetry: RunTelemetry,
    rehearsal: Rehearsal | None,
    selection: RendererSelection,
) -> dict[str, object]:
    telemetry.stage = "assembly"
    scope_plan = category_plan(args.scope)
    renderer = selection.identity
    bounded = args.rehearse_views is not None
    cohort_dir = output_dir / "cohort"
    assemble_started = time.perf_counter()
    reused_stages = []
    if (cohort_dir / "cohort_manifest.json").is_file():
        reused_stages.append("cohort_assembly_s")
        require_cohort_sources(cohort_dir, shards_dir, inventory, renderer, plan=scope_plan)
    else:
        assemble_feature_cohort(
            output_dir=cohort_dir,
            shards_dir=shards_dir,
            inventory=inventory,
            renderer=renderer,
            coverage=BOUNDED_COVERAGE if bounded else FULL_COVERAGE,
            plan=scope_plan,
        )
    assemble_s = time.perf_counter() - assemble_started
    if args.scope == "synthetic" and rehearsal is None:
        manifest = json.loads((cohort_dir / "cohort_manifest.json").read_text(encoding="utf-8"))
        admitted = list(manifest.get("admitted_view_keys") or [])
        expected = [view.view_key for view in inventory if view.view_key in set(admitted)]
        matched = admitted == expected
        summary = {
            "status": "complete",
            "scope": "synthetic",
            "assembled": True,
            "ordering_matched": matched,
            "n_admitted_views": len(admitted),
            "qualifies_real_run": False,
            "gates_marked_complete": False,
            "authorizes_outer_run": False,
        }
        _write_json(output_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        telemetry.sample(event="synthetic_assembly")
        return {"ok": matched, "matched": matched}

    bundle_dir = output_dir / "bundle"
    plan_path = output_dir / "preprocess_plan.json"
    prep_started = time.perf_counter()
    if (bundle_dir / "bundle.json").is_file():
        reused_stages.append("bundle_s")
    else:
        build_bundle(
            cohort_dir,
            bundle_dir,
            source_root=workspace,
            camera_policy=CAMERA_POLICY_GRAM,
            views_per_scene=None,
            scope_plan=scope_plan,
        )
    bundle_s = time.perf_counter() - prep_started
    bundle = load_bundle(bundle_dir, scope_plan=scope_plan)
    cohort = json.loads((cohort_dir / "cohort_manifest.json").read_text(encoding="utf-8"))
    if bundle["cohort_fingerprint"] != cohort["fingerprint"]:
        raise IntegrityError("stored evidence bundle belongs to another cohort")
    n_admitted = sum(1 for entry in bundle["ledger"] if entry["selected"])
    n_tasks = max(1, min(128, n_admitted))
    if not plan_path.is_file():
        preprocess_plan = build_plan(
            bundle,
            strategy="balanced_proposals",
            n_tasks=n_tasks,
            max_keys_per_task=512,
        )
        write_json_once(plan_path, preprocess_plan)
    else:
        preprocess_plan = json.loads(plan_path.read_text(encoding="utf-8"))

    run_dir = output_dir / "preprocess_run"
    cache_dir = output_dir / "signed_cache"
    if cache_dir.exists() and not run_dir.exists():
        raise IntegrityError("signed cache exists without the preprocessing run that produced it")
    pool_started = time.perf_counter()
    dispatcher = (
        serial_dispatcher(bundle_dir, run_dir)
        if args.workers == 1
        else process_dispatcher(bundle_dir, run_dir, args.workers)
    )
    # The child run resumes only if it was started, whatever the parent command says. The
    # coordinator refuses a directory without its stored plan, so nothing partial is overwritten.
    pooling = execute_plan(
        bundle_dir,
        run_dir,
        preprocess_plan,
        dispatcher,
        resume=run_dir.exists(),
        scope_plan=scope_plan,
    )
    pooling_s = time.perf_counter() - pool_started

    cache_started = time.perf_counter()
    if (cache_dir / "index.json").is_file():
        reused_stages.append("cache_writing_s")
        _require_cache_content(cache_dir, pooling["content_fingerprint"])
    else:
        assemble_signed_cache(run_dir, cache_dir)
    cache_s = time.perf_counter() - cache_started

    # Reserved labels and their consumers are separate stages that this command never starts.
    develops = not scope_plan.reserved
    labels_dir = output_dir / "labels"
    label_started = time.perf_counter()
    if not develops or labels_dir.exists():
        reused_stages.append("label_generation_s")
    else:
        admitted = cohort["admitted_view_keys"]
        write_label_store(
            root=args.root,
            inventory=inventory,
            admitted_keys=admitted,
            output_dir=labels_dir,
            meshes=meshes,
        )
    label_s = time.perf_counter() - label_started

    consume_started = time.perf_counter()
    directions = []
    pairs = (("tube_fitting", "zigzag"), ("zigzag", "tube_fitting")) if develops else ()
    for fitting, held_out in pairs:
        directions.append(
            consume_development_cache(
                cache_dir=cache_dir,
                cohort_dir=cohort_dir,
                label_store=labels_dir,
                camera_policy=CAMERA_POLICY_GRAM,
                fitting_category=fitting,
                held_out_category=held_out,
            )
        )
    consume_s = time.perf_counter() - consume_started
    if develops:
        _write_json(output_dir / "consumption.json", directions)

    validation_started = time.perf_counter()
    validation = _validate(
        output_dir=output_dir,
        inventory=inventory,
        receipts=receipts,
        root=args.root,
        historical_cohort=args.historical_cohort,
        historical_cache=args.historical_cache,
        candidate_enabled=library_path is not None,
        expected_census=DEVELOPMENT_CENSUS if rehearsal is None else rehearsal.census,
        bounded=bounded,
        plan=scope_plan,
    )
    if develops:
        validation["consumption_matched"] = all(
            item["order_preserved"] and item["unsigned_ok"] for item in directions
        )
        validation["matched"] = validation["matched"] and validation["consumption_matched"]
    validation_s = time.perf_counter() - validation_started
    _write_json(output_dir / "validation.json", validation)

    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak = int(usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024)
    stage_times = {
        "cohort_assembly_s": assemble_s,
        "bundle_s": bundle_s,
        "cache_writing_s": cache_s,
        "label_generation_s": label_s,
    }
    reconstruction = reconstruction_work(recorded, output_dir / "telemetry.jsonl")
    resources = {
        "invocation": {
            "scope": "this command only; a stage reused from an earlier command is null",
            "setup_and_identity_s": reconstruct_started - started,
            "reconstruction_wall_s": reconstruct_s,
            "new_views": sum(1 for item in receipts if not item.get("reused")),
            "reused_views": sum(1 for item in receipts if item.get("reused")),
            "reference_processing_s": sum(item.get("render_s", 0.0) for item in receipts),
            "comparison_s": sum(item.get("candidate_s", 0.0) for item in receipts),
            "pooling_s": pooling_s,
            "pooling_tasks_run": len(pooling["dispatched"]),
            "pooling_tasks_reused": len(pooling["reused"]),
            **{name: None if name in reused_stages else value for name, value in stage_times.items()},
            "consumption_s": consume_s,
            "validation_s": validation_s,
            "overall_wall_s": time.perf_counter() - started,
            "peak_rss_bytes": peak,
            "peak_rss_scope": "coordinator process lifetime maximum",
            "workers": args.workers,
        },
        "recorded_run": {
            "scope": "all commands on this directory; a lower bound where complete is false",
            "reconstruction": reconstruction,
            "pooling": pooling_work(run_dir, len(preprocess_plan["tasks"])),
        },
        "unavailable_run_totals": (
            [] if reconstruction["invocations_started"] == 1 else ["overall_wall_s", *stage_times]
        ),
        "output_dir_bytes": _bytes_written(output_dir),
    }
    _write_json(output_dir / "resources.json", resources)
    summary = {
        "validation_matched": validation.get("matched"),
        "candidate_qualified_identity": bool(candidate.get("qualified")),
        "resources": resources,
        "gates_marked_complete": False,
        "authorizes_outer_run": False,
        "coverage": BOUNDED_COVERAGE if bounded else FULL_COVERAGE,
        "status": (
            "failed"
            if not validation["matched"]
            else "bounded_rehearsal_complete" if bounded else "complete"
        ),
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    telemetry.stage = "complete"
    telemetry.sample(event="complete")
    return {"ok": bool(validation.get("matched")), "matched": validation.get("matched")}


def _require_cache_content(cache_dir: Path, content_fingerprint: str) -> None:
    index = json.loads((cache_dir / "index.json").read_text(encoding="utf-8"))
    content = [[key, index["identities"][key]["tensor_sha256"]] for key in index["keys"]]
    if fingerprint(content) != content_fingerprint:
        raise IntegrityError("signed cache differs from the validated preprocessing run")


def _development_preflight(folder: Path | None, identities: Mapping[str, object]) -> str | None:
    """Return the hash of a checked preflight that was measured under the active version."""

    if folder is None:
        return None
    path = folder / "preflight.json"
    preflight = json.loads(path.read_text(encoding="utf-8"))
    if preflight.get("scope") != "development":
        raise IdentityError("checked preflight is not a development rehearsal")
    if preflight.get("specification_fingerprint") != identities["specification_fingerprint"]:
        raise IdentityError("checked preflight belongs to another specification version")
    return sha256_file(path)


def _first_views(inventory, per_category: int) -> list:
    """Take the first listed views of each category, in canonical order."""

    taken: dict[str, int] = {}
    kept = []
    for view in inventory:
        taken[view.category] = taken.get(view.category, 0) + 1
        if taken[view.category] <= per_category:
            kept.append(view)
    return kept


def _smoke_keys(inventory) -> list[str]:
    keys = [view.view_key for view in development_view_inventory()]
    keys.extend(view.view_key for view in smoke_additional_views(inventory))
    keys.extend(SMOKE_EDGE_VIEWS)
    ordered = []
    seen = set()
    inventory_keys = [view.view_key for view in inventory]
    wanted = set(keys)
    for key in inventory_keys:
        if key in wanted and key not in seen:
            ordered.append(key)
            seen.add(key)
    return ordered


def _load_meshes(root: Path, inventory) -> dict:
    meshes = {}
    for category in sorted({view.category for view in inventory}):
        meshes[category] = load_stl_mm(root / "cad" / CATEGORIES[category].cad_name)
    return meshes


def _validate(
    *,
    output_dir: Path,
    inventory,
    receipts,
    root: Path,
    historical_cohort: Path | None,
    historical_cache: Path | None,
    candidate_enabled: bool,
    expected_census: Mapping[str, int],
    bounded: bool = False,
    plan: CategoryPlan = DEVELOPMENT_PLAN,
) -> dict[str, object]:
    """Compare the run with its census and history. A bounded run uses only its own views.

    A run with reserved categories has neither history nor labels to compare.
    """

    listed = [view.view_key for view in inventory]
    expected_scenes = (
        {(category, scene) for category in plan.categories for scene in PILOT_SCENES}
        if plan.reserved
        else None
    )
    historical_rows = None
    if historical_cohort is not None:
        historical_rows = read_csv(historical_cohort / "candidates.csv")
        if bounded:
            historical_rows = rows_of_views(historical_rows, listed)
    cohort_dir = output_dir / "cohort"
    manifest = json.loads((cohort_dir / "cohort_manifest.json").read_text(encoding="utf-8"))
    rows = read_csv(cohort_dir / "candidates.csv")
    admitted = int(manifest["n_admitted_views"])
    excluded = int(manifest["n_excluded_views"])
    empty_lists = len(manifest.get("empty_view_keys") or [])
    entries = {view.view_key: _prediction_count(root, view, plan) for view in inventory}
    source_entries = sum(entries.values())
    if bounded:
        historical_manifest = json.loads(
            (historical_cohort / "cohort_manifest.json").read_text(encoding="utf-8")
        )
        expected_census = recorded_census(
            historical_manifest,
            historical_rows,
            inventory,
            excluded_entries=sum(entries[key] for key in manifest["excluded_view_keys"]),
        )
        expected_scenes = {(view.category, view.scene) for view in inventory}
    admitted_entries = len(rows)
    invalid = sum(1 for row in rows if row.get("valid_transform") != "True")
    valid = sum(1 for row in rows if row.get("valid_transform") == "True")
    census = reconcile_census(
        inventory=inventory,
        admitted_views=admitted,
        excluded_views=excluded,
        empty_lists=empty_lists,
        source_entries=source_entries,
        admitted_entries=admitted_entries,
        invalid_admitted=invalid,
        valid_keys=valid,
        expected=expected_census,
        expected_scenes=expected_scenes,
    )
    payload: dict[str, object] = {
        "census": census,
        "by_category": category_counts(rows),
        "n_compared_candidate": sum(int(item.get("n_compared") or 0) for item in receipts),
        "n_candidate_mismatch": sum(int(item.get("n_mismatch") or 0) for item in receipts),
        "candidate_enabled": candidate_enabled,
    }
    matched = (
        bool(census["matched"])
        and payload["n_candidate_mismatch"] == 0
        and payload["n_compared_candidate"] == (valid if candidate_enabled else 0)
    )
    if not plan.reserved:
        labels = read_label_rows(output_dir / "labels")
        payload["label_keys"] = key_coverage(
            [row["candidate_key"] for row in labels], [row["candidate_key"] for row in rows]
        )
        matched = matched and payload["label_keys"]["exact"]
    if historical_cohort is not None:
        ledger = compare_feature_ledger(rows, historical_rows)
        payload["historical_ledger"] = ledger
        matched = matched and ledger["exact"]
        historical_labels = read_csv(historical_cohort / "references.csv")
        if bounded:
            historical_labels = rows_of_views(historical_labels, listed)
        label_cmp = compare_label_rows(labels, historical_labels)
        payload["historical_labels"] = {
            key: value for key, value in label_cmp.items() if key != "mismatches"
        }
        payload["historical_label_mismatches"] = label_cmp["mismatches"]
        matched = matched and label_cmp["exact"]
        sources = json.loads((cohort_dir / "view_sources.json").read_text(encoding="utf-8"))
        hist_sources = json.loads((historical_cohort / "view_sources.json").read_text(encoding="utf-8"))
        if bounded:
            hist_sources = {key: hist_sources[key] for key in listed if key in hist_sources}
        native = compare_native_maps(fresh_sources=sources, historical_sources=hist_sources)
        payload["historical_native"] = native
        matched = matched and bool(native["exact"])
    if historical_cache is not None:
        cache_cmp = compare_signed_caches(
            output_dir / "signed_cache",
            historical_cache,
            view_keys=listed if bounded else None,
        )
        payload["historical_cache"] = cache_cmp
        matched = matched and bool(cache_cmp["exact"])
    payload["matched"] = matched
    payload["partial_pass_claimed"] = False
    return payload


def _prediction_count(root: Path, view, plan: CategoryPlan) -> int:
    from pose_verification.datasets.inference_view import inference_paths
    from pose_verification.datasets.robi_scene import load_pose_table
    from pose_verification.geometry.transforms import PPF_POLICY_ORIENTED, check_ppf_transform

    paths = inference_paths(root, view, plan=plan)
    predictions = load_pose_table(
        paths["predictions"],
        checker=lambda matrix: check_ppf_transform(matrix, PPF_POLICY_ORIENTED),
    )
    return len(predictions)


def _status_payload(args, schedule, *, reconstruct_s: float, status: str, assembled: bool) -> dict:
    remaining = schedule["remaining_view_keys"]
    return {
        "status": status,
        "reconstruction_complete": bool(schedule["reconstruction_complete"]),
        "assembled": assembled,
        "stop_reason": schedule["stop_reason"],
        "new_views": schedule["new_views"],
        "reused_views": schedule["reused_views"],
        "remaining_views": len(remaining),
        "remaining_view_keys": remaining[:20],
        "time_budget_seconds": schedule["time_budget_seconds"],
        "time_budget_overrun_s": schedule["time_budget_overrun_s"],
        "time_budget_is_soft": True,
        "max_in_flight": schedule["max_in_flight"],
        "reconstruct_s": reconstruct_s,
        "workers": args.workers,
        "reconstruction_only": bool(args.reconstruction_only),
        "gates_marked_complete": False,
        "authorizes_outer_run": False,
        "qualifies_real_run": False,
    }


def _install_stop_handlers() -> dict[int, object]:
    previous = {}

    def _handle(signum, _frame) -> None:
        STOP_REQUEST["reason"] = "interrupt"

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous[signum] = signal.getsignal(signum)
        signal.signal(signum, _handle)
    return previous


def _restore_stop_handlers(previous: dict[int, object]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def _bytes_written(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _write_json(path: Path, payload: object) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    partial.replace(path)


def _log(path: Path, message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()


if __name__ == "__main__":
    raise SystemExit(main())

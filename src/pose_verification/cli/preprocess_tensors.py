"""Prepare, plan, run and inspect batched signed-tensor preprocessing."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __name__ in ("__main__", "__mp_main__"):
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_name] = "1"

from pose_verification.preprocessing import modal_adapter  # noqa: E402
from pose_verification.preprocessing.bundle import build_bundle, load_bundle  # noqa: E402
from pose_verification.preprocessing.coordinator import (  # noqa: E402
    execute_plan,
    process_dispatcher,
    serial_dispatcher,
)
from pose_verification.preprocessing.plan import STRATEGIES, build_plan, imbalance  # noqa: E402
from pose_verification.preprocessing.reader import assemble_signed_cache, compare_with_reference  # noqa: E402
from pose_verification.preprocessing.storage import read_json, write_json_once  # noqa: E402
from pose_verification.preprocessing.worker import FAULT_PARTIAL, FAULT_UNACKNOWLEDGED  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="write a label-free evidence bundle")
    prepare.add_argument("--cohort-dir", required=True, type=Path)
    prepare.add_argument("--source-root", required=True, type=Path,
                         help="directory that relative shard paths are resolved against")
    prepare.add_argument("--camera-policy", required=True)
    prepare.add_argument("--bundle-dir", required=True, type=Path)
    group = prepare.add_mutually_exclusive_group(required=True)
    group.add_argument("--views-per-scene", type=int)
    group.add_argument("--all-views", action="store_true")

    plan = commands.add_parser("plan", help="write a deterministic partition plan")
    plan.add_argument("--bundle-dir", required=True, type=Path)
    plan.add_argument("--strategy", required=True, choices=STRATEGIES)
    plan.add_argument("--tasks", required=True, type=int)
    plan.add_argument("--max-keys-per-task", type=int, default=512)
    plan.add_argument("--output", required=True, type=Path)

    run = commands.add_parser("run", help="execute a plan locally")
    run.add_argument("--bundle-dir", required=True, type=Path)
    run.add_argument("--plan", required=True, type=Path)
    run.add_argument("--run-dir", required=True, type=Path)
    run.add_argument("--workers", type=int, default=0, help="0 runs in-process; otherwise subprocesses")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--interrupt-task", type=int, default=None)
    run.add_argument("--interrupt-stage", choices=(FAULT_PARTIAL, FAULT_UNACKNOWLEDGED), default=FAULT_PARTIAL)

    compare = commands.add_parser("compare", help="check exact equality with a reference cache")
    compare.add_argument("--run-dir", required=True, type=Path)
    compare.add_argument("--reference-dir", required=True, type=Path)
    compare.add_argument("--output", type=Path, default=None)

    assemble = commands.add_parser("assemble", help="stream partitions into the single-file cache layout")
    assemble.add_argument("--run-dir", required=True, type=Path)
    assemble.add_argument("--cache-dir", required=True, type=Path)

    dry = commands.add_parser("modal-dry-run", help="estimate a remote run without network access")
    dry.add_argument("--bundle-dir", required=True, type=Path)
    dry.add_argument("--plan", required=True, type=Path)
    dry.add_argument("--containers", type=int, default=4)
    dry.add_argument("--cpu-rate", type=float, default=modal_adapter.Rates.cpu_per_core_second)
    dry.add_argument("--memory-rate", type=float, default=modal_adapter.Rates.memory_per_gib_second)
    dry.add_argument("--seconds-per-key", type=float, default=modal_adapter.Rates.seconds_per_key)

    for name, text in (
        ("modal-stage", "upload the allowlisted bundle to a Modal volume"),
        ("modal-compatibility", "check exact agreement on one remote container"),
        ("modal-run", "execute a plan on Modal"),
    ):
        remote = commands.add_parser(name, help=text)
        remote.add_argument("--bundle-dir", required=True, type=Path)
        remote.add_argument("--volume", required=True)
        remote.add_argument("--environment", default=None)
        remote.add_argument("--authorize-remote", default=None, metavar="VOLUME:BUNDLE_PREFIX")
        if name != "modal-stage":
            remote.add_argument("--plan", required=True, type=Path)
            remote.add_argument("--run-dir", required=True, type=Path)
            remote.add_argument("--remote-run", required=True)
        if name == "modal-compatibility":
            remote.add_argument("--reference-run", required=True, type=Path)
            remote.add_argument("--task", type=int, action="append", default=None)
        if name == "modal-run":
            remote.add_argument("--compatibility", required=True, type=Path)
            remote.add_argument("--containers", type=int, default=1)
            remote.add_argument("--resume", action="store_true")
    return parser


def _summary(log: dict) -> dict:
    return {k: v for k, v in log.items() if k != "receipts"}


def _dispatch(args: argparse.Namespace) -> dict:
    if args.command == "prepare":
        bundle = build_bundle(args.cohort_dir, args.bundle_dir, source_root=args.source_root,
                              camera_policy=args.camera_policy,
                              views_per_scene=None if args.all_views else args.views_per_scene)
        return {"bundle_fingerprint": bundle["fingerprint"], "n_keys": len(bundle["keys"]),
                "n_views": sum(e["selected"] for e in bundle["ledger"])}
    if args.command == "plan":
        plan = build_plan(load_bundle(args.bundle_dir), strategy=args.strategy, n_tasks=args.tasks,
                          max_keys_per_task=args.max_keys_per_task)
        write_json_once(args.output, plan)
        return {"plan_fingerprint": plan["fingerprint"],
                "estimated_work": imbalance([t["estimated_work"] for t in plan["tasks"]])}
    if args.command == "run":
        plan = read_json(args.plan)
        faults = {}
        if args.interrupt_task is not None:
            faults[plan["tasks"][args.interrupt_task]["task_id"]] = args.interrupt_stage
        dispatcher = (serial_dispatcher(args.bundle_dir, args.run_dir, faults) if args.workers == 0
                      else process_dispatcher(args.bundle_dir, args.run_dir, args.workers, faults))
        return _summary(execute_plan(args.bundle_dir, args.run_dir, plan, dispatcher, resume=args.resume))
    if args.command == "compare":
        result = compare_with_reference(args.run_dir, args.reference_dir)
        if args.output is not None:
            write_json_once(args.output, result)
        return result
    if args.command == "assemble":
        payload = assemble_signed_cache(args.run_dir, args.cache_dir)
        return {"n_keys": payload["n_keys"], "tensor_bytes": payload["tensor_bytes"]}
    if args.command == "modal-dry-run":
        return modal_adapter.dry_run(
            args.bundle_dir, read_json(args.plan),
            modal_adapter.RemoteSettings(containers=args.containers),
            modal_adapter.Rates(cpu_per_core_second=args.cpu_rate, memory_per_gib_second=args.memory_rate,
                                seconds_per_key=args.seconds_per_key),
        )
    common = {"volume_name": args.volume, "authorization": args.authorize_remote,
              "environment": args.environment}
    if args.command == "modal-stage":
        return modal_adapter.stage_bundle(args.bundle_dir, **common)
    if args.command == "modal-compatibility":
        return _summary(modal_adapter.check_compatibility(
            args.bundle_dir, args.run_dir, read_json(args.plan), args.reference_run,
            remote_run=args.remote_run, task_indexes=args.task or (0,), **common))
    return _summary(modal_adapter.execute_remote(
        args.bundle_dir, args.run_dir, read_json(args.plan), read_json(args.compatibility),
        remote_run=args.remote_run, settings=modal_adapter.RemoteSettings(containers=args.containers),
        resume=args.resume, **common))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _dispatch(args)
    except (ValueError, OSError, RuntimeError, IndexError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result.get("exact") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())

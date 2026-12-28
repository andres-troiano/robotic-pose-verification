"""Benchmark bounded cache access and concurrent CPU training pairs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import time

from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation.cache_training import (
    SEEDS,
    compare_job_to_reference,
    host_peak_rss_bytes,
    job_dir,
    job_is_complete,
    overlap_seconds,
    prepare_direction_tables,
    process_rss_bytes,
    run_cpu_pair_job,
    swap_usage,
)
from pose_verification.geometry.transforms import CAMERA_POLICIES, camera_policy_name
from pose_verification.models.signed_reader import attach_signed_cache, verify_signed_cache
from pose_verification.models.spatial_cache import load_signed_spatial_cache


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify bounded cache access and concurrent CPU pairs.")
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cohort-dir", required=True, type=Path)
    shared.add_argument("--cache-dir", required=True, type=Path)
    shared.add_argument("--camera-policy", required=True, choices=CAMERA_POLICIES)

    verify = commands.add_parser("verify-cache", parents=[shared], help="verify the signed cache once")
    verify.add_argument("--output", required=True, type=Path)

    access = commands.add_parser("time-access", parents=[shared], help="compare baseline and bounded cache access")
    access.add_argument("--reader", required=True, choices=("baseline", "bounded"))
    access.add_argument("--output", required=True, type=Path)

    equality = commands.add_parser("compare-access", parents=[shared], help="compare baseline and bounded tensors")
    equality.add_argument("--output", required=True, type=Path)

    jobs = commands.add_parser("run-jobs", parents=[shared], help="run the two declared CPU pairs")
    jobs.add_argument("--receipt", required=True, type=Path)
    jobs.add_argument("--output-dir", required=True, type=Path)
    jobs.add_argument("--concurrency", required=True, type=int, choices=(1, 2))

    compare = commands.add_parser("compare-jobs", parents=[shared], help="compare completed jobs with M2.2 outputs")
    compare.add_argument("--run-dir", required=True, type=Path)
    compare.add_argument("--reference-dir", required=True, type=Path)
    compare.add_argument("--output", required=True, type=Path)
    return parser


def _write_json(path: Path, payload: object) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _time_access(args: argparse.Namespace) -> dict:
    camera_policy = camera_policy_name(args.camera_policy)
    started = time.perf_counter()
    if args.reader == "baseline":
        index, signed = load_signed_spatial_cache(
            cache_dir=args.cache_dir,
            cohort_dir=args.cohort_dir,
            camera_policy=camera_policy,
        )
        keys = list(index["keys"])
        sample = [signed[key] for key in keys[:128]]
        payload = {
            "reader": "baseline",
            "n_keys": len(keys),
            "order_preserved": list(signed) == keys,
            "open_seconds": time.perf_counter() - started,
            "sample_batch_shape": [len(sample), *sample[0].shape],
            "peak_rss_bytes": host_peak_rss_bytes(),
            "materialized_keys": len(signed),
        }
    else:
        verified = verify_signed_cache(
            cache_dir=args.cache_dir,
            cohort_dir=args.cohort_dir,
            camera_policy=camera_policy,
        )
        keys = list(verified.mapping)
        sample = [verified.mapping[key] for key in keys[:128]]
        attached = attach_signed_cache(cache_dir=args.cache_dir, receipt=verified.receipt)
        payload = {
            "reader": "bounded",
            "n_keys": len(keys),
            "order_preserved": keys == list(verified.index["keys"]),
            "open_seconds": time.perf_counter() - started,
            "timings": verified.timings,
            "sample_batch_shape": [len(sample), *sample[0].shape],
            "peak_rss_bytes": host_peak_rss_bytes(),
            "materialized_keys": 0,
            "attach_n_keys": len(attached.mapping),
            "receipt": verified.receipt,
            "mmap_writeable": bool(verified.tensors.flags.writeable),
        }
    _write_json(args.output, payload)
    return payload


def _worker(payload: dict) -> dict:
    return run_cpu_pair_job(
        cache_dir=Path(payload["cache_dir"]),
        receipt=payload["receipt"],
        tables=payload["tables"],
        output_dir=Path(payload["output_dir"]),
        seed=int(payload["seed"]),
    )


def _run_jobs(args: argparse.Namespace) -> dict:
    if args.output_dir.exists():
        raise ValueError(f"refusing to reuse existing output directory {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    camera_policy = camera_policy_name(args.camera_policy)
    receipt_payload = json.loads(args.receipt.read_text(encoding="utf-8"))
    receipt = receipt_payload["receipt"] if "receipt" in receipt_payload else receipt_payload
    attach_signed_cache(cache_dir=args.cache_dir, receipt=receipt)
    tables = prepare_direction_tables(cohort_dir=args.cohort_dir, camera_policy=camera_policy)
    serializable_tables = {
        "train_keys": list(tables["train_keys"]),
        "target_keys": list(tables["target_keys"]),
        "labels": tables["labels"],
        "weights": tables["weights"],
    }
    started = time.perf_counter()
    swap_before = swap_usage()
    payloads = [
        {
            "cache_dir": str(args.cache_dir),
            "receipt": receipt,
            "tables": serializable_tables,
            "output_dir": str(args.output_dir),
            "seed": seed,
        }
        for seed in SEEDS
    ]
    records = []
    samples = []
    if args.concurrency == 1:
        for payload in payloads:
            records.append(_worker(payload))
            samples.append({"unix": time.time(), "rss": process_rss_bytes([os_getpid()])})
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
            futures = [pool.submit(_worker, payload) for payload in payloads]
            while True:
                pending = [future for future in futures if not future.done()]
                pids = []
                for future in futures:
                    if future.done():
                        continue
                live = _live_pids(pool)
                samples.append(
                    {
                        "unix": time.time(),
                        "rss": process_rss_bytes(live or [os_getpid()]),
                    }
                )
                if not pending:
                    break
                time.sleep(1.0)
            records = [future.result() for future in futures]
    elapsed = time.perf_counter() - started
    examples = sum(int(record["n_train_keys"]) * 12 * 2 for record in records)
    payload = {
        "concurrency": args.concurrency,
        "elapsed_seconds": elapsed,
        "examples": examples,
        "examples_per_second": examples / elapsed if elapsed else None,
        "jobs": records,
        "overlap_seconds": overlap_seconds(records),
        "pids": [record["pid"] for record in records],
        "swap_before": swap_before,
        "swap_after": swap_usage(),
        "rss_samples": samples[-5:],
        "host_peak_rss_bytes": host_peak_rss_bytes(),
        "complete": all(job_is_complete(job_dir(args.output_dir, seed)) for seed in SEEDS),
    }
    (args.output_dir / "timing.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def os_getpid() -> int:
    import os

    return os.getpid()


def _live_pids(pool: ProcessPoolExecutor) -> list[int]:
    processes = getattr(pool, "_processes", {})
    return [proc.pid for proc in processes.values() if proc.pid]


def _compare_jobs(args: argparse.Namespace) -> dict:
    payload = {
        str(seed): compare_job_to_reference(
            job_path=job_dir(args.run_dir, seed),
            reference_dir=args.reference_dir,
            seed=seed,
        )
        for seed in SEEDS
    }
    payload["exact"] = all(item["exact"] for item in payload.values() if isinstance(item, dict) and "exact" in item)
    _write_json(args.output, payload)
    return payload


def _dispatch(args: argparse.Namespace) -> dict:
    if args.command == "verify-cache":
        if args.output.exists():
            raise ValueError(f"refusing to overwrite {args.output}")
        verified = verify_signed_cache(
            cache_dir=args.cache_dir,
            cohort_dir=args.cohort_dir,
            camera_policy=camera_policy_name(args.camera_policy),
        )
        payload = {"receipt": verified.receipt, "timings": verified.timings, "n_keys": len(verified.mapping)}
        _write_json(args.output, payload)
        return payload
    if args.command == "time-access":
        if args.output.exists():
            raise ValueError(f"refusing to overwrite {args.output}")
        return _time_access(args)
    if args.command == "compare-access":
        if args.output.exists():
            raise ValueError(f"refusing to overwrite {args.output}")
        camera_policy = camera_policy_name(args.camera_policy)
        _index, signed = load_signed_spatial_cache(
            cache_dir=args.cache_dir,
            cohort_dir=args.cohort_dir,
            camera_policy=camera_policy,
        )
        verified = verify_signed_cache(
            cache_dir=args.cache_dir,
            cohort_dir=args.cohort_dir,
            camera_policy=camera_policy,
        )
        mismatches = [
            key for key in signed if verified.mapping[key].tobytes() != signed[key].tobytes()
        ]
        payload = {
            "n_keys": len(signed),
            "order_preserved": list(verified.mapping) == list(signed),
            "n_mismatches": len(mismatches),
            "exact": not mismatches and list(verified.mapping) == list(signed),
        }
        _write_json(args.output, payload)
        return payload
    if args.command == "run-jobs":
        return _run_jobs(args)
    if args.output.exists():
        raise ValueError(f"refusing to overwrite {args.output}")
    return _compare_jobs(args)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _dispatch(args)
    except (ValueError, OSError, RuntimeError, FileNotFoundError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, default=str))
    if args.command == "time-access" and result.get("n_keys", 0) <= 0:
        return 1
    if args.command == "compare-access" and not result.get("exact"):
        return 1
    if args.command == "compare-jobs" and not result.get("exact"):
        return 1
    if args.command == "run-jobs" and not result.get("complete"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

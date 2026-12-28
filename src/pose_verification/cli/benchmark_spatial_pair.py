"""Benchmark one paired signed/unsigned training job on a local device."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation.spatial_pair import (
    DIRECTION,
    EXPECTED_BATCHES_PER_EPOCH,
    EXPECTED_EXAMPLES_PER_PAIR,
    EXPECTED_LAST_BATCH,
    EXPECTED_TRAIN_KEYS,
    METHODS,
    NUMERICAL_GATES,
    SEED,
    SPEC_SCHEMA,
    compare_decisions,
    compare_mappings,
    compare_one_update,
    file_fingerprint,
    load_pair_workload,
    mps_memory,
    one_update,
    profile_window,
    reconcile_workload,
    run_timed_pair,
    seed_view_decisions,
    sha256_json,
    software_record,
)
from pose_verification.geometry.transforms import CAMERA_POLICIES, camera_policy_name
from pose_verification.models.spatial_cnn import (
    BATCH_SIZE,
    N_EPOCHS,
    configure_training_device,
    initialize_model,
)


SOURCE_FILES = (
    "src/pose_verification/models/spatial_cnn.py",
    "src/pose_verification/models/spatial_cache.py",
    "src/pose_verification/evaluation/spatial_pair.py",
    "src/pose_verification/evaluation/spatial_verifiers.py",
    "src/pose_verification/cli/benchmark_spatial_pair.py",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile one locked S/U training pair.")
    commands = parser.add_subparsers(dest="command", required=True)

    spec = commands.add_parser("write-spec", help="write the benchmark specification")
    spec.add_argument("--output", required=True, type=Path)
    spec.add_argument("--source-root", required=True, type=Path)
    spec.add_argument("--locked-config", required=True, type=Path)
    spec.add_argument("--cache-dir", required=True, type=Path)
    spec.add_argument("--reference-dir", required=True, type=Path)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cohort-dir", required=True, type=Path)
    shared.add_argument("--cache-dir", required=True, type=Path)
    shared.add_argument("--camera-policy", required=True, choices=CAMERA_POLICIES)

    commands.add_parser("reconcile", parents=[shared], help="reconcile the declared workload")

    timed = commands.add_parser("time-pair", parents=[shared], help="time one S/U pair")
    timed.add_argument("--device", required=True, choices=("cpu", "mps"))
    timed.add_argument("--output-dir", required=True, type=Path)

    diagnose = commands.add_parser("diagnose", parents=[shared], help="run the one-update diagnostic")
    diagnose.add_argument("--output-dir", required=True, type=Path)

    profile = commands.add_parser("profile", parents=[shared], help="profile a short training window")
    profile.add_argument("--device", required=True, choices=("cpu", "mps"))
    profile.add_argument("--output", required=True, type=Path)
    profile.add_argument("--batches", type=int, default=16)

    compare = commands.add_parser("compare", parents=[shared], help="compare a finished pair with the saved reference")
    compare.add_argument("--run-dir", required=True, type=Path)
    compare.add_argument("--reference-dir", required=True, type=Path)
    compare.add_argument("--output", required=True, type=Path)
    compare.add_argument("--exact", action="store_true")

    check = commands.add_parser("check-mps", help="check MPS availability and a tiny placement test")
    check.add_argument("--output", required=True, type=Path)
    return parser


def _write_json(path: Path, payload: object) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_spec(args: argparse.Namespace) -> dict:
    sources = {}
    for name in SOURCE_FILES:
        sources[name] = file_fingerprint(args.source_root / name)
    payload = {
        "schema": SPEC_SCHEMA,
        "direction": f"{DIRECTION[0]}_to_{DIRECTION[1]}",
        "seed": SEED,
        "recipe": {
            "batch_size": BATCH_SIZE,
            "epochs": N_EPOCHS,
            "precision": "float32",
            "threads": 1,
            "methods": list(METHODS),
        },
        "expected_workload": {
            "n_train_keys": EXPECTED_TRAIN_KEYS,
            "batches_per_epoch": EXPECTED_BATCHES_PER_EPOCH,
            "last_batch": EXPECTED_LAST_BATCH,
            "examples_per_pair": EXPECTED_EXAMPLES_PER_PAIR,
        },
        "software": software_record(),
        "hardware": {
            "note": "Record the local Apple GPU only. Do not treat this as a CUDA measurement.",
        },
        "fingerprints": {
            "locked_config": sha256_file(args.locked_config),
            "cache_index": sha256_file(args.cache_dir / "index.json"),
            "cache_tensors": sha256_file(args.cache_dir / "signed_tensors.npy"),
            "reference_complete": sha256_file(
                args.reference_dir / f"{DIRECTION[0]}_to_{DIRECTION[1]}" / f"seed_{SEED}" / "COMPLETE.json"
            ),
            "sources": sources,
        },
        "measurement": {
            "clock": "time.perf_counter",
            "cache_opening": "separate from pair time",
            "pair_boundary": "verified tensors through both fits, checkpoint write, reload and target prediction",
            "mps_synchronize": True,
            "repeats": "one pair per backend, then one reversed-order repeat when practical",
            "profile": "separate short window; not included in pair totals",
        },
        "numerical_gates": NUMERICAL_GATES,
        "scientific_protocol": "unchanged; CPU remains the locked execution path",
    }
    payload["fingerprint"] = sha256_json({key: value for key, value in payload.items() if key != "fingerprint"})
    _write_json(args.output, payload)
    return payload


def _compare_run(args: argparse.Namespace) -> dict:
    camera_policy = camera_policy_name(args.camera_policy)
    workload = load_pair_workload(
        cohort_dir=args.cohort_dir,
        cache_dir=args.cache_dir,
        camera_policy=camera_policy,
    )
    predictions = json.loads((args.run_dir / "predictions.json").read_text(encoding="utf-8"))
    reference_predictions = json.loads(
        (args.reference_dir / f"{DIRECTION[0]}_to_{DIRECTION[1]}" / "seed_predictions.json").read_text(
            encoding="utf-8"
        )
    )
    reference_complete = json.loads(
        (
            args.reference_dir / f"{DIRECTION[0]}_to_{DIRECTION[1]}" / f"seed_{SEED}" / "COMPLETE.json"
        ).read_text(encoding="utf-8")
    )
    run_complete = json.loads((args.run_dir / "COMPLETE.json").read_text(encoding="utf-8"))
    gates = NUMERICAL_GATES["final_probabilities"]
    methods = {}
    for method in METHODS:
        expected = reference_predictions[method][str(SEED)]
        actual = predictions[method]
        if args.exact:
            mismatches = [key for key in workload.target_keys if actual[key] != expected[key]]
            probability = {
                "n": len(workload.target_keys),
                "n_mismatches": len(mismatches),
                "exact": not mismatches,
                "order_preserved": list(actual) == list(workload.target_keys),
            }
        else:
            probability = compare_mappings(actual, expected, **gates)
        actual_decisions = seed_view_decisions(
            candidates=workload.candidates,
            views=workload.target_views,
            feature_keys=workload.feature_keys,
            probabilities=actual,
        )
        expected_decisions = seed_view_decisions(
            candidates=workload.candidates,
            views=workload.target_views,
            feature_keys=workload.feature_keys,
            probabilities=expected,
        )
        methods[method] = {
            "probabilities": probability,
            "decisions": compare_decisions(actual_decisions, expected_decisions),
            "final_sha256_match": run_complete["methods"][method]["final_sha256"]
            == reference_complete["methods"][method]["final_sha256"],
            "saved_final_sha256": reference_complete["methods"][method]["final_sha256"],
            "run_final_sha256": run_complete["methods"][method]["final_sha256"],
        }
    identity = {
        "init_sha256_match": run_complete["init_sha256"] == reference_complete["init_sha256"] == workload.init_sha256,
        "epoch_order_match": run_complete["epoch_order_sha256"]
        == reference_complete["epoch_order_sha256"]
        == list(workload.order_digests),
        "n_examples_match": all(
            run_complete["methods"][method]["n_examples"] == EXPECTED_TRAIN_KEYS for method in METHODS
        ),
        "n_batches_match": all(
            run_complete["methods"][method]["n_batches"] == EXPECTED_BATCHES_PER_EPOCH * N_EPOCHS
            for method in METHODS
        ),
    }
    payload = {
        "exact_mode": bool(args.exact),
        "identity": identity,
        "methods": methods,
        "cache_seconds": workload.cache_seconds,
    }
    _write_json(args.output, payload)
    return payload


def _dispatch(args: argparse.Namespace) -> dict:
    if args.command == "write-spec":
        return _write_spec(args)
    if args.command == "check-mps":
        started = time.perf_counter()
        record = {"software": software_record(), "available": False}
        try:
            execution = configure_training_device("mps")
            model = initialize_model(SEED).to("mps")
            inputs = torch.zeros(2, 4, 64, 64, dtype=torch.float32, device="mps")
            logits = model(inputs)
            record.update(
                {
                    "available": True,
                    "execution": execution,
                    "logit_device": str(logits.device),
                    "parameter_device": str(next(model.parameters()).device),
                    "mps_memory": mps_memory(),
                }
            )
        except Exception as exc:
            record.update({"available": False, "error": f"{type(exc).__name__}: {exc}"})
        record["seconds"] = time.perf_counter() - started
        _write_json(args.output, record)
        return record
    camera_policy = camera_policy_name(args.camera_policy)
    workload = load_pair_workload(
        cohort_dir=args.cohort_dir,
        cache_dir=args.cache_dir,
        camera_policy=camera_policy,
    )
    if args.command == "reconcile":
        payload = {
            "workload": reconcile_workload(len(workload.train_keys)),
            "n_target_keys": len(workload.target_keys),
            "key_digest": workload.key_digest,
            "order_digests": list(workload.order_digests),
            "init_sha256": workload.init_sha256,
            "cache_seconds": workload.cache_seconds,
            "cache_keys": workload.cache_index["n_keys"],
        }
        return payload
    if args.command == "time-pair":
        return {
            "cache_seconds": workload.cache_seconds,
            **run_timed_pair(workload, args.output_dir, device=args.device),
        }
    if args.command == "diagnose":
        if args.output_dir.exists():
            raise ValueError(f"refusing to reuse existing benchmark directory {args.output_dir}")
        args.output_dir.mkdir(parents=True)
        cpu = {method: one_update(workload, method=method, device="cpu") for method in METHODS}
        mps = {method: one_update(workload, method=method, device="mps") for method in METHODS}
        compared = {method: compare_one_update(mps[method], cpu[method]) for method in METHODS}
        serializable = {
            method: {
                "within": compared[method]["within"],
                "logits": compared[method]["logits"],
                "loss": compared[method]["loss"],
                "gradient_max_abs": max(item["max_abs"] for item in compared[method]["gradients"].values()),
                "parameter_max_abs": max(item["max_abs"] for item in compared[method]["parameters"].values()),
                "mps_parameter_devices": mps[method]["parameter_devices"],
            }
            for method in METHODS
        }
        payload = {"methods": serializable, "within": all(item["within"] for item in serializable.values())}
        (args.output_dir / "diagnostic.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
    if args.command == "profile":
        payload = {
            method: profile_window(workload, method=method, device=args.device, n_batches=args.batches)
            for method in METHODS
        }
        _write_json(args.output, payload)
        return payload
    return _compare_run(args)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _dispatch(args)
    except (ValueError, OSError, RuntimeError, FileNotFoundError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, default=str))
    if args.command == "check-mps" and not result.get("available"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

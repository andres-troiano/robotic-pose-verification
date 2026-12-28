"""Concurrent CPU training jobs over a verified signed cache."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import torch

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.cohort import (
    load_cache_status,
    load_cohort_references,
    load_model_tables,
)
from pose_verification.evaluation.baseline_audit import operational_labels
from pose_verification.evaluation.weighting import (
    hierarchical_candidate_weights,
    rescale_weights_to_mean_one,
)
from pose_verification.models.features import fitting_feature_rows
from pose_verification.models.signed_reader import attach_signed_cache
from pose_verification.models.spatial_cnn import (
    clone_model,
    configure_deterministic_cpu,
    epoch_permutations,
    fit_spatial_cnn,
    initialize_model,
    permutation_sha256,
    predict_probabilities,
    state_dict_sha256,
)

DIRECTION = ("tube_fitting", "zigzag")
SEEDS = (17, 29)
METHODS = ("signed", "unsigned")
JOB_SCHEMA = "spatial_cpu_job_v1"


def host_peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def swap_usage() -> dict[str, str] | None:
    try:
        output = subprocess.check_output(["sysctl", "vm.swapusage"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"raw": output}


def process_rss_bytes(pids: Sequence[int]) -> dict[int, int]:
    if not pids:
        return {}
    output = subprocess.check_output(
        ["ps", "-o", "pid=,rss=", "-p", ",".join(str(pid) for pid in pids)],
        text=True,
    )
    measured = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            measured[int(parts[0])] = int(parts[1]) * 1024
    return measured


def prepare_direction_tables(
    *,
    cohort_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    _manifest, candidates, views = load_model_tables(cohort_dir, camera_policy=camera_policy)
    cache_status = load_cache_status(cohort_dir, candidates)
    features = fitting_feature_rows(candidates, cache_status)
    feature_by_key = {item.candidate_key: item for item in features}
    labels = operational_labels(candidates, load_cohort_references(cohort_dir))
    train_category, target_category = DIRECTION
    train_keys = tuple(
        item.candidate_key for item in features if item.view_key.startswith(f"{train_category}|")
    )
    target_keys = tuple(
        sorted(item.candidate_key for item in features if item.view_key.startswith(f"{target_category}|"))
    )
    train_views = [row for row in views if row["category"] == train_category]
    weights = rescale_weights_to_mean_one(
        hierarchical_candidate_weights(
            [(key, feature_by_key[key].view_key) for key in train_keys],
            {row["view_key"]: row["category"] for row in train_views},
            {row["view_key"]: int(row["scene"]) for row in train_views},
        )
    )
    return {
        "train_keys": train_keys,
        "target_keys": target_keys,
        "labels": {key: labels[key] for key in train_keys},
        "weights": weights,
    }


def job_dir(output_dir: Path, seed: int) -> Path:
    return Path(output_dir) / f"seed_{seed}"


def job_is_complete(path: Path) -> bool:
    marker = path / "COMPLETE.json"
    if not marker.is_file():
        return False
    record = json.loads(marker.read_text(encoding="utf-8"))
    if record.get("schema") != JOB_SCHEMA or record.get("complete") is not True:
        return False
    for method in METHODS:
        checkpoint = path / method / "model.pt"
        if not checkpoint.is_file():
            return False
        if sha256_file(checkpoint) != record["methods"][method]["checkpoint_sha256"]:
            return False
    predictions = path / "predictions.json"
    return predictions.is_file() and sha256_file(predictions) == record["predictions_sha256"]


def run_cpu_pair_job(
    *,
    cache_dir: Path,
    receipt: Mapping[str, object],
    tables: Mapping[str, object],
    output_dir: Path,
    seed: int,
    interrupt_before_complete: bool = False,
) -> dict[str, object]:
    """Train one locked CPU S/U pair from a verified cache receipt."""

    configure_deterministic_cpu()
    destination = job_dir(output_dir, seed)
    if job_is_complete(destination):
        record = json.loads((destination / "COMPLETE.json").read_text(encoding="utf-8"))
        record["reused"] = True
        return record
    if destination.exists():
        rejected = destination.with_name(destination.name + ".partial")
        if rejected.exists():
            raise ValueError(f"refusing to overwrite rejected partial job {rejected}")
        destination.rename(rejected)
    destination.mkdir(parents=True)
    started_wall = time.time()
    started = time.perf_counter()
    cache = attach_signed_cache(cache_dir=cache_dir, receipt=receipt)
    train_keys = list(tables["train_keys"])
    target_keys = list(tables["target_keys"])
    train_tensors = cache.subset(train_keys)
    target_tensors = cache.subset(target_keys)
    if set(train_tensors) & set(target_tensors):
        raise RuntimeError("training and target tensor keys overlap")
    orders = epoch_permutations(train_keys, seed=seed)
    initial = initialize_model(seed)
    init_sha256 = state_dict_sha256(initial)
    methods = {}
    predictions = {}
    for method in METHODS:
        result = fit_spatial_cnn(
            signed_by_key=train_tensors,
            labels=tables["labels"],
            weights=tables["weights"],
            method=method,
            seed=seed,
            initial_model=clone_model(initial),
            epoch_orders=orders,
        )
        if result.init_sha256 != init_sha256:
            raise RuntimeError("fitted model did not start from the paired initialization")
        method_dir = destination / method
        method_dir.mkdir()
        torch.save(result.model.state_dict(), method_dir / "model.pt")
        (method_dir / "history.json").write_text(
            json.dumps(result.history, indent=2) + "\n", encoding="utf-8"
        )
        reloaded = initialize_model(seed)
        state = torch.load(method_dir / "model.pt", map_location="cpu", weights_only=True)
        reloaded.load_state_dict(state)
        if state_dict_sha256(reloaded) != state_dict_sha256(result.model):
            raise RuntimeError(f"reloaded {method} checkpoint does not match the fitted tensors")
        predictions[method] = predict_probabilities(
            reloaded,
            target_tensors,
            target_keys,
            method=method,
        )
        methods[method] = {
            "init_sha256": result.init_sha256,
            "final_sha256": state_dict_sha256(result.model),
            "n_examples": result.n_examples,
            "n_batches": result.n_batches,
            "final_loss": result.history[-1]["mean_weighted_loss"],
            "finite_gradients": all(item["finite_gradients"] for item in result.history),
            "checkpoint_sha256": sha256_file(method_dir / "model.pt"),
        }
    (destination / "predictions.json").write_text(
        json.dumps(predictions, indent=2) + "\n", encoding="utf-8"
    )
    record = {
        "schema": JOB_SCHEMA,
        "complete": True,
        "seed": seed,
        "pid": os.getpid(),
        "started_unix": started_wall,
        "finished_unix": time.time(),
        "seconds": time.perf_counter() - started,
        "init_sha256": init_sha256,
        "epoch_order_sha256": [permutation_sha256(order) for order in orders],
        "n_train_keys": len(train_keys),
        "n_target_keys": len(target_keys),
        "methods": methods,
        "predictions_sha256": sha256_file(destination / "predictions.json"),
        "host_peak_rss_bytes": host_peak_rss_bytes(),
        "reused": False,
        "lazy_train_keys": len(train_tensors),
        "lazy_target_keys": len(target_tensors),
    }
    if interrupt_before_complete:
        (destination / "INTERRUPTED.json").write_text(
            json.dumps({"seed": seed, "complete": False}, indent=2) + "\n",
            encoding="utf-8",
        )
        return {**record, "complete": False, "interrupted": True}
    (destination / "COMPLETE.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def compare_job_to_reference(
    *,
    job_path: Path,
    reference_dir: Path,
    seed: int,
) -> dict[str, object]:
    record = json.loads((job_path / "COMPLETE.json").read_text(encoding="utf-8"))
    reference_complete = json.loads(
        (reference_dir / f"{DIRECTION[0]}_to_{DIRECTION[1]}" / f"seed_{seed}" / "COMPLETE.json").read_text(
            encoding="utf-8"
        )
    )
    reference_predictions = json.loads(
        (reference_dir / f"{DIRECTION[0]}_to_{DIRECTION[1]}" / "seed_predictions.json").read_text(
            encoding="utf-8"
        )
    )
    predictions = json.loads((job_path / "predictions.json").read_text(encoding="utf-8"))
    methods = {}
    for method in METHODS:
        reference_state = torch.load(
            reference_dir / f"{DIRECTION[0]}_to_{DIRECTION[1]}" / f"seed_{seed}" / method / "model.pt",
            map_location="cpu",
            weights_only=True,
        )
        actual_state = torch.load(job_path / method / "model.pt", map_location="cpu", weights_only=True)
        tensor_mismatches = [
            name
            for name in reference_state
            if name not in actual_state or not torch.equal(reference_state[name], actual_state[name])
        ]
        expected = reference_predictions[method][str(seed)]
        actual = predictions[method]
        probability_mismatches = [key for key in expected if actual.get(key) != expected[key]]
        methods[method] = {
            "tensor_match": not tensor_mismatches and set(actual_state) == set(reference_state),
            "tensor_mismatches": tensor_mismatches,
            "probability_exact": not probability_mismatches and list(actual) == list(expected),
            "n_probability_mismatches": len(probability_mismatches),
            "final_sha256_match": record["methods"][method]["final_sha256"]
            == reference_complete["methods"][method]["final_sha256"],
            "reference_final_sha256": reference_complete["methods"][method]["final_sha256"],
            "job_final_sha256": record["methods"][method]["final_sha256"],
        }
    identity = {
        "init_sha256_match": record["init_sha256"] == reference_complete["init_sha256"],
        "epoch_order_match": record["epoch_order_sha256"] == reference_complete["epoch_order_sha256"],
    }
    exact = identity["init_sha256_match"] and identity["epoch_order_match"] and all(
        item["tensor_match"] and item["probability_exact"] and item["final_sha256_match"]
        for item in methods.values()
    )
    return {"seed": seed, "exact": exact, "identity": identity, "methods": methods}


def overlap_seconds(records: Sequence[Mapping[str, object]]) -> float:
    windows = [
        (float(item["started_unix"]), float(item["finished_unix"]), int(item["pid"]))
        for item in records
        if not item.get("reused")
    ]
    if len(windows) < 2:
        return 0.0
    latest_start = max(item[0] for item in windows)
    earliest_finish = min(item[1] for item in windows)
    pids = {item[2] for item in windows}
    if len(pids) < 2:
        return 0.0
    return max(0.0, earliest_finish - latest_start)

"""Paired signed/unsigned training benchmark helpers.

The functions reuse the locked spatial CNN recipe. They do not change the
scientific protocol or open reserved categories.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
import torch
from torch import nn

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.cohort import (
    load_cache_status,
    load_cohort_references,
    load_model_tables,
)
from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    select_view_decisions,
)
from pose_verification.evaluation.baseline_audit import operational_labels
from pose_verification.evaluation.eligibility import candidate_is_rank_eligible
from pose_verification.evaluation.weighting import (
    hierarchical_candidate_weights,
    rescale_weights_to_mean_one,
)
from pose_verification.models.baselines import PROBABILITY_THRESHOLD
from pose_verification.models.features import fitting_feature_rows
from pose_verification.models.spatial_cache import load_signed_spatial_cache
from pose_verification.models.spatial_cnn import (
    ADAM_BETAS,
    ADAM_EPS,
    BATCH_SIZE,
    LEARNING_RATE,
    N_EPOCHS,
    WEIGHT_DECAY,
    clone_model,
    configure_training_device,
    epoch_permutations,
    fit_spatial_cnn,
    initialize_model,
    permutation_sha256,
    predict_probabilities,
    resolve_training_device,
    state_dict_sha256,
    synchronize_device,
    tensors_for_method,
)

DIRECTION = ("tube_fitting", "zigzag")
SEED = 29
METHODS = ("signed", "unsigned")
EXPECTED_TRAIN_KEYS = 18_883
EXPECTED_BATCHES_PER_EPOCH = 148
EXPECTED_LAST_BATCH = 67
EXPECTED_EXAMPLES_PER_PAIR = 453_192
SPEC_SCHEMA = "spatial_pair_benchmark_v1"

# Declared before any MPS comparison. Discrete identities stay exact.
# One-step bounds allow float32 reduction-order drift across backends.
# Full-pair probability bounds are diagnostic only and do not qualify a backend.
NUMERICAL_GATES = {
    "cpu_replay": "exact",
    "one_step": {
        "logits": {"atol": 1e-5, "rtol": 1e-4},
        "loss": {"atol": 1e-6, "rtol": 1e-5},
        "gradients": {"atol": 1e-5, "rtol": 1e-4},
        "parameters": {"atol": 1e-5, "rtol": 1e-4},
    },
    "final_probabilities": {"atol": 1e-4, "rtol": 1e-3},
    "justification": (
        "float32 machine epsilon is about 1.2e-7. A 64x64 convolution reduces "
        "thousands of terms, so backend differences of 1e-5 to 1e-4 are the "
        "expected diagnostic scale. The full-pair probability bound is 1e-4 "
        "absolute, well below a 0.90 decision margin except near an exact "
        "threshold or ranking tie. Those discrete changes are reported even "
        "when probabilities remain inside the bound."
    ),
}


@dataclass(frozen=True)
class PairWorkload:
    train_category: str
    target_category: str
    seed: int
    train_keys: tuple[str, ...]
    target_keys: tuple[str, ...]
    train_tensors: dict[str, np.ndarray]
    target_tensors: dict[str, np.ndarray]
    labels: dict[str, bool]
    weights: dict[str, float]
    candidates: list[dict[str, str]]
    target_views: list[dict[str, str]]
    feature_keys: frozenset[str]
    cache_index: dict[str, object]
    cache_seconds: float
    key_digest: str
    order_digests: tuple[str, ...]
    init_sha256: str


def sha256_json(payload: object) -> str:
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def host_peak_rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def mps_memory() -> dict[str, int] | None:
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return None
    current = getattr(torch.mps, "current_allocated_memory", None)
    driver = getattr(torch.mps, "driver_allocated_memory", None)
    recommended = getattr(torch.mps, "recommended_max_memory", None)
    payload = {}
    if current is not None:
        payload["current_allocated_bytes"] = int(current())
    if driver is not None:
        payload["driver_allocated_bytes"] = int(driver())
    if recommended is not None:
        payload["recommended_max_bytes"] = int(recommended())
    return payload or None


def software_record() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mps_built": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built()),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }


def expected_batches(n_keys: int, batch_size: int = BATCH_SIZE) -> tuple[int, int]:
    if n_keys <= 0:
        raise ValueError("training requires at least one key")
    batches = math.ceil(n_keys / batch_size)
    last = n_keys % batch_size or batch_size
    return batches, last


def reconcile_workload(n_train_keys: int) -> dict[str, int]:
    batches, last = expected_batches(n_train_keys)
    examples = n_train_keys * N_EPOCHS * len(METHODS)
    record = {
        "n_train_keys": n_train_keys,
        "batches_per_epoch": batches,
        "last_batch": last,
        "epochs": N_EPOCHS,
        "examples_per_pair": examples,
    }
    expected = {
        "n_train_keys": EXPECTED_TRAIN_KEYS,
        "batches_per_epoch": EXPECTED_BATCHES_PER_EPOCH,
        "last_batch": EXPECTED_LAST_BATCH,
        "epochs": N_EPOCHS,
        "examples_per_pair": EXPECTED_EXAMPLES_PER_PAIR,
    }
    if record != expected:
        raise ValueError(f"workload does not match the declared pair: {record} != {expected}")
    return record


def within_tolerance(actual: float, expected: float, *, atol: float, rtol: float) -> bool:
    return abs(actual - expected) <= atol + rtol * abs(expected)


def compare_arrays(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> dict[str, float | int | bool]:
    left = np.asarray(actual, dtype=np.float64)
    right = np.asarray(expected, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("compared arrays have different shapes")
    delta = np.abs(left - right)
    scale = atol + rtol * np.abs(right)
    return {
        "n": int(left.size),
        "max_abs": float(delta.max()) if delta.size else 0.0,
        "max_rel": float((delta / np.maximum(np.abs(right), 1e-12)).max()) if delta.size else 0.0,
        "n_outside": int(np.count_nonzero(delta > scale)),
        "finite": bool(np.isfinite(left).all() and np.isfinite(right).all()),
        "within": bool(np.all(delta <= scale)),
    }


def compare_mappings(
    actual: Mapping[str, float],
    expected: Mapping[str, float],
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    if list(actual) != list(expected) and set(actual) != set(expected):
        raise ValueError("probability maps do not share the same keys")
    keys = list(expected)
    if set(actual) != set(expected):
        raise ValueError("probability maps do not share the same keys")
    left = np.array([actual[key] for key in keys], dtype=np.float64)
    right = np.array([expected[key] for key in keys], dtype=np.float64)
    summary = compare_arrays(left, right, atol=atol, rtol=rtol)
    summary["order_preserved"] = list(actual) == list(expected)
    return summary


def seed_view_decisions(
    *,
    candidates: Sequence[Mapping[str, str]],
    views: Sequence[Mapping[str, str]],
    feature_keys: set[str] | frozenset[str],
    probabilities: Mapping[str, float],
) -> dict[str, list[dict[str, object]]]:
    inventory = [row["view_key"] for row in views]
    inventory_set = set(inventory)
    scored = []
    by_view: dict[str, list[Mapping[str, str]]] = {view: [] for view in inventory}
    for row in candidates:
        if row["view_key"] in inventory_set:
            by_view[row["view_key"]].append(row)
    for view_key in inventory:
        for row in by_view[view_key]:
            key = row["candidate_key"]
            eligible = candidate_is_rank_eligible(row) and key in feature_keys
            score = float(probabilities.get(key, 0.0)) if eligible else 0.0
            scored.append(CandidateScore(candidate_key=key, view_key=view_key, score=score, eligible=eligible))
    always = select_view_decisions(scored, inventory, threshold=None, seed=TIE_BREAK_SEED)
    thresholded = []
    winners = {item.view_key: item for item in always}
    for view_key in inventory:
        decision = winners[view_key]
        probability = None if decision.winner_key is None else probabilities.get(decision.winner_key)
        forwarded = bool(
            decision.winner_key is not None
            and probability is not None
            and probability >= PROBABILITY_THRESHOLD
        )
        thresholded.append(
            {
                "view_key": view_key,
                "winner_key": decision.winner_key,
                "winner_score": probability,
                "forwarded": forwarded,
            }
        )
    return {
        "always_forward": [
            {
                "view_key": item.view_key,
                "winner_key": item.winner_key,
                "winner_score": item.winner_score,
                "forwarded": item.forwarded,
            }
            for item in always
        ],
        "probability_0.90": thresholded,
    }


def compare_decisions(
    actual: Mapping[str, Sequence[Mapping[str, object]]],
    expected: Mapping[str, Sequence[Mapping[str, object]]],
) -> dict[str, object]:
    changed_winners = []
    changed_threshold = []
    for left, right in zip(actual["always_forward"], expected["always_forward"], strict=True):
        if left["view_key"] != right["view_key"]:
            raise ValueError("decision views are not aligned")
        if left["winner_key"] != right["winner_key"]:
            changed_winners.append(left["view_key"])
    for left, right in zip(actual["probability_0.90"], expected["probability_0.90"], strict=True):
        if bool(left["forwarded"]) != bool(right["forwarded"]) or left["winner_key"] != right["winner_key"]:
            changed_threshold.append(left["view_key"])
    return {
        "n_views": len(expected["always_forward"]),
        "changed_winners": changed_winners,
        "changed_threshold_decisions": changed_threshold,
        "n_changed_winners": len(changed_winners),
        "n_changed_threshold_decisions": len(changed_threshold),
    }


def load_pair_workload(
    *,
    cohort_dir: Path,
    cache_dir: Path,
    camera_policy: str,
) -> PairWorkload:
    started = time.perf_counter()
    cache_index, signed = load_signed_spatial_cache(
        cache_dir=cache_dir,
        cohort_dir=cohort_dir,
        camera_policy=camera_policy,
    )
    cache_seconds = time.perf_counter() - started
    _manifest, candidates, views = load_model_tables(cohort_dir, camera_policy=camera_policy)
    cache_status = load_cache_status(cohort_dir, candidates)
    features = fitting_feature_rows(candidates, cache_status)
    feature_by_key = {item.candidate_key: item for item in features}
    references = load_cohort_references(cohort_dir)
    labels = operational_labels(candidates, references)
    train_category, target_category = DIRECTION
    train_keys = tuple(
        item.candidate_key for item in features if item.view_key.startswith(f"{train_category}|")
    )
    reconcile_workload(len(train_keys))
    train_views = [row for row in views if row["category"] == train_category]
    weights = rescale_weights_to_mean_one(
        hierarchical_candidate_weights(
            [(key, feature_by_key[key].view_key) for key in train_keys],
            {row["view_key"]: row["category"] for row in train_views},
            {row["view_key"]: int(row["scene"]) for row in train_views},
        )
    )
    target_keys = tuple(
        sorted(item.candidate_key for item in features if item.view_key.startswith(f"{target_category}|"))
    )
    orders = epoch_permutations(list(train_keys), seed=SEED)
    initial = initialize_model(SEED)
    return PairWorkload(
        train_category=train_category,
        target_category=target_category,
        seed=SEED,
        train_keys=train_keys,
        target_keys=target_keys,
        train_tensors={key: signed[key] for key in train_keys},
        target_tensors={key: signed[key] for key in target_keys},
        labels={key: labels[key] for key in train_keys},
        weights=weights,
        candidates=list(candidates),
        target_views=[row for row in views if row["category"] == target_category],
        feature_keys=frozenset(feature_by_key),
        cache_index=cache_index,
        cache_seconds=cache_seconds,
        key_digest=sha256_json(list(train_keys)),
        order_digests=tuple(permutation_sha256(order) for order in orders),
        init_sha256=state_dict_sha256(initial),
    )


def fit_pair(workload: PairWorkload, *, device: str) -> dict[str, object]:
    configure_training_device(device)
    orders = epoch_permutations(list(workload.train_keys), seed=workload.seed)
    initial = initialize_model(workload.seed)
    init_sha256 = state_dict_sha256(initial)
    if init_sha256 != workload.init_sha256:
        raise RuntimeError("paired initialization changed")
    records = {
        "seed": workload.seed,
        "device": device,
        "init_sha256": init_sha256,
        "epoch_order_sha256": [permutation_sha256(order) for order in orders],
        "methods": {},
    }
    models = {}
    started = time.perf_counter()
    for method in METHODS:
        method_started = time.perf_counter()
        result = fit_spatial_cnn(
            signed_by_key=workload.train_tensors,
            labels=workload.labels,
            weights=workload.weights,
            method=method,
            seed=workload.seed,
            initial_model=clone_model(initial),
            epoch_orders=orders,
            device=device,
        )
        synchronize_device(device)
        if result.init_sha256 != init_sha256:
            raise RuntimeError("fitted model did not start from the paired initialization")
        if list(result.epoch_order_sha256) != records["epoch_order_sha256"]:
            raise RuntimeError("paired models did not share epoch order hashes")
        records["methods"][method] = {
            "init_sha256": result.init_sha256,
            "final_sha256": state_dict_sha256(result.model),
            "n_examples": result.n_examples,
            "n_batches": result.n_batches,
            "final_loss": result.history[-1]["mean_weighted_loss"],
            "finite_gradients": all(item["finite_gradients"] for item in result.history),
            "history": result.history,
            "train_seconds": time.perf_counter() - method_started,
        }
        models[method] = result.model
    records["train_seconds"] = time.perf_counter() - started
    records["models"] = models
    return records


def save_pair(output_dir: Path, fitted: Mapping[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    methods = {}
    for method in METHODS:
        method_dir = output_dir / method
        method_dir.mkdir()
        model = fitted["models"][method]
        torch.save(model.state_dict(), method_dir / "model.pt")
        history = fitted["methods"][method]["history"]
        (method_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        methods[method] = {key: value for key, value in fitted["methods"][method].items() if key != "history"}
        methods[method]["checkpoint_sha256"] = sha256_file(method_dir / "model.pt")
    marker = {
        "seed": fitted["seed"],
        "device": fitted["device"],
        "init_sha256": fitted["init_sha256"],
        "epoch_order_sha256": fitted["epoch_order_sha256"],
        "methods": methods,
        "train_seconds": fitted["train_seconds"],
    }
    (output_dir / "COMPLETE.json").write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")


def reload_and_validate(
    output_dir: Path,
    workload: PairWorkload,
    *,
    device: str,
) -> dict[str, object]:
    marker = json.loads((output_dir / "COMPLETE.json").read_text(encoding="utf-8"))
    predictions = {}
    started = time.perf_counter()
    for method in METHODS:
        model = initialize_model(workload.seed)
        state = torch.load(output_dir / method / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        digest = state_dict_sha256(model)
        if digest != marker["methods"][method]["final_sha256"]:
            raise RuntimeError(f"reloaded {method} checkpoint does not match the completion marker")
        predictions[method] = predict_probabilities(
            model,
            workload.target_tensors,
            list(workload.target_keys),
            method=method,
            device=device,
        )
        if any(not math.isfinite(value) for value in predictions[method].values()):
            raise RuntimeError(f"nonfinite {method} probabilities")
    synchronize_device(device)
    return {
        "reload_seconds": time.perf_counter() - started,
        "predictions": predictions,
        "marker": marker,
    }


def run_timed_pair(
    workload: PairWorkload,
    output_dir: Path,
    *,
    device: str,
) -> dict[str, object]:
    if output_dir.exists():
        raise ValueError(f"refusing to reuse existing benchmark directory {output_dir}")
    synchronize_device(device)
    started = time.perf_counter()
    fitted = fit_pair(workload, device=device)
    train_seconds = fitted["train_seconds"]
    checkpoint_started = time.perf_counter()
    save_pair(output_dir, fitted)
    checkpoint_seconds = time.perf_counter() - checkpoint_started
    validated = reload_and_validate(output_dir, workload, device=device)
    synchronize_device(device)
    elapsed = time.perf_counter() - started
    examples = EXPECTED_EXAMPLES_PER_PAIR
    record = {
        "device": device,
        "cache_seconds": workload.cache_seconds,
        "train_seconds": train_seconds,
        "checkpoint_seconds": checkpoint_seconds,
        "reload_seconds": validated["reload_seconds"],
        "pair_seconds": elapsed,
        "examples": examples,
        "examples_per_second": examples / train_seconds if train_seconds else None,
        "host_peak_rss_bytes": host_peak_rss_bytes(),
        "mps_memory": mps_memory() if device == "mps" else None,
        "init_sha256": fitted["init_sha256"],
        "epoch_order_sha256": fitted["epoch_order_sha256"],
        "methods": {
            method: {key: value for key, value in fitted["methods"][method].items() if key != "history"}
            for method in METHODS
        },
    }
    (output_dir / "predictions.json").write_text(
        json.dumps(validated["predictions"], indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "timing.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def one_update(
    workload: PairWorkload,
    *,
    method: str,
    device: str,
) -> dict[str, object]:
    configure_training_device(device)
    resolved = resolve_training_device(device)
    orders = epoch_permutations(list(workload.train_keys), seed=workload.seed)
    batch_keys = orders[0][:BATCH_SIZE]
    model = initialize_model(workload.seed)
    init_sha256 = state_dict_sha256(model)
    if resolved.type != "cpu":
        model.to(resolved)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    inputs = torch.from_numpy(tensors_for_method(workload.train_tensors, batch_keys, method=method))
    targets = torch.tensor(
        [1.0 if workload.labels[key] else 0.0 for key in batch_keys],
        dtype=torch.float32,
    )
    batch_weights = torch.tensor(
        [float(workload.weights[key]) for key in batch_keys],
        dtype=torch.float32,
    )
    if resolved.type != "cpu":
        inputs, targets, batch_weights = inputs.to(resolved), targets.to(resolved), batch_weights.to(resolved)
    model.train()
    with torch.no_grad():
        initial_logits = model(inputs).detach().cpu().numpy()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = torch.mean(batch_weights * loss_fn(logits, targets))
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite diagnostic loss")
    loss.backward()
    gradients = {
        name: parameter.grad.detach().cpu().numpy().copy()
        for name, parameter in model.named_parameters()
    }
    if any(not np.isfinite(value).all() for value in gradients.values()):
        raise RuntimeError("nonfinite diagnostic gradient")
    optimizer.step()
    synchronize_device(device)
    parameters = {name: tensor.detach().cpu().numpy().copy() for name, tensor in model.state_dict().items()}
    return {
        "method": method,
        "device": device,
        "batch_keys": batch_keys,
        "init_sha256": init_sha256,
        "initial_logits": initial_logits,
        "loss": float(loss.detach().cpu()),
        "gradients": gradients,
        "parameters": parameters,
        "parameter_devices": sorted({str(parameter.device) for parameter in model.parameters()}),
    }


def compare_one_update(actual: Mapping[str, object], expected: Mapping[str, object]) -> dict[str, object]:
    gates = NUMERICAL_GATES["one_step"]
    if actual["batch_keys"] != expected["batch_keys"] or actual["init_sha256"] != expected["init_sha256"]:
        raise ValueError("one-step diagnostic inputs or initialization differ")
    logits = compare_arrays(
        np.asarray(actual["initial_logits"]),
        np.asarray(expected["initial_logits"]),
        **gates["logits"],
    )
    loss_ok = within_tolerance(float(actual["loss"]), float(expected["loss"]), **gates["loss"])
    gradients = {}
    parameters = {}
    for name, values in expected["gradients"].items():
        gradients[name] = compare_arrays(np.asarray(actual["gradients"][name]), np.asarray(values), **gates["gradients"])
    for name, values in expected["parameters"].items():
        parameters[name] = compare_arrays(
            np.asarray(actual["parameters"][name]), np.asarray(values), **gates["parameters"]
        )
    return {
        "logits": logits,
        "loss": {
            "actual": actual["loss"],
            "expected": expected["loss"],
            "within": loss_ok,
            "abs": abs(float(actual["loss"]) - float(expected["loss"])),
        },
        "gradients": gradients,
        "parameters": parameters,
        "within": bool(
            logits["within"]
            and loss_ok
            and all(item["within"] for item in gradients.values())
            and all(item["within"] for item in parameters.values())
        ),
    }


def profile_window(
    workload: PairWorkload,
    *,
    method: str,
    device: str,
    n_batches: int = 16,
) -> dict[str, object]:
    configure_training_device(device)
    resolved = resolve_training_device(device)
    orders = epoch_permutations(list(workload.train_keys), seed=workload.seed)
    model = initialize_model(workload.seed)
    if resolved.type != "cpu":
        model.to(resolved)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    totals = {
        "loading_collation": 0.0,
        "device_preparation": 0.0,
        "forward": 0.0,
        "loss": 0.0,
        "backward": 0.0,
        "optimizer": 0.0,
    }
    model.train()
    order = orders[0]
    used = 0
    for start in range(0, min(len(order), n_batches * BATCH_SIZE), BATCH_SIZE):
        batch_keys = order[start : start + BATCH_SIZE]
        tick = time.perf_counter()
        inputs = torch.from_numpy(tensors_for_method(workload.train_tensors, batch_keys, method=method))
        targets = torch.tensor(
            [1.0 if workload.labels[key] else 0.0 for key in batch_keys],
            dtype=torch.float32,
        )
        batch_weights = torch.tensor(
            [float(workload.weights[key]) for key in batch_keys],
            dtype=torch.float32,
        )
        totals["loading_collation"] += time.perf_counter() - tick
        tick = time.perf_counter()
        if resolved.type != "cpu":
            inputs, targets, batch_weights = (
                inputs.to(resolved),
                targets.to(resolved),
                batch_weights.to(resolved),
            )
            synchronize_device(device)
        totals["device_preparation"] += time.perf_counter() - tick
        optimizer.zero_grad(set_to_none=True)
        tick = time.perf_counter()
        logits = model(inputs)
        synchronize_device(device)
        totals["forward"] += time.perf_counter() - tick
        tick = time.perf_counter()
        loss = torch.mean(batch_weights * loss_fn(logits, targets))
        synchronize_device(device)
        totals["loss"] += time.perf_counter() - tick
        tick = time.perf_counter()
        loss.backward()
        synchronize_device(device)
        totals["backward"] += time.perf_counter() - tick
        tick = time.perf_counter()
        optimizer.step()
        synchronize_device(device)
        totals["optimizer"] += time.perf_counter() - tick
        used += 1
    tick = time.perf_counter()
    cpu_state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    totals["checkpoint_copy"] = time.perf_counter() - tick
    measured = sum(totals.values())
    shares = {name: (value / measured if measured else None) for name, value in totals.items()}
    return {
        "device": device,
        "method": method,
        "n_batches": used,
        "timing_kind": "synchronized_host" if device == "mps" else "host",
        "note": (
            "Host clocks around synchronized section boundaries. These are not "
            "Metal kernel times."
        ),
        "seconds": totals,
        "shares": shares,
        "host_peak_rss_bytes": host_peak_rss_bytes(),
        "mps_memory": mps_memory() if device == "mps" else None,
        "n_parameters": int(sum(tensor.numel() for tensor in cpu_state.values())),
    }


def file_fingerprint(path: Path) -> str:
    return sha256_file(path)

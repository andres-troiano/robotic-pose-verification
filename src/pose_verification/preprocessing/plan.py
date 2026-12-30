"""Deterministic whole-view partitions of an evidence bundle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import resources
import hashlib
import heapq
import statistics

import numpy as np

from pose_verification.models.spatial_maps import POOLED_SIZE, SIGNED_CHANNELS, preprocessing_fingerprint
from pose_verification.preprocessing.bundle import selected_views
from pose_verification.preprocessing.storage import IntegrityError, fingerprint

PLAN_SCHEMA = "preprocessing_plan_v1"
EQUAL_VIEWS = "equal_views"
BALANCED = "balanced_proposals"
STRATEGIES = (EQUAL_VIEWS, BALANCED)
TENSOR_SHAPE = (SIGNED_CHANNELS, POOLED_SIZE, POOLED_SIZE)
TENSOR_BYTES = SIGNED_CHANNELS * POOLED_SIZE * POOLED_SIZE * 4

IMPLEMENTATION_MODULES = (
    "datasets/category_plan.py",
    "evaluation/evidence_cache.py",
    "evaluation/support.py",
    "models/spatial_cache.py",
    "models/spatial_maps.py",
    "preprocessing/bundle.py",
    "preprocessing/plan.py",
    "preprocessing/storage.py",
    "preprocessing/worker.py",
)


def implementation_fingerprint() -> str:
    root = resources.files("pose_verification")
    sources = {
        name: hashlib.sha256(root.joinpath(name).read_bytes()).hexdigest()
        for name in IMPLEMENTATION_MODULES
    }
    return fingerprint({"sources": sources, "numpy": np.__version__})


def partition_views(views: Sequence[Mapping], n_tasks: int, strategy: str) -> list[list[int]]:
    """Return positions of whole views for each task, in cohort order within a task."""

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown partition strategy: {strategy}")
    if n_tasks < 1 or n_tasks > len(views):
        raise ValueError("task count must be between 1 and the number of views")
    if strategy == EQUAL_VIEWS:
        size, extra = divmod(len(views), n_tasks)
        groups, start = [], 0
        for task in range(n_tasks):
            stop = start + size + (1 if task < extra else 0)
            groups.append(list(range(start, stop)))
            start = stop
        return groups
    groups = [[] for _ in range(n_tasks)]
    loads = [0] * n_tasks
    order = sorted(range(len(views)), key=lambda i: (-views[i]["n_eligible"], i))
    for position in order:
        task = min(range(n_tasks), key=lambda t: (loads[t], len(groups[t]), t))
        groups[task].append(position)
        loads[task] += views[position]["n_eligible"]
    return [sorted(group) for group in groups]


def imbalance(loads: Sequence[float]) -> dict[str, float]:
    mean = statistics.fmean(loads)
    return {
        "min": min(loads),
        "max": max(loads),
        "mean": mean,
        "max_over_mean": (max(loads) / mean) if mean else 0.0,
        "coefficient_of_variation": (statistics.pstdev(loads) / mean) if mean else 0.0,
    }


def _max_task_keys(loads: Sequence[int], n_tasks: int, strategy: str) -> int:
    """Return the largest task load produced by the existing whole-view partitioner."""

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown partition strategy: {strategy}")
    if n_tasks < 1 or n_tasks > len(loads):
        raise ValueError("task count must be between 1 and the number of views")
    if strategy == EQUAL_VIEWS:
        size, extra = divmod(len(loads), n_tasks)
        start = 0
        maximum = 0
        for task in range(n_tasks):
            stop = start + size + (1 if task < extra else 0)
            maximum = max(maximum, sum(loads[start:stop]))
            start = stop
        return maximum
    order = sorted(range(len(loads)), key=lambda index: (-loads[index], index))
    heap = [(0, 0, task) for task in range(n_tasks)]
    heapq.heapify(heap)
    maximum = 0
    for index in order:
        load, count, task = heapq.heappop(heap)
        load += loads[index]
        maximum = max(maximum, load)
        heapq.heappush(heap, (load, count + 1, task))
    return maximum


def adaptive_task_count(
    views: Sequence[Mapping],
    *,
    strategy: str,
    preferred_tasks: int = 128,
    max_keys_per_task: int = 512,
) -> int:
    """Choose a deterministic whole-view task count within the per-task key limit.

    A valid preferred count is preserved. When the whole-view allocation would exceed the
    limit, the count expands to the smallest deterministic valid count found for the same
    partitioner. Views that cannot fit a task are refused explicitly.
    """

    if strategy not in STRATEGIES:
        raise ValueError(f"unknown partition strategy: {strategy}")
    if preferred_tasks < 1:
        raise ValueError("preferred_tasks must be positive")
    if max_keys_per_task < 1:
        raise ValueError("max_keys_per_task must be positive")
    if not views:
        raise ValueError("task count must be between 1 and the number of views")
    loads = []
    for position, view in enumerate(views):
        load = int(view["n_eligible"])
        if load > max_keys_per_task:
            identity = view.get("view_key", f"at index {position}")
            raise ValueError(
                f"view {identity} has {load} keys, above the limit of {max_keys_per_task}"
            )
        loads.append(load)
    minimum = max(1, min(preferred_tasks, len(views)))
    if _max_task_keys(loads, minimum, strategy) <= max_keys_per_task:
        return minimum
    total = sum(loads)
    lower = max(minimum, (total + max_keys_per_task - 1) // max_keys_per_task)
    upper = len(views)
    if _max_task_keys(loads, upper, strategy) > max_keys_per_task:
        raise ValueError(f"no whole-view partition fits the limit of {max_keys_per_task}")
    low, high = lower, upper
    while low < high:
        middle = (low + high) // 2
        if _max_task_keys(loads, middle, strategy) <= max_keys_per_task:
            high = middle
        else:
            low = middle + 1
    if _max_task_keys(loads, low, strategy) <= max_keys_per_task:
        return low
    for candidate in range(low + 1, upper + 1):
        if _max_task_keys(loads, candidate, strategy) <= max_keys_per_task:
            return candidate
    raise ValueError(f"no whole-view partition fits the limit of {max_keys_per_task}")


def build_plan(bundle: Mapping, *, strategy: str, n_tasks: int, max_keys_per_task: int = 512) -> dict:
    views = selected_views(bundle)
    evidence = {view["view_key"]: view for view in bundle["views"]}
    implementation = implementation_fingerprint()
    preprocessing = preprocessing_fingerprint()
    if bundle["preprocessing_fingerprint"] != preprocessing:
        raise IntegrityError("bundle preprocessing fingerprint is stale")
    for view in views:
        key = view["view_key"]
        count = len(evidence[key]["candidates"]) if key in evidence else 0
        if count > max_keys_per_task:
            raise ValueError(f"view {key} has {count} keys, above the limit of {max_keys_per_task}")
    tasks = []
    for index, positions in enumerate(partition_views(views, n_tasks, strategy)):
        view_keys = [views[i]["view_key"] for i in positions]
        keys = [c["candidate_key"] for k in view_keys if k in evidence for c in evidence[k]["candidates"]]
        if len(keys) > max_keys_per_task:
            raise ValueError(f"task {index} has {len(keys)} keys, above the limit of {max_keys_per_task}")
        identity = {
            "input": bundle["fingerprint"],
            "views": view_keys,
            "keys": fingerprint(keys),
            "implementation": implementation,
            "preprocessing": preprocessing,
        }
        tasks.append(
            {
                "index": index,
                "task_id": fingerprint(identity),
                "identity": identity,
                "views": view_keys,
                "keys": keys,
                "estimated_work": len(keys),
            }
        )
    body = {
        "schema": PLAN_SCHEMA,
        **({"scope": bundle["scope"]} if "scope" in bundle else {}),
        "strategy": strategy,
        "n_tasks": n_tasks,
        "max_keys_per_task": max_keys_per_task,
        "bundle_fingerprint": bundle["fingerprint"],
        "cohort_fingerprint": bundle["cohort_fingerprint"],
        "camera_policy": bundle["camera_policy"],
        "implementation_fingerprint": implementation,
        "preprocessing_fingerprint": preprocessing,
        "keys": list(bundle["keys"]),
        "tasks": tasks,
    }
    return {**body, "fingerprint": fingerprint(body)}


def validate_plan(plan: Mapping, bundle: Mapping) -> dict:
    """Recompute the plan and reject any stale or altered content."""

    if plan.get("schema") != PLAN_SCHEMA:
        raise IntegrityError("unexpected preprocessing plan schema")
    try:
        expected = build_plan(
            bundle,
            strategy=plan["strategy"],
            n_tasks=plan["n_tasks"],
            max_keys_per_task=plan["max_keys_per_task"],
        )
    except (KeyError, ValueError) as exc:
        raise IntegrityError(f"invalid preprocessing plan: {exc}") from exc
    if expected != plan:
        raise IntegrityError("stale preprocessing plan: inputs, implementation or configuration changed")
    return expected

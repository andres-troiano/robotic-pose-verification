"""Adaptive whole-view planning beyond the original 128-task, 512-key-per-task limit."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN
from pose_verification.evaluation.evidence_cache import (
    encode_candidate_map,
    read_view_cache,
    restore_native_maps,
)
from pose_verification.models.spatial_maps import pooled_signed_tensor, preprocessing_fingerprint
from pose_verification.preprocessing import cohort_cache
from pose_verification.preprocessing.bundle import write_bundle
from pose_verification.preprocessing.cohort_cache import pool_cohort
from pose_verification.preprocessing.coordinator import execute_plan, serial_dispatcher
from pose_verification.preprocessing.plan import (
    BALANCED,
    adaptive_task_count,
    build_plan,
    partition_views,
    validate_plan,
)
from pose_verification.preprocessing.reader import PartitionedTensors, assemble_signed_cache
from pose_verification.preprocessing.storage import fingerprint
from pose_verification.preprocessing.worker import FAULT_PARTIAL, InjectedFault


def _views(sizes: list[int]) -> list[dict[str, object]]:
    return [
        {"view_key": f"view|{index}", "n_eligible": size}
        for index, size in enumerate(sizes)
    ]


def _max_load(views: list[dict[str, object]], n_tasks: int) -> int:
    groups = partition_views(views, n_tasks, BALANCED)
    return max(sum(int(views[position]["n_eligible"]) for position in group) for group in groups)


def _bundle(sizes: list[int]) -> dict[str, object]:
    views = []
    ledger = []
    keys = []
    for index, size in enumerate(sizes):
        view_key = f"view|{index}"
        candidates = [
            {"candidate_key": f"{view_key}|{position}"} for position in range(size)
        ]
        keys.extend(item["candidate_key"] for item in candidates)
        if candidates:
            views.append({"view_key": view_key, "candidates": candidates})
        ledger.append({"view_key": view_key, "n_eligible": size, "selected": True})
    return {
        "fingerprint": fingerprint(["synthetic", sizes]),
        "cohort_fingerprint": fingerprint(["cohort", sizes]),
        "camera_policy": "gram",
        "preprocessing_fingerprint": preprocessing_fingerprint(),
        "ledger": ledger,
        "views": views,
        "keys": keys,
    }


def _reserved_sized_loads() -> list[int]:
    positive = [40 + (index * 37) % 66 for index in range(3451)]
    for index in range(724):
        positive[index] += 1
    sizes = positive + [0] * 24
    assert len(sizes) == 3475 and sum(sizes) == 250_889
    return sizes


def test_adaptive_task_count_preserves_development_sized_plan() -> None:
    sizes = [20] * 1227 + [19] * 160
    views = _views(sizes)
    assert len(views) == 1387 and sum(sizes) == 27_580
    count = adaptive_task_count(
        views, strategy=BALANCED, preferred_tasks=128, max_keys_per_task=512
    )
    assert count == 128
    assert _max_load(views, count) <= 512


def test_adaptive_task_count_crosses_previous_capacity_boundary() -> None:
    boundary = _views([512] * 128)
    assert adaptive_task_count(
        boundary, strategy=BALANCED, preferred_tasks=128, max_keys_per_task=512
    ) == 128

    larger = _views([512] * 128 + [1])
    assert _max_load(larger, 128) == 513
    count = adaptive_task_count(
        larger, strategy=BALANCED, preferred_tasks=128, max_keys_per_task=512
    )
    assert count == 129
    assert _max_load(larger, count) == 512


def test_adaptive_task_count_handles_reserved_scale_without_tensors() -> None:
    sizes = _reserved_sized_loads()
    views = _views(sizes)
    assert _max_load(views, 128) > 512
    ceiling = math.ceil(sum(sizes) / 512)
    assert ceiling == 491
    assert _max_load(views, ceiling) > 512

    count = adaptive_task_count(
        views, strategy=BALANCED, preferred_tasks=128, max_keys_per_task=512
    )
    assert count > ceiling
    assert _max_load(views, count) <= 512
    assert count == adaptive_task_count(
        views, strategy=BALANCED, preferred_tasks=128, max_keys_per_task=512
    )


def test_oversized_whole_view_is_refused_explicitly(tmp_path, monkeypatch) -> None:
    views = _views([10, 513, 4])
    with pytest.raises(
        ValueError, match=r"view view\|1 has 513 keys, above the limit of 512"
    ):
        adaptive_task_count(
            views, strategy=BALANCED, preferred_tasks=128, max_keys_per_task=512
        )

    bundle = _bundle([2, 6, 1])
    with pytest.raises(
        ValueError, match=r"view view\|1 has 6 keys, above the limit of 5"
    ):
        build_plan(bundle, strategy=BALANCED, n_tasks=2, max_keys_per_task=5)

    output = tmp_path / "output"
    (output / "bundle").mkdir(parents=True)
    (output / "bundle" / "bundle.json").write_text("{}", encoding="utf-8")
    (output / "cohort").mkdir()
    (output / "cohort" / "cohort_manifest.json").write_text(
        json.dumps({"fingerprint": "cohort"}), encoding="utf-8"
    )
    oversized = {
        "cohort_fingerprint": "cohort",
        "ledger": [{"view_key": "view|1", "n_eligible": 513, "selected": True}],
    }
    monkeypatch.setattr(cohort_cache, "load_bundle", lambda *_args, **_kwargs: oversized)
    with pytest.raises(
        ValueError, match=r"view view\|1 has 513 keys, above the limit of 512"
    ):
        pool_cohort(
            output_dir=output,
            cohort_dir=output / "cohort",
            source_root=tmp_path,
            camera_policy="gram",
            scope_plan=DEVELOPMENT_PLAN,
            dispatcher=lambda *_args: None,
        )
    assert not (output / "preprocess_plan.json").exists()


def test_adaptive_plan_covers_and_orders_keys_once_with_task_limits() -> None:
    sizes = [257] * 129
    bundle = _bundle(sizes)
    views = _views(sizes)
    count = adaptive_task_count(
        views, strategy=BALANCED, preferred_tasks=128, max_keys_per_task=512
    )
    assert count == 129
    plan = build_plan(
        bundle, strategy=BALANCED, n_tasks=count, max_keys_per_task=512
    )
    assert plan == build_plan(
        bundle, strategy=BALANCED, n_tasks=count, max_keys_per_task=512
    )
    assert validate_plan(plan, bundle) == plan
    assert len(plan["tasks"]) == 129
    assert all(len(task["keys"]) <= 512 for task in plan["tasks"])
    flattened = [key for task in plan["tasks"] for key in task["keys"]]
    assert len(flattened) == len(set(flattened)) == len(bundle["keys"]) == 33_153
    assert sorted(flattened) == sorted(bundle["keys"])
    assert plan["keys"] == bundle["keys"]
    positions = {key: index for index, key in enumerate(bundle["keys"])}
    for task in plan["tasks"]:
        assert [positions[key] for key in task["keys"]] == sorted(
            positions[key] for key in task["keys"]
        )


def test_pool_cohort_selects_adaptive_tasks_for_reserved_scale(tmp_path, monkeypatch) -> None:
    sizes = _reserved_sized_loads()
    views = _views(sizes)
    output = tmp_path / "output"
    (output / "bundle").mkdir(parents=True)
    (output / "bundle" / "bundle.json").write_text("{}", encoding="utf-8")
    (output / "cohort").mkdir()
    (output / "cohort" / "cohort_manifest.json").write_text(
        json.dumps({"fingerprint": "cohort"}), encoding="utf-8"
    )
    bundle = {
        "fingerprint": "bundle",
        "cohort_fingerprint": "cohort",
        "ledger": [
            {"view_key": view["view_key"], "n_eligible": view["n_eligible"], "selected": True}
            for view in views
        ],
        "views": [],
        "keys": [],
    }
    captured = {}

    def fake_build_plan(_bundle, *, strategy, n_tasks, max_keys_per_task):
        captured.update(
            strategy=strategy, n_tasks=n_tasks, max_keys_per_task=max_keys_per_task
        )
        return {"fingerprint": "plan", "tasks": [{"index": i} for i in range(n_tasks)]}

    def fake_execute_plan(_bundle_dir, _run_dir, plan, _dispatcher, *, resume, scope_plan):
        captured["plan"] = plan
        return {"content_fingerprint": "pool"}

    monkeypatch.setattr(cohort_cache, "load_bundle", lambda *_args, **_kwargs: bundle)
    monkeypatch.setattr(cohort_cache, "build_plan", fake_build_plan)
    monkeypatch.setattr(cohort_cache, "execute_plan", fake_execute_plan)
    monkeypatch.setattr(cohort_cache, "assemble_signed_cache", lambda *_args, **_kwargs: {})
    result = pool_cohort(
        output_dir=output,
        cohort_dir=output / "cohort",
        source_root=tmp_path,
        camera_policy="gram",
        scope_plan=DEVELOPMENT_PLAN,
        dispatcher=lambda *_args: None,
    )
    assert captured["strategy"] == BALANCED
    assert captured["max_keys_per_task"] == 512
    assert captured["n_tasks"] > 128
    assert _max_load(views, captured["n_tasks"]) <= 512
    assert result["n_tasks"] == len(captured["plan"]["tasks"])


def test_more_than_128_tasks_resume_and_assemble_signed_cache(tmp_path) -> None:
    mask = np.ones((4, 4), dtype=bool)
    maps = {
        "silhouette": mask,
        "agreement": mask,
        "nearer": ~mask,
        "farther": ~mask,
        "missing": ~mask,
    }
    evidence = {}
    ledger = []
    for index in range(129):
        view_key = f"tube_fitting|1|Ensenso|PPF|{index}"
        item = encode_candidate_map(
            candidate_key=f"{view_key}|0",
            evidence=maps,
            native_shape=(4, 4),
            valid_transform=True,
        )
        evidence[view_key] = [item]
        ledger.append(
            {
                "view_key": view_key,
                "category": "tube_fitting",
                "scene": 1,
                "n_proposals": 1,
                "n_eligible": 1,
                "placeholders": [],
                "selected": True,
            }
        )
    bundle_dir = tmp_path / "bundle"
    bundle = write_bundle(
        bundle_dir,
        cohort_id="cohort",
        camera_policy="gram",
        ledger=ledger,
        evidence=evidence,
        selection={},
    )
    plan = build_plan(bundle, strategy=BALANCED, n_tasks=129, max_keys_per_task=512)
    assert len(plan["tasks"]) == 129
    run_dir = tmp_path / "pool"
    failing = plan["tasks"][-1]["task_id"]
    with pytest.raises(InjectedFault):
        execute_plan(
            bundle_dir,
            run_dir,
            plan,
            serial_dispatcher(bundle_dir, run_dir, {failing: FAULT_PARTIAL}),
        )
    assert not (run_dir / "manifest.json").exists()
    resumed = execute_plan(
        bundle_dir,
        run_dir,
        plan,
        serial_dispatcher(bundle_dir, run_dir),
        resume=True,
    )
    assert len(resumed["reused"]) == 128
    assert resumed["dispatched"] == [failing]
    again = execute_plan(
        bundle_dir,
        run_dir,
        plan,
        serial_dispatcher(bundle_dir, run_dir),
        resume=True,
    )
    assert again["reused"] == [task["task_id"] for task in plan["tasks"]]
    assert again["dispatched"] == []
    tensors = PartitionedTensors(run_dir)
    assert len(tensors.manifest["partitions"]) == 129
    assert list(tensors) == bundle["keys"]

    cache_dir = tmp_path / "signed_cache"
    payload = assemble_signed_cache(run_dir, cache_dir)
    assert payload["n_keys"] == 129
    assert payload["keys"] == bundle["keys"]
    assert payload["shape"] == [129, 4, 64, 64]
    assert payload["dtype"] == "float32"
    cached = np.load(cache_dir / "signed_tensors.npy", mmap_mode="r")
    assert cached.shape == (129, 4, 64, 64) and cached.dtype == np.float32
    for view in bundle["views"]:
        for item in read_view_cache(bundle_dir / view["evidence"]):
            expected = pooled_signed_tensor(restore_native_maps(item))
            actual = tensors[item.candidate_key]
            assert actual.tobytes() == expected.tobytes()
            position = bundle["keys"].index(item.candidate_key)
            assert cached[position].tobytes() == expected.tobytes()

import json

import pytest

from pose_verification.preprocessing.bundle import (
    build_bundle,
    bundle_files,
    load_bundle,
    load_workload,
    select_views,
    write_bundle,
)
from pose_verification.preprocessing.plan import (
    BALANCED,
    EQUAL_VIEWS,
    build_plan,
    imbalance,
    partition_views,
    validate_plan,
)
from pose_verification.preprocessing.storage import IntegrityError


def test_bundle_holds_only_eligible_evidence_and_accounts_for_every_view(workload):
    bundle = load_bundle(workload.bundle_dir)
    assert len(bundle["ledger"]) == 8
    assert len(bundle["keys"]) == 18
    invalid = "zigzag|1|Ensenso|PPF|0|1"
    assert invalid not in bundle["keys"]
    ledger = {e["view_key"]: e for e in bundle["ledger"]}
    assert ledger["zigzag|1|Ensenso|PPF|0"]["placeholders"] == [
        {"candidate_key": invalid, "status": "invalid_transform"}]
    assert ledger["zigzag|1|Ensenso|PPF|1"]["n_proposals"] == 0
    assert "zigzag|1|Ensenso|PPF|1" not in {v["view_key"] for v in bundle["views"]}
    for name in bundle_files(bundle):
        payload = (workload.bundle_dir / name).read_bytes()
        assert b"label" not in payload and b"acceptable" not in payload
    with pytest.raises(IntegrityError, match="overwrite"):
        build_bundle(workload.cohort, workload.bundle_dir, source_root=workload.root,
                     camera_policy="gram", views_per_scene=None)


def test_bundle_rejects_extra_or_changed_files(workload):
    extra = workload.bundle_dir / ".env"
    extra.write_text("secret")
    with pytest.raises(IntegrityError, match="allowlist"):
        load_bundle(workload.bundle_dir)
    extra.unlink()
    evidence = workload.bundle_dir / workload.bundle["views"][0]["evidence"]
    evidence.write_bytes(evidence.read_bytes() + b"x")
    with pytest.raises(IntegrityError, match="mismatch"):
        load_bundle(workload.bundle_dir)


def test_changed_source_evidence_is_refused(workload):
    shard = next((workload.root / "shards").iterdir())
    (shard / "evidence.npz").write_bytes(b"broken")
    with pytest.raises(IntegrityError, match="source evidence.npz"):
        build_bundle(workload.cohort, workload.root / "other", source_root=workload.root,
                     camera_policy="gram", views_per_scene=None)


def test_reserved_categories_are_refused(tmp_path):
    entry = {"view_key": "gear|1|Ensenso|PPF|0", "n_eligible": 0, "selected": True}
    with pytest.raises(IntegrityError, match="development"):
        write_bundle(tmp_path / "b", cohort_id="c", camera_policy="gram", ledger=[entry], evidence={},
                     selection={})
    assert not (tmp_path / "b").exists()


def test_selection_is_deterministic_and_keeps_edge_views(workload):
    inventory = load_workload(workload.cohort, source_root=workload.root, camera_policy="gram")
    chosen = select_views(inventory, views_per_scene=2)
    assert chosen == select_views(inventory, views_per_scene=2)
    assert "zigzag|1|Ensenso|PPF|0" in chosen and "zigzag|1|Ensenso|PPF|1" in chosen
    assert "tube_fitting|1|Ensenso|PPF|0" in chosen and "tube_fitting|1|Ensenso|PPF|1" in chosen
    assert "tube_fitting|1|Ensenso|PPF|2" not in chosen
    order = [v["view_key"] for v in inventory["views"]]
    assert chosen == [k for k in order if k in chosen]


def test_partitions_cover_identical_work(workload):
    equal = build_plan(workload.bundle, strategy=EQUAL_VIEWS, n_tasks=4)
    balanced = build_plan(workload.bundle, strategy=BALANCED, n_tasks=4)
    assert balanced == build_plan(workload.bundle, strategy=BALANCED, n_tasks=4)
    for plan in (equal, balanced):
        assert len(plan["tasks"]) == 4
        assert sorted(k for t in plan["tasks"] for k in t["keys"]) == sorted(workload.bundle["keys"])
        assert sum(len(t["views"]) for t in plan["tasks"]) == 8
        assert validate_plan(plan, workload.bundle) == plan
    assert [len(t["views"]) for t in equal["tasks"]] == [2, 2, 2, 2]
    spread = {p["strategy"]: imbalance([t["estimated_work"] for t in p["tasks"]]) for p in (equal, balanced)}
    assert spread[BALANCED]["max"] <= spread[EQUAL_VIEWS]["max"]


def test_balanced_ties_follow_cohort_order():
    views = [{"n_eligible": 1}] * 4
    assert partition_views(views, 2, BALANCED) == [[0, 2], [1, 3]]
    assert partition_views(views, 3, EQUAL_VIEWS) == [[0, 1], [2], [3]]


def test_altered_plan_and_oversized_tasks_are_refused(workload):
    plan = json.loads(json.dumps(build_plan(workload.bundle, strategy=BALANCED, n_tasks=2)))
    plan["tasks"][0]["keys"].pop()
    with pytest.raises(IntegrityError, match="stale"):
        validate_plan(plan, workload.bundle)
    with pytest.raises(ValueError, match="limit"):
        build_plan(workload.bundle, strategy=EQUAL_VIEWS, n_tasks=1, max_keys_per_task=3)

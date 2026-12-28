import json
import random
import shutil

import numpy as np
import pytest

from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation.evidence_cache import read_view_cache, restore_native_maps
from pose_verification.models.spatial_cache import _array_sha256, load_signed_spatial_cache
from pose_verification.models.spatial_maps import pooled_signed_tensor, unsigned_from_signed
from pose_verification.preprocessing import plan as plan_module
from pose_verification.preprocessing.bundle import build_bundle
from pose_verification.preprocessing.coordinator import (
    execute_plan,
    open_run,
    process_dispatcher,
    publish_manifest,
    reconcile,
    serial_dispatcher,
)
from pose_verification.preprocessing.plan import BALANCED, EQUAL_VIEWS, build_plan
from pose_verification.preprocessing.reader import PartitionedTensors, assemble_signed_cache, compare_with_reference
from pose_verification.preprocessing.storage import IntegrityError, canonical_json
from pose_verification.preprocessing.worker import (
    COMPLETE_FILE,
    FAULT_PARTIAL,
    FAULT_UNACKNOWLEDGED,
    INDEX_FILE,
    TENSORS_FILE,
    InjectedFault,
    content_digest,
    run_attempt,
    task_descriptor,
)


def _plan(workload, strategy=BALANCED, n=4):
    return build_plan(workload.bundle, strategy=strategy, n_tasks=n)


def _run(workload, name, plan, faults=None, resume=False):
    run_dir = workload.root / name
    return execute_plan(workload.bundle_dir, run_dir, plan,
                        serial_dispatcher(workload.bundle_dir, run_dir, faults), resume=resume)


def _opened(workload, name, plan):
    run_dir = workload.root / name
    open_run(run_dir, plan, resume=False)
    return run_dir


def _attempt(workload, run_dir, plan, index=0, run_id="r"):
    receipt = run_attempt(workload.bundle_dir, run_dir, task_descriptor(plan, plan["tasks"][index], run_id))
    return run_dir / "attempts" / receipt["task_id"] / receipt["attempt_id"]


def _reseal(folder, index=None):
    if index is not None:
        (folder / INDEX_FILE).write_bytes(canonical_json(index) + b"\n")
    index = json.loads((folder / INDEX_FILE).read_text())
    marker = json.loads((folder / COMPLETE_FILE).read_text())
    marker["outputs"] = {n: sha256_file(folder / n) for n in (TENSORS_FILE, INDEX_FILE)}
    marker["content"] = content_digest(index)
    (folder / COMPLETE_FILE).write_bytes(canonical_json(marker) + b"\n")


def test_outputs_match_production_preprocessing_in_original_order(workload):
    plan = _plan(workload)
    _run(workload, "clean", plan)
    tensors = PartitionedTensors(workload.root / "clean")
    assert list(tensors) == workload.bundle["keys"]
    for view in workload.bundle["views"]:
        for item in read_view_cache(workload.bundle_dir / view["evidence"]):
            expected = pooled_signed_tensor(restore_native_maps(item))
            actual = tensors[item.candidate_key]
            assert actual.dtype == np.float32 and actual.tobytes() == expected.tobytes()
            assert unsigned_from_signed(actual).shape == expected.shape
    assert len(tensors.manifest["ledger"]) == 8


def test_assembled_cache_is_accepted_by_the_existing_reader(workload, monkeypatch):
    _run(workload, "clean", _plan(workload))
    cache = workload.root / "cache"
    assemble_signed_cache(workload.root / "clean", cache)
    monkeypatch.chdir(workload.root)
    index, signed = load_signed_spatial_cache(cache_dir=cache, cohort_dir=workload.cohort, camera_policy="gram")
    assert index["keys"] == workload.bundle["keys"] and len(signed) == 18
    assert compare_with_reference(workload.root / "clean", cache)["exact"]


def test_subprocess_workers_reproduce_serial_content(workload):
    plan = _plan(workload)
    serial = _run(workload, "serial", plan)
    run_dir = workload.root / "parallel"
    parallel = execute_plan(workload.bundle_dir, run_dir, plan, process_dispatcher(workload.bundle_dir, run_dir, 2))
    assert parallel["content_fingerprint"] == serial["content_fingerprint"]
    assert all(set(r["metrics"]["threads"].values()) == {"1"} for r in parallel["receipts"])


def test_subprocess_failure_stops_dispatch(workload):
    plan = _plan(workload)
    run_dir = workload.root / "stopped"
    failing = plan["tasks"][0]["task_id"]
    dispatcher = process_dispatcher(workload.bundle_dir, run_dir, 1, {failing: FAULT_PARTIAL})
    with pytest.raises(InjectedFault):
        execute_plan(workload.bundle_dir, run_dir, plan, dispatcher)
    assert [p.name for p in (run_dir / "attempts").iterdir()] == [failing]


def test_bounded_dispatch_keeps_running_and_unscheduled_work_distinct(workload):
    plan = _plan(workload)
    assert len(plan["tasks"]) == 4
    run_dir = workload.root / "bounded"
    failing = plan["tasks"][0]["task_id"]
    dispatcher = process_dispatcher(workload.bundle_dir, run_dir, 2, {failing: FAULT_PARTIAL})
    with pytest.raises(InjectedFault):
        execute_plan(workload.bundle_dir, run_dir, plan, dispatcher)
    failed = json.loads(next((run_dir / "runs").glob("*.json")).read_text())
    assert failed["dispatched"] == [task["task_id"] for task in plan["tasks"]]
    started = {path.name for path in (run_dir / "attempts").iterdir()}
    assert failing in started
    assert started <= {task["task_id"] for task in plan["tasks"]}
    assert len(started) < len(plan["tasks"])
    acknowledged = {receipt["task_id"] for receipt in failed["receipts"]}
    assert failing not in acknowledged
    assert acknowledged <= started
    resumed = execute_plan(
        workload.bundle_dir, run_dir, plan,
        process_dispatcher(workload.bundle_dir, run_dir, 2), resume=True,
    )
    assert resumed["dispatched"] == [
        task["task_id"] for task in plan["tasks"] if task["task_id"] not in resumed["reused"]
    ]
    clean = _run(workload, "clean", plan)
    assert resumed["content_fingerprint"] == clean["content_fingerprint"]
    assert list(PartitionedTensors(run_dir)) == workload.bundle["keys"]


def test_partial_failure_resumes_to_identical_content(workload):
    plan = _plan(workload)
    clean = _run(workload, "clean", plan)
    failing = plan["tasks"][2]["task_id"]
    with pytest.raises(InjectedFault):
        _run(workload, "broken", plan, {failing: FAULT_PARTIAL})
    assert not (workload.root / "broken" / "manifest.json").exists()
    resumed = _run(workload, "broken", plan, resume=True)
    assert resumed["reused"] == [t["task_id"] for t in plan["tasks"][:2]]
    assert resumed["dispatched"] == [t["task_id"] for t in plan["tasks"][2:]]
    assert [a["task_id"] for a in resumed["incomplete_attempts"]] == [failing]
    assert resumed["content_fingerprint"] == clean["content_fingerprint"]


def test_lost_acknowledgment_is_recovered_without_recomputation(workload):
    plan = _plan(workload)
    clean = _run(workload, "clean", plan)
    last = plan["tasks"][-1]["task_id"]
    with pytest.raises(InjectedFault):
        _run(workload, "lost", plan, {last: FAULT_UNACKNOWLEDGED})
    resumed = _run(workload, "lost", plan, resume=True)
    assert resumed["dispatched"] == [] and last in resumed["reused"]
    assert resumed["content_fingerprint"] == clean["content_fingerprint"]


def test_identical_duplicates_and_shuffled_completion_are_reconciled(workload):
    plan = _plan(workload)
    clean = _run(workload, "clean", plan)
    run_dir = workload.root / "dup"

    def dispatch(descriptors):
        order = descriptors + descriptors[:2]
        random.Random(3).shuffle(order)
        receipts = [run_attempt(workload.bundle_dir, run_dir, d) for d in order]
        yield from reversed(receipts)

    log = execute_plan(workload.bundle_dir, run_dir, plan, dispatch)
    assert len(log["duplicate_attempts"]) == 2
    assert log["content_fingerprint"] == clean["content_fingerprint"]
    manifest = PartitionedTensors(run_dir).manifest
    assert len(manifest["partitions"]) == len(plan["tasks"])


def test_conflicting_duplicate_is_rejected(workload):
    plan = _plan(workload)
    run_dir = _opened(workload, "conflict", plan)
    _attempt(workload, run_dir, plan, run_id="a")
    other = _attempt(workload, run_dir, plan, run_id="b")
    tensors = np.load(other / TENSORS_FILE)
    tensors[0] = tensors[0][::-1]
    np.save(other / TENSORS_FILE, tensors)
    index = json.loads((other / INDEX_FILE).read_text())
    index["entries"][0]["tensor_sha256"] = _array_sha256(tensors[0])
    _reseal(other, index)
    with pytest.raises(IntegrityError, match="conflicting"):
        reconcile(run_dir, plan, workload.bundle)


def test_accepted_result_is_never_replaced(workload):
    plan = _plan(workload)
    run_dir = _opened(workload, "keep", plan)
    first = _attempt(workload, run_dir, plan, run_id="z")
    task_id = plan["tasks"][0]["task_id"]
    assert reconcile(run_dir, plan, workload.bundle)["accepted"][task_id]["attempt_id"] == first.name
    _attempt(workload, run_dir, plan, run_id="a")
    assert reconcile(run_dir, plan, workload.bundle)["accepted"][task_id]["attempt_id"] == first.name
    shutil.rmtree(first)
    with pytest.raises(IntegrityError, match="accepted result"):
        reconcile(run_dir, plan, workload.bundle)


def test_corruption_fails_closed(workload):
    plan = _plan(workload)
    _run(workload, "clean", plan)
    run_dir = workload.root / "clean"
    part = json.loads((run_dir / "manifest.json").read_text())["partitions"][0]
    path = run_dir / "attempts" / part["task_id"] / part["attempt_id"] / TENSORS_FILE
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(IntegrityError, match="corrupted"):
        _run(workload, "clean", plan, resume=True)
    with pytest.raises(IntegrityError, match="corrupted"):
        PartitionedTensors(run_dir)


@pytest.mark.parametrize("change", ["missing", "extra", "nan", "dtype"])
def test_invalid_partitions_are_rejected(workload, change):
    plan = _plan(workload)
    run_dir = _opened(workload, "bad", plan)
    folder = _attempt(workload, run_dir, plan)
    index = json.loads((folder / INDEX_FILE).read_text())
    tensors = np.load(folder / TENSORS_FILE)
    if change == "missing":
        index["entries"].pop()
    elif change == "extra":
        index["entries"].append({**index["entries"][0], "candidate_key": "extra|0"})
    elif change == "nan":
        tensors[0, 0, 0, 0] = np.nan
        np.save(folder / TENSORS_FILE, tensors)
        index["entries"][0]["tensor_sha256"] = _array_sha256(tensors[0])
    else:
        np.save(folder / TENSORS_FILE, tensors.astype(np.float64))
    _reseal(folder, index)
    with pytest.raises(IntegrityError):
        reconcile(run_dir, plan, workload.bundle)


def test_missing_task_blocks_publication(workload):
    plan = _plan(workload)
    run_dir = _opened(workload, "short", plan)
    _attempt(workload, run_dir, plan)
    with pytest.raises(IntegrityError, match="missing results"):
        publish_manifest(run_dir, plan, workload.bundle, reconcile(run_dir, plan, workload.bundle))


def test_changed_inputs_or_configuration_are_stale(workload, monkeypatch):
    plan = _plan(workload)
    _run(workload, "clean", plan)
    with pytest.raises(IntegrityError, match="stored plan differs"):
        _run(workload, "clean", _plan(workload, EQUAL_VIEWS), resume=True)
    other_dir = workload.root / "subset"
    other = build_bundle(workload.cohort, other_dir, source_root=workload.root, camera_policy="gram",
                         views_per_scene=1)
    run_dir = workload.root / "clean"
    with pytest.raises(IntegrityError, match="stale"):
        execute_plan(other_dir, run_dir, plan, serial_dispatcher(other_dir, run_dir), resume=True)
    with pytest.raises(IntegrityError, match="stale task"):
        run_attempt(other_dir, run_dir, task_descriptor(plan, plan["tasks"][0], "x"))
    assert other["fingerprint"] != workload.bundle["fingerprint"]
    monkeypatch.setattr(plan_module, "implementation_fingerprint", lambda: "changed")
    with pytest.raises(IntegrityError, match="stale"):
        _run(workload, "clean", plan, resume=True)


def test_empty_groups_are_published_without_tensors(workload):
    plan = _plan(workload, EQUAL_VIEWS, 8)
    empty = [t for t in plan["tasks"] if not t["keys"]]
    assert len(empty) == 1
    _run(workload, "single", plan)
    tensors = PartitionedTensors(workload.root / "single")
    assert list(tensors) == workload.bundle["keys"]
    assert [p["n_keys"] for p in tensors.manifest["partitions"]].count(0) == 1


def test_existing_run_directory_requires_resume(workload):
    plan = _plan(workload)
    _run(workload, "clean", plan)
    with pytest.raises(IntegrityError, match="existing run"):
        _run(workload, "clean", plan)

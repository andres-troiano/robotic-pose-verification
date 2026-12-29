"""Single coordinator that validates attempts and publishes one manifest."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
import os
from pathlib import Path
import time
import uuid

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, CategoryPlan
from pose_verification.preprocessing.bundle import load_bundle
from pose_verification.preprocessing.plan import TENSOR_SHAPE, validate_plan
from pose_verification.preprocessing.storage import (
    IntegrityError,
    fingerprint,
    read_json,
    safe_id,
    write_json_once,
)
from pose_verification.preprocessing.worker import (
    COMPLETE_FILE,
    COMPLETE_SCHEMA,
    OUTPUT_FILES,
    THREAD_VARIABLES,
    content_digest,
    peak_rss_bytes,
    run_attempt,
    task_descriptor,
    validate_partition,
)

MANIFEST_SCHEMA = "preprocessing_manifest"
MANIFEST_VERSION = 1
PLAN_FILE = "plan.json"
MANIFEST_FILE = "manifest.json"

Dispatcher = Callable[[list[dict]], Iterable[dict]]


def open_run(run_dir: Path, plan: Mapping, *, resume: bool) -> None:
    run_dir = Path(run_dir)
    if resume:
        if not (run_dir / PLAN_FILE).is_file():
            raise IntegrityError("cannot resume a run without a stored plan")
        if read_json(run_dir / PLAN_FILE) != plan:
            raise IntegrityError("stored plan differs from the requested plan")
        return
    if run_dir.exists():
        raise IntegrityError(f"refusing to reuse existing run directory {run_dir}")
    run_dir.mkdir(parents=True)
    write_json_once(run_dir / PLAN_FILE, plan)


def _validate_attempt(attempt_dir: Path, task: Mapping, bundle: Mapping) -> tuple[dict, dict]:
    marker = read_json(attempt_dir / COMPLETE_FILE)
    if (
        marker.get("schema") != COMPLETE_SCHEMA
        or marker.get("task_id") != task["task_id"]
        or marker.get("attempt_id") != attempt_dir.name
        or set(marker.get("outputs", {})) != set(OUTPUT_FILES)
    ):
        raise IntegrityError(f"invalid completion marker in {attempt_dir.name}")
    for name in OUTPUT_FILES:
        path = attempt_dir / name
        if not path.is_file() or sha256_file(path) != marker["outputs"][name]:
            raise IntegrityError(f"corrupted {name} in attempt {attempt_dir.name}")
    index = validate_partition(attempt_dir, task, bundle)
    if marker.get("content") != content_digest(index):
        raise IntegrityError(f"content digest mismatch in {attempt_dir.name}")
    return marker, index


def reconcile(run_dir: Path, plan: Mapping, bundle: Mapping) -> dict:
    """Validate durable attempts and accept at most one result per task."""

    run_dir = Path(run_dir)
    tasks = {task["task_id"]: task for task in plan["tasks"]}
    attempts_root = run_dir / "attempts"
    accepted_root = run_dir / "accepted"
    if attempts_root.is_dir():
        unknown = {p.name for p in attempts_root.iterdir()} - set(tasks)
        if unknown:
            raise IntegrityError(f"attempts for unknown tasks: {sorted(unknown)}")
    if accepted_root.is_dir():
        unknown = {p.stem for p in accepted_root.glob("*.json")} - set(tasks)
        if unknown:
            raise IntegrityError(f"accepted results for unknown tasks: {sorted(unknown)}")

    accepted: dict[str, dict] = {}
    indexes: dict[str, dict] = {}
    incomplete, duplicates = [], []
    for task_id, task in tasks.items():
        task_dir = attempts_root / task_id
        complete: dict[str, dict] = {}
        for attempt_dir in sorted(task_dir.iterdir()) if task_dir.is_dir() else []:
            safe_id(attempt_dir.name)
            if not (attempt_dir / COMPLETE_FILE).is_file():
                incomplete.append({"task_id": task_id, "attempt_id": attempt_dir.name})
                continue
            marker, index = _validate_attempt(attempt_dir, task, bundle)
            complete[attempt_dir.name] = marker
            indexes.setdefault(task_id, index)
        record_path = accepted_root / f"{task_id}.json"
        previous = read_json(record_path) if record_path.is_file() else None
        if previous is not None:
            chosen = complete.get(previous.get("attempt_id"))
            if chosen is None or chosen != previous:
                raise IntegrityError(f"accepted result for task {task['index']} is missing or changed")
        if not complete:
            continue
        contents = {(m["content"], tuple(sorted(m["outputs"].items()))) for m in complete.values()}
        if len(contents) > 1:
            raise IntegrityError(f"conflicting results for task {task['index']}")
        record = previous or complete[min(complete)]
        if previous is None:
            write_json_once(record_path, record)
        accepted[task_id] = record
        duplicates.extend(
            {"task_id": task_id, "attempt_id": name} for name in complete if name != record["attempt_id"]
        )
    return {"accepted": accepted, "indexes": indexes, "incomplete": incomplete, "duplicates": duplicates}


def publish_manifest(run_dir: Path, plan: Mapping, bundle: Mapping, state: Mapping) -> dict:
    run_dir = Path(run_dir)
    missing = [t["index"] for t in plan["tasks"] if t["task_id"] not in state["accepted"]]
    if missing:
        raise IntegrityError(f"missing results for tasks {missing}")
    digests: dict[str, str] = {}
    covered_views: list[str] = []
    partitions = []
    for task in plan["tasks"]:
        index = state["indexes"][task["task_id"]]
        covered_views.extend(index["views"])
        for entry in index["entries"]:
            key = entry["candidate_key"]
            if key in digests:
                raise IntegrityError(f"duplicate key across partitions: {key}")
            digests[key] = entry["tensor_sha256"]
        record = state["accepted"][task["task_id"]]
        partitions.append(
            {
                "index": task["index"],
                "task_id": task["task_id"],
                "attempt_id": record["attempt_id"],
                "outputs": record["outputs"],
                "content": record["content"],
                "n_keys": len(task["keys"]),
            }
        )
    keys = list(plan["keys"])
    if set(digests) != set(keys) or len(digests) != len(keys):
        raise IntegrityError("accepted partitions do not cover exactly the expected keys")
    selected = [entry["view_key"] for entry in bundle["ledger"] if entry["selected"]]
    if sorted(covered_views) != sorted(selected):
        raise IntegrityError("accepted partitions do not cover exactly the selected views")
    body = {
        "schema": MANIFEST_SCHEMA,
        "version": MANIFEST_VERSION,
        "plan_fingerprint": plan["fingerprint"],
        "bundle_fingerprint": bundle["fingerprint"],
        "cohort_fingerprint": bundle["cohort_fingerprint"],
        "camera_policy": bundle["camera_policy"],
        "implementation_fingerprint": plan["implementation_fingerprint"],
        "preprocessing_fingerprint": plan["preprocessing_fingerprint"],
        "tensor_shape": list(TENSOR_SHAPE),
        "dtype": "float32",
        "keys": keys,
        "content_fingerprint": fingerprint([[key, digests[key]] for key in keys]),
        "partitions": partitions,
        "ledger": bundle["ledger"],
    }
    manifest = {**body, "fingerprint": fingerprint(body)}
    path = run_dir / MANIFEST_FILE
    if path.exists():
        if read_json(path) != manifest:
            raise IntegrityError("published manifest differs from the validated results")
        return manifest
    write_json_once(path, manifest)
    return manifest


def _worker_entry(bundle_dir: str, run_dir: str, descriptor: dict, fault: str | None) -> dict:
    return run_attempt(Path(bundle_dir), Path(run_dir), descriptor, fault=fault)


def serial_dispatcher(bundle_dir: Path, run_dir: Path, faults: Mapping[str, str] | None = None) -> Dispatcher:
    faults = faults or {}

    def dispatch(descriptors: list[dict]) -> Iterable[dict]:
        for descriptor in descriptors:
            yield run_attempt(bundle_dir, run_dir, descriptor, fault=faults.get(descriptor["task_id"]))

    return dispatch


def process_dispatcher(bundle_dir: Path, run_dir: Path, workers: int,
                       faults: Mapping[str, str] | None = None) -> Dispatcher:
    if workers < 1:
        raise ValueError("workers must be positive")
    faults = faults or {}

    def dispatch(descriptors: list[dict]) -> Iterable[dict]:
        for name in THREAD_VARIABLES:
            os.environ[name] = "1"
        context = multiprocessing.get_context("spawn")
        queue = iter(descriptors)
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            pending = set()

            def submit_next() -> None:
                d = next(queue, None)
                if d is not None:
                    pending.add(pool.submit(_worker_entry, str(bundle_dir), str(run_dir), d,
                                            faults.get(d["task_id"])))

            for _ in range(workers):
                submit_next()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                pending -= done
                for future in done:
                    yield future.result()
                for _ in done:
                    submit_next()

    return dispatch


def observed_concurrency(receipts: Sequence[Mapping]) -> int:
    events = []
    for receipt in receipts:
        metrics = receipt["metrics"]
        events.append((metrics["started_at"], 1))
        events.append((metrics["finished_at"], -1))
    current = peak = 0
    for _, delta in sorted(events):
        current += delta
        peak = max(peak, current)
    return peak


def execute_plan(bundle_dir: Path, run_dir: Path, plan: Mapping, dispatcher: Dispatcher, *,
                 resume: bool = False, run_id: str | None = None,
                 scope_plan: CategoryPlan = DEVELOPMENT_PLAN) -> dict:
    """Run pending tasks, validate every durable result and publish the manifest."""

    started = time.perf_counter()
    run_id = safe_id(run_id or uuid.uuid4().hex[:12])
    run_dir = Path(run_dir)
    bundle = load_bundle(bundle_dir, scope_plan=scope_plan)
    plan = validate_plan(plan, bundle)
    open_run(run_dir, plan, resume=resume)
    before = reconcile(run_dir, plan, bundle)
    if (run_dir / MANIFEST_FILE).exists() and len(before["accepted"]) != len(plan["tasks"]):
        raise IntegrityError("published manifest is missing accepted results")
    reused = [t["task_id"] for t in plan["tasks"] if t["task_id"] in before["accepted"]]
    pending = [task_descriptor(plan, t, run_id) for t in plan["tasks"] if t["task_id"] not in before["accepted"]]
    setup_s = time.perf_counter() - started

    receipts: list[dict] = []
    tick = time.perf_counter()
    log = {"run_id": run_id, "reused": reused, "dispatched": [d["task_id"] for d in pending],
           "setup_seconds": setup_s}
    try:
        if pending:
            for receipt in dispatcher(pending):
                receipts.append(receipt)
    except BaseException as exc:
        log.update(status="failed", error=f"{type(exc).__name__}: {exc}", receipts=receipts,
                   execution_seconds=time.perf_counter() - tick)
        write_json_once(run_dir / "runs" / f"{run_id}.json", log)
        raise
    log["execution_seconds"] = time.perf_counter() - tick

    tick = time.perf_counter()
    state = reconcile(run_dir, plan, bundle)
    for receipt in receipts:
        record = state["accepted"].get(receipt.get("task_id"))
        if record is None or receipt.get("content") != record["content"]:
            raise IntegrityError("worker receipt does not match a durable validated result")
    manifest = publish_manifest(run_dir, plan, bundle, state)
    log.update(
        status="complete",
        validation_seconds=time.perf_counter() - tick,
        total_seconds=time.perf_counter() - started,
        receipts=receipts,
        incomplete_attempts=state["incomplete"],
        duplicate_attempts=state["duplicates"],
        observed_concurrency=observed_concurrency(receipts),
        coordinator_peak_rss_bytes=peak_rss_bytes(),
        content_fingerprint=manifest["content_fingerprint"],
    )
    write_json_once(run_dir / "runs" / f"{run_id}.json", log)
    return log

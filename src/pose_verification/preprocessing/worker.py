"""Provider-independent worker that turns one planned task into signed tensors."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import gc
import os
from pathlib import Path
import platform
import resource
import sys
import time
import uuid

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import category_plan
from pose_verification.evaluation.evidence_cache import STATUS_SCORED, read_view_cache, restore_native_maps
from pose_verification.models.spatial_cache import _array_sha256, _maps_sha256
from pose_verification.models.spatial_maps import pooled_signed_tensor, preprocessing_fingerprint
from pose_verification.preprocessing.bundle import load_bundle, verify_view_files
from pose_verification.preprocessing.plan import TENSOR_BYTES, TENSOR_SHAPE, implementation_fingerprint
from pose_verification.preprocessing.storage import (
    IntegrityError,
    canonical_json,
    fingerprint,
    read_json,
    safe_id,
)

INDEX_SCHEMA = "preprocessing_partition_v1"
COMPLETE_SCHEMA = "preprocessing_attempt_v1"
TENSORS_FILE = "tensors.npy"
INDEX_FILE = "index.json"
COMPLETE_FILE = "COMPLETE.json"
OUTPUT_FILES = (TENSORS_FILE, INDEX_FILE)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
VALUE_SLACK = 1e-4
FAULT_PARTIAL = "partial"
FAULT_UNACKNOWLEDGED = "unacknowledged"


class InjectedFault(RuntimeError):
    """Deliberate local interruption used to exercise recovery."""


def limit_threads(environ=os.environ) -> None:
    for name in THREAD_VARIABLES:
        environ[name] = "1"


def peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(usage if sys.platform == "darwin" else usage * 1024)


def check_tensor(tensor: np.ndarray, key: str) -> None:
    if tensor.dtype != np.float32 or tensor.shape != TENSOR_SHAPE:
        raise IntegrityError(f"unexpected tensor layout for {key}")
    if not np.isfinite(tensor).all():
        raise IntegrityError(f"non-finite tensor values for {key}")
    if tensor.min() < -VALUE_SLACK or tensor.max() > 1.0 + VALUE_SLACK:
        raise IntegrityError(f"tensor values outside [0, 1] for {key}")
    occupancy = tensor.sum(axis=0)
    if occupancy.max() > 1.0 + VALUE_SLACK or occupancy.max() <= 0.0:
        raise IntegrityError(f"implausible tensor occupancy for {key}")


def write_tensor_header(handle, n_keys: int) -> None:
    np.lib.format.write_array_header_1_0(
        handle,
        {"descr": "<f4", "fortran_order": False, "shape": (n_keys, *TENSOR_SHAPE)},
    )


def tensor_offset(handle, n_keys: int) -> int:
    handle.seek(0)
    try:
        version = np.lib.format.read_magic(handle)
        if version != (1, 0):
            raise IntegrityError("unexpected tensor file version")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
    except (ValueError, EOFError) as exc:
        raise IntegrityError("unreadable tensor file header") from exc
    if tuple(shape) != (n_keys, *TENSOR_SHAPE) or fortran or dtype != np.dtype("<f4"):
        raise IntegrityError("tensor file shape or dtype does not match the partition")
    offset = handle.tell()
    handle.seek(0, os.SEEK_END)
    if handle.tell() != offset + n_keys * TENSOR_BYTES:
        raise IntegrityError("tensor file length does not match the partition")
    return offset


def read_tensor(handle, offset: int, position: int) -> np.ndarray:
    handle.seek(offset + position * TENSOR_BYTES)
    payload = handle.read(TENSOR_BYTES)
    if len(payload) != TENSOR_BYTES:
        raise IntegrityError("truncated tensor file")
    return np.frombuffer(payload, dtype="<f4").reshape(TENSOR_SHAPE).copy()


def iter_tensors(path: Path, n_keys: int) -> Iterator[np.ndarray]:
    with Path(path).open("rb") as handle:
        offset = tensor_offset(handle, n_keys)
        for position in range(n_keys):
            yield read_tensor(handle, offset, position)


def _write_attempt_file(path: Path, payload: object) -> None:
    tmp = path.with_name(path.name + ".part")
    with tmp.open("xb") as handle:
        handle.write(canonical_json(payload) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def validate_partition(attempt_dir: Path, task: Mapping, bundle: Mapping) -> dict:
    """Check one partition's files, keys and every tensor against its task."""

    attempt_dir = Path(attempt_dir)
    index = read_json(attempt_dir / INDEX_FILE)
    keys = list(task["keys"])
    if index.get("schema") != INDEX_SCHEMA or index.get("task_id") != task["task_id"]:
        raise IntegrityError("partition index belongs to another task")
    if index.get("identity") != task["identity"] or index.get("views") != task["views"]:
        raise IntegrityError("partition identity does not match its task")
    entries = index.get("entries", [])
    if [entry.get("candidate_key") for entry in entries] != keys:
        raise IntegrityError("partition keys do not match the planned keys")
    if index.get("shape") != [len(keys), *TENSOR_SHAPE] or index.get("dtype") != "float32":
        raise IntegrityError("partition index layout is invalid")
    expected = {
        c["candidate_key"]: (view["view_key"], c["native_sha256"])
        for view in bundle["views"]
        for c in view["candidates"]
    }
    tensors = attempt_dir / TENSORS_FILE
    if not tensors.is_file():
        raise IntegrityError("missing partition tensors")
    for entry, tensor in zip(entries, iter_tensors(tensors, len(keys)), strict=True):
        key = entry["candidate_key"]
        if (entry.get("view_key"), entry.get("native_sha256")) != expected[key]:
            raise IntegrityError(f"partition source identity mismatch for {key}")
        check_tensor(tensor, key)
        if _array_sha256(tensor) != entry.get("tensor_sha256"):
            raise IntegrityError(f"partition tensor hash mismatch for {key}")
    return index


def content_digest(index: Mapping) -> str:
    return fingerprint([[e["candidate_key"], e["tensor_sha256"]] for e in index["entries"]])


def task_descriptor(plan: Mapping, task: Mapping, run_id: str) -> dict:
    return {"plan_fingerprint": plan["fingerprint"], "task_id": task["task_id"], "run_id": run_id}


def find_task(plan: Mapping, descriptor: Mapping) -> dict:
    if plan.get("fingerprint") != descriptor.get("plan_fingerprint"):
        raise IntegrityError("task descriptor names another plan")
    for task in plan["tasks"]:
        if task["task_id"] == descriptor.get("task_id"):
            return task
    raise IntegrityError("task descriptor names an unknown task")


def _check_task(task: Mapping, bundle: Mapping) -> None:
    identity = task["identity"]
    expected = {
        "input": bundle["fingerprint"],
        "views": task["views"],
        "keys": fingerprint(task["keys"]),
        "implementation": implementation_fingerprint(),
        "preprocessing": preprocessing_fingerprint(),
    }
    if identity != expected or task["task_id"] != fingerprint(expected):
        raise IntegrityError("stale task: inputs, implementation or preprocessing changed")


def run_attempt(bundle_dir: Path, run_dir: Path, descriptor: Mapping, *, fault: str | None = None) -> dict:
    """Execute one task into a fresh attempt directory and return a small receipt."""

    started_wall = time.time()
    started = time.perf_counter()
    bundle_dir, run_dir = Path(bundle_dir), Path(run_dir)
    plan = read_json(run_dir / "plan.json")
    task = find_task(plan, descriptor)
    # The coordinator checked this stored plan against the scope its caller asked for.
    scope_plan = category_plan(plan.get("scope", "development"))
    bundle = load_bundle(bundle_dir, verify_files=False, scope_plan=scope_plan)
    _check_task(task, bundle)
    attempt_id = safe_id(f"{safe_id(descriptor['run_id'])}-{uuid.uuid4().hex}")
    attempt_dir = run_dir / "attempts" / task["task_id"] / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=False)

    evidence = {view["view_key"]: view for view in bundle["views"]}
    ledger = {entry["view_key"]: entry for entry in bundle["ledger"]}
    keys = list(task["keys"])
    entries: list[dict] = []
    read_s = compute_s = write_s = 0.0
    bytes_read = 0
    stop_after = max(1, len(keys) // 2) if fault == FAULT_PARTIAL else None
    with (attempt_dir / TENSORS_FILE).open("xb") as handle:
        write_tensor_header(handle, len(keys))
        for view_key in task["views"]:
            view = evidence.get(view_key)
            if view is None:
                if ledger.get(view_key, {}).get("n_eligible") != 0:
                    raise IntegrityError(f"missing evidence for {view_key}")
                continue
            tick = time.perf_counter()
            path = verify_view_files(bundle_dir, view)
            bytes_read += path.stat().st_size + path.with_suffix(".json").stat().st_size
            maps = read_view_cache(path)
            read_s += time.perf_counter() - tick
            if [m.candidate_key for m in maps] != [c["candidate_key"] for c in view["candidates"]]:
                raise IntegrityError(f"evidence keys differ from the bundle for {view_key}")
            for item, record in zip(maps, view["candidates"], strict=True):
                key = item.candidate_key
                if (
                    item.status != STATUS_SCORED
                    or item.crop is None
                    or list(item.crop.shape) != record["crop_shape"]
                    or [item.origin_row, item.origin_col] != record["origin"]
                    or [item.native_height, item.native_width] != view["native_shape"]
                ):
                    raise IntegrityError(f"evidence layout mismatch for {key}")
                tick = time.perf_counter()
                native = restore_native_maps(item)
                native_sha = _maps_sha256(native)
                if native_sha != record["native_sha256"]:
                    raise IntegrityError(f"native evidence checksum mismatch for {key}")
                try:
                    tensor = pooled_signed_tensor(native)
                except ValueError as exc:
                    raise IntegrityError(f"preprocessing rejected {key}: {exc}") from exc
                check_tensor(tensor, key)
                tensor_sha = _array_sha256(tensor)
                compute_s += time.perf_counter() - tick
                tick = time.perf_counter()
                handle.write(np.ascontiguousarray(tensor, dtype="<f4").tobytes())
                write_s += time.perf_counter() - tick
                entries.append(
                    {
                        "candidate_key": key,
                        "view_key": view_key,
                        "native_sha256": native_sha,
                        "tensor_sha256": tensor_sha,
                    }
                )
                del native, tensor
                if stop_after is not None and len(entries) >= stop_after:
                    handle.flush()
                    raise InjectedFault(f"interrupted {task['index']} after {len(entries)} tensors")
            del maps
        tick = time.perf_counter()
        handle.flush()
        os.fsync(handle.fileno())
        index = {
            "schema": INDEX_SCHEMA,
            "task_id": task["task_id"],
            "identity": task["identity"],
            "views": task["views"],
            "shape": [len(keys), *TENSOR_SHAPE],
            "dtype": "float32",
            "entries": entries,
        }
        _write_attempt_file(attempt_dir / INDEX_FILE, index)
        write_s += time.perf_counter() - tick

    tick = time.perf_counter()
    validate_partition(attempt_dir, task, bundle)
    outputs = {name: sha256_file(attempt_dir / name) for name in OUTPUT_FILES}
    validate_s = time.perf_counter() - tick
    marker = {
        "schema": COMPLETE_SCHEMA,
        "task_id": task["task_id"],
        "attempt_id": attempt_id,
        "outputs": outputs,
        "content": content_digest(index),
    }
    _write_attempt_file(attempt_dir / COMPLETE_FILE, marker)
    gc.collect()
    if fault == FAULT_UNACKNOWLEDGED:
        raise InjectedFault(f"lost acknowledgment for {task['index']}")
    return {
        "status": "complete",
        "task_id": task["task_id"],
        "attempt_id": attempt_id,
        "content": marker["content"],
        "metrics": {
            "n_keys": len(keys),
            "bytes_read": bytes_read,
            "bytes_written": sum((attempt_dir / n).stat().st_size for n in (*OUTPUT_FILES, COMPLETE_FILE)),
            "read_seconds": read_s,
            "compute_seconds": compute_s,
            "write_seconds": write_s,
            "validate_seconds": validate_s,
            "total_seconds": time.perf_counter() - started,
            "started_at": started_wall,
            "finished_at": time.time(),
            "peak_rss_bytes": peak_rss_bytes(),
            "worker": f"{platform.node()}:{os.getpid()}",
            "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES},
        },
    }

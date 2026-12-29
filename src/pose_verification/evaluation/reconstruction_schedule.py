"""Bounded reconstruction scheduling with reuse and graceful stops."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
import multiprocessing
from pathlib import Path
import time

from pose_verification.datasets.robi_inventory import ViewSpec
from pose_verification.evaluation.feature_worker import init_worker, process_view, view_task
from pose_verification.evaluation.renderer_dispatch import RendererSelection
from pose_verification.evaluation.run_telemetry import RunTelemetry


StopCheck = Callable[[], str | None]


def reconstruct_views(
    *,
    root: Path,
    shards_dir: Path,
    views: Sequence[ViewSpec],
    meshes,
    intrinsics,
    library_path: str | None,
    observer_dir: str | None,
    provenance: dict[str, object] | None,
    workers: int,
    resume: bool,
    max_new_views: int | None,
    time_budget_seconds: float | None,
    telemetry: RunTelemetry,
    log: Callable[[str], None],
    progress_every: int,
    stop_check: StopCheck | None = None,
    renderer: RendererSelection | None = None,
) -> dict[str, object]:
    pending = deque(views)
    receipts_by_key: dict[str, dict] = {}
    submitted_keys: list[str] = []
    new_processed = 0
    stop_reason = None
    started = time.perf_counter()
    budget_started = started
    max_in_flight = 0

    def limit_reason() -> str | None:
        if stop_check is not None:
            requested = stop_check()
            if requested:
                return requested
        if max_new_views is not None and new_processed >= max_new_views:
            return "max_new_views"
        if (
            time_budget_seconds is not None
            and (time.perf_counter() - budget_started) >= time_budget_seconds
        ):
            return "time_budget"
        return None

    def note_receipt(receipt: dict, active: int) -> None:
        nonlocal new_processed
        receipts_by_key[str(receipt["view_key"])] = receipt
        if not receipt.get("reused"):
            new_processed += 1
        telemetry.active_tasks = active
        telemetry.record_receipt(receipt, active_tasks=active)
        completed = len(receipts_by_key)
        if completed == 1 or completed % max(progress_every, 1) == 0 or not pending:
            log(
                (
                    f"reconstruct {completed}/{len(views)} views "
                    f"new={new_processed} reused={telemetry.reused} "
                    f"proposals={telemetry.proposals} failures={telemetry.failures} "
                    f"elapsed_s={time.perf_counter() - telemetry.started:.1f} "
                    f"last={receipt['view_key']}"
                )
            )

    if workers == 1:
        init_worker(meshes, intrinsics, library_path, observer_dir, provenance, renderer)
        while pending:
            reason = limit_reason()
            if reason is not None:
                stop_reason = reason
                break
            view = pending.popleft()
            submitted_keys.append(view.view_key)
            max_in_flight = max(max_in_flight, 1)
            receipt = process_view(
                view_task(root=root, shards_dir=shards_dir, view=view, resume=resume)
            )
            note_receipt(receipt, active=0)
        telemetry.max_in_flight = max_in_flight
    else:
        context = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=init_worker,
            initargs=(meshes, intrinsics, library_path, observer_dir, provenance, renderer),
        )
        in_flight: dict[Future, str] = {}
        try:
            while pending or in_flight:
                while pending and len(in_flight) < workers and stop_reason is None:
                    reason = limit_reason()
                    if reason is not None:
                        stop_reason = reason
                        break
                    view = pending.popleft()
                    task = view_task(
                        root=root, shards_dir=shards_dir, view=view, resume=resume
                    )
                    future = pool.submit(process_view, task)
                    in_flight[future] = view.view_key
                    submitted_keys.append(view.view_key)
                    max_in_flight = max(max_in_flight, len(in_flight))
                    telemetry.active_tasks = len(in_flight)
                    telemetry.max_in_flight = max_in_flight
                if not in_flight:
                    break
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    in_flight.pop(future)
                    receipt = future.result()
                    note_receipt(receipt, active=len(in_flight))
        finally:
            pool.shutdown(wait=True, cancel_futures=False)
            telemetry.active_tasks = 0
            telemetry.max_in_flight = max_in_flight

    elapsed = time.perf_counter() - started
    overrun = 0.0
    if time_budget_seconds is not None and elapsed > time_budget_seconds:
        overrun = elapsed - time_budget_seconds
    ordered = [receipts_by_key[view.view_key] for view in views if view.view_key in receipts_by_key]
    remaining = [view.view_key for view in views if view.view_key not in receipts_by_key]
    complete = not remaining
    return {
        "receipts": ordered,
        "receipts_by_key": receipts_by_key,
        "remaining_view_keys": remaining,
        "submitted_view_keys": submitted_keys,
        "new_views": new_processed,
        "reused_views": sum(1 for item in ordered if item.get("reused")),
        "stop_reason": None if complete else stop_reason or "incomplete",
        "reconstruction_complete": complete,
        "elapsed_s": elapsed,
        "time_budget_seconds": time_budget_seconds,
        "time_budget_overrun_s": overrun,
        "max_in_flight": max_in_flight,
        "max_submitted_ahead": max_in_flight,
    }

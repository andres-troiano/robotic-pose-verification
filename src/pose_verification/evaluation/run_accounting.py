"""Work recorded across the invocations of a resumed run.

An invocation that reuses earlier results measures only its own time. These
helpers carry earlier view timings forward once per actual pass and report
what was never recorded instead of counting it as zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

WORK_FIELDS = {
    "reference_processing_s": "render_s",
    "comparison_s": "candidate_s",
    "view_elapsed_s": "elapsed_s",
}


def load_receipts(path: Path) -> list[dict]:
    """Read earlier receipts. An unreadable file counts as unrecorded work."""

    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def carry_recorded_work(receipts: Sequence[Mapping], previous: Sequence[Mapping]) -> list[dict]:
    """Attach cumulative view work and keep earlier receipts for views not reached this time."""

    earlier = {receipt["view_key"]: receipt for receipt in previous}
    merged = []
    for receipt in receipts:
        prior = earlier.pop(receipt["view_key"], None)
        if receipt.get("reused"):
            work = _recorded_work(prior)
        elif prior is None:
            work = _recorded_work(receipt)
        else:
            work = _add(_recorded_work(prior), _recorded_work(receipt))
        merged.append({**receipt, "recorded_work": work})
    merged.extend(
        {**receipt, "recorded_work": _recorded_work(receipt), "reached_in_last_invocation": False}
        for receipt in earlier.values()
    )
    return merged


def reconstruction_work(receipts: Sequence[Mapping], telemetry_path: Path) -> dict[str, object]:
    """Sum recorded view work and flag views or invocations that left no timing."""

    started = stopped = 0
    with Path(telemetry_path).open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line).get("event")
            started += event == "start"
            stopped += event == "reconstruction_stop"
    works = [receipt["recorded_work"] for receipt in receipts]
    unrecorded_views = sum(not work["complete"] for work in works)
    unrecorded_invocations = started - stopped
    return {
        **{field: sum(work[field] for work in works) for field in WORK_FIELDS},
        "views": len(works),
        "view_passes_recorded": sum(work["passes"] for work in works),
        "views_with_unrecorded_work": unrecorded_views,
        "invocations_started": started,
        "invocations_without_receipts": unrecorded_invocations,
        "complete": unrecorded_views == 0 and unrecorded_invocations == 0,
    }


def pooling_work(run_dir: Path, n_tasks: int) -> dict[str, object]:
    """Sum coordinator run logs and count repeated attempts from the durable attempt folders."""

    logs = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(run_dir) / "runs").glob("*.json"))
    ]
    attempts = [path for path in (Path(run_dir) / "attempts").glob("*/*") if path.is_dir()]
    logged = {log["run_id"] for log in logs}
    unlogged = {path.name.rsplit("-", 1)[0] for path in attempts} - logged
    return {
        "execution_s": sum(log["execution_seconds"] for log in logs),
        "tasks": n_tasks,
        "attempts": len(attempts),
        "repeated_attempts": len(attempts) - len({path.parent.name for path in attempts}),
        "incomplete_attempts": sum(not (path / "COMPLETE.json").is_file() for path in attempts),
        "runs_logged": len(logs),
        "runs_failed": sum(log["status"] == "failed" for log in logs),
        "runs_without_log": len(unlogged),
        "complete": not unlogged,
    }


def _recorded_work(receipt: Mapping | None) -> dict[str, object]:
    if receipt is not None and "recorded_work" in receipt:
        return dict(receipt["recorded_work"])
    if receipt is None or receipt.get("reused"):
        return {**dict.fromkeys(WORK_FIELDS, 0.0), "passes": 0, "complete": False}
    return {
        **{field: float(receipt[source]) for field, source in WORK_FIELDS.items()},
        "passes": 1,
        "complete": True,
    }


def _add(left: Mapping, right: Mapping) -> dict[str, object]:
    return {
        **{field: left[field] + right[field] for field in (*WORK_FIELDS, "passes")},
        "complete": left["complete"] and right["complete"],
    }

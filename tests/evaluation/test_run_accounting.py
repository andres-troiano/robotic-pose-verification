from __future__ import annotations

import json
from pathlib import Path

from pose_verification.evaluation.run_accounting import (
    carry_recorded_work,
    load_receipts,
    reconstruction_work,
)


def _new(view: str, seconds: float) -> dict[str, object]:
    return {"view_key": view, "reused": False, "render_s": seconds, "candidate_s": 1.0, "elapsed_s": seconds + 1.0}


def _reused(view: str) -> dict[str, object]:
    return {"view_key": view, "reused": True, "elapsed_s": 0.01}


def _telemetry(path: Path, *events: str) -> Path:
    path.write_text("".join(json.dumps({"event": event}) + "\n" for event in events), encoding="utf-8")
    return path


def test_two_invocations_count_each_view_once(tmp_path: Path) -> None:
    first = carry_recorded_work([_new("a", 2.0)], [])
    second = carry_recorded_work([_reused("a"), _new("b", 3.0)], first)
    third = carry_recorded_work([_reused("a"), _reused("b")], second)
    stops = ["start", "view", "reconstruction_stop"]
    for receipts, runs in ((second, 2), (third, 3)):
        work = reconstruction_work(receipts, _telemetry(tmp_path / "t.jsonl", *stops * runs))
        assert work["reference_processing_s"] == 5.0
        assert work["comparison_s"] == 2.0
        assert work["view_elapsed_s"] == 7.0
        assert work["view_passes_recorded"] == 2
        assert work["complete"] is True


def test_unrecorded_views_and_lost_invocations_are_reported(tmp_path: Path) -> None:
    receipts = carry_recorded_work([_reused("a"), _new("b", 3.0)], [_reused("a")])
    log = _telemetry(tmp_path / "t.jsonl", "start", "view", "start", "view", "reconstruction_stop")
    work = reconstruction_work(receipts, log)
    assert work["reference_processing_s"] == 3.0
    assert work["views_with_unrecorded_work"] == 1
    assert work["invocations_without_receipts"] == 1
    assert work["complete"] is False


def test_repeated_views_add_up_and_unreached_views_are_kept() -> None:
    first = carry_recorded_work([_new("a", 2.0), _new("b", 3.0)], [])
    second = carry_recorded_work([_new("a", 4.0)], first)
    assert second[0]["recorded_work"]["reference_processing_s"] == 6.0
    assert second[0]["recorded_work"]["passes"] == 2
    assert second[1]["view_key"] == "b" and second[1]["reached_in_last_invocation"] is False
    assert second[1]["recorded_work"]["reference_processing_s"] == 3.0


def test_unreadable_receipts_become_unrecorded_work(tmp_path: Path) -> None:
    (tmp_path / "receipts.json").write_text("[{", encoding="utf-8")
    receipts = carry_recorded_work([_reused("a")], load_receipts(tmp_path / "receipts.json"))
    assert receipts[0]["recorded_work"]["complete"] is False

from pathlib import Path

from pose_verification.evaluation.shards import (
    shard_is_complete,
    shard_is_excluded,
    write_completion_marker,
    write_exclusion_marker,
)


def _write_outputs(shard: Path) -> None:
    shard.mkdir(parents=True, exist_ok=True)
    for name in (
        "candidates.csv",
        "references.csv",
        "decisions.json",
        "manifest.json",
        "evidence.npz",
        "evidence.json",
    ):
        (shard / name).write_text(name, encoding="utf-8")


def test_resume_accepts_only_verified_complete_shards(tmp_path: Path) -> None:
    shard = tmp_path / "view"
    _write_outputs(shard)
    inputs = {"depth": "abc"}
    write_completion_marker(
        shard,
        view_key="tube_fitting|1|Ensenso|PPF|10",
        ppf_policy="oriented",
        diagnostics="lean",
        inputs=inputs,
    )
    assert shard_is_complete(
        shard,
        view_key="tube_fitting|1|Ensenso|PPF|10",
        ppf_policy="oriented",
        diagnostics="lean",
        inputs=inputs,
    )
    (shard / "candidates.csv").write_text("changed", encoding="utf-8")
    assert (
        shard_is_complete(
            shard,
            view_key="tube_fitting|1|Ensenso|PPF|10",
            ppf_policy="oriented",
            diagnostics="lean",
            inputs=inputs,
        )
        is False
    )


def test_historical_shards_default_to_the_strict_camera_policy(tmp_path: Path) -> None:
    shard = tmp_path / "historical"
    _write_outputs(shard)
    inputs = {"depth": "abc"}
    write_completion_marker(
        shard,
        view_key="tube_fitting|1|Ensenso|PPF|10",
        ppf_policy="oriented",
        diagnostics="lean",
        inputs=inputs,
    )
    payload = (shard / "COMPLETE.json").read_text(encoding="utf-8")
    (shard / "COMPLETE.json").write_text(
        payload.replace(',\n  "camera_policy": "strict"', ""),
        encoding="utf-8",
    )
    assert shard_is_complete(
        shard,
        view_key="tube_fitting|1|Ensenso|PPF|10",
        ppf_policy="oriented",
        diagnostics="lean",
        inputs=inputs,
    )
    assert (
        shard_is_complete(
            shard,
            view_key="tube_fitting|1|Ensenso|PPF|10",
            ppf_policy="oriented",
            diagnostics="lean",
            inputs=inputs,
            camera_policy="gram",
        )
        is False
    )


def test_resume_skips_only_verified_shards(tmp_path: Path) -> None:
    finished = tmp_path / "finished"
    interrupted = tmp_path / "interrupted"
    _write_outputs(finished)
    interrupted.mkdir()
    (interrupted / "candidates.csv").write_text("partial", encoding="utf-8")
    inputs = {"depth": "abc"}
    write_completion_marker(
        finished,
        view_key="finished",
        ppf_policy="oriented",
        diagnostics="lean",
        inputs=inputs,
    )
    skipped = []
    recomputed = []
    for name, shard in (("finished", finished), ("interrupted", interrupted)):
        if shard_is_complete(
            shard,
            view_key=name,
            ppf_policy="oriented",
            diagnostics="lean",
            inputs=inputs,
        ):
            skipped.append(name)
        else:
            recomputed.append(name)
    assert skipped == ["finished"]
    assert recomputed == ["interrupted"]


def test_camera_exclusion_is_resumable_and_not_a_scored_shard(tmp_path: Path) -> None:
    shard = tmp_path / "excluded"
    inputs = {"depth_meta": "abc"}
    write_exclusion_marker(
        shard,
        view_key="tube_fitting|1|Ensenso|PPF|33",
        reason="invalid_camera",
        details={"reasons": ["determinant"]},
        inputs=inputs,
    )
    assert shard_is_excluded(
        shard, view_key="tube_fitting|1|Ensenso|PPF|33", inputs=inputs
    )
    assert (
        shard_is_complete(
            shard,
            view_key="tube_fitting|1|Ensenso|PPF|33",
            ppf_policy="oriented",
            diagnostics="lean",
            inputs=inputs,
        )
        is False
    )


def test_incomplete_directory_is_not_a_finished_shard(tmp_path: Path) -> None:
    shard = tmp_path / "partial"
    shard.mkdir()
    (shard / "candidates.csv").write_text("x", encoding="utf-8")
    assert (
        shard_is_complete(
            shard,
            view_key="v",
            ppf_policy="oriented",
            diagnostics="lean",
            inputs={},
        )
        is False
    )

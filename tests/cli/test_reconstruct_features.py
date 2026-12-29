from __future__ import annotations

import json
from pathlib import Path

import pytest

from pose_verification.cli.reconstruct_features import main
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.run_guard import verify_locked_identities
from pose_verification.rendering.depth import render_depth
from pose_verification.rendering.observer import default_renderer_is_python

from feature_fixtures import write_development_fixture
from issued_lock_location import issued_lock


SPEC = "src/pose_verification/protocol/transfer_specification.json"
LOCK = str(issued_lock(Path(".")))
ISSUED = "src/pose_verification/protocol/issued_lock.json"
DESIGN = "internal/project_design.md"

pytestmark = pytest.mark.usefixtures("stand_in_identities")


def _cli(root: Path, output: Path, *extra: str) -> int:
    return main(
        [
            "--scope",
            "synthetic",
            "--root",
            str(root),
            "--output-dir",
            str(output),
            "--specification",
            SPEC,
            "--lock",
            LOCK,
            "--skip-candidate",
            "--reconstruction-only",
            *extra,
        ]
    )


def _views() -> list[dict[str, object]]:
    return [
        {"category": "tube_fitting", "scene": 1, "view": 1},
        {"category": "tube_fitting", "scene": 1, "view": 2, "empty": True},
        {"category": "tube_fitting", "scene": 1, "view": 3, "excluded": True},
        {"category": "zigzag", "scene": 1, "view": 1},
    ]


def test_cli_rejects_transfer_scope_before_scene_access(tmp_path: Path) -> None:
    code = main(
        [
            "--scope",
            "transfer",
            "--root",
            str(tmp_path / "missing-root"),
            "--output-dir",
            str(tmp_path / "out"),
            "--specification",
            SPEC,
            "--lock",
            LOCK,
        ]
    )
    assert code == 1
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(
    not all(Path(name).is_file() for name in (LOCK, DESIGN, ISSUED)),
    reason="the version is not issued, or its unpublished design and lock are absent",
)
def test_locked_identities_match_when_available() -> None:
    record = verify_locked_identities(
        workspace=Path("."),
        specification_path=Path(SPEC),
        lock_path=Path(LOCK),
        design_path=Path(DESIGN),
    )
    assert record["locked_sources_match"] is True
    assert record["unlisted_sources"] == []


def test_default_renderer_stays_python() -> None:
    assert default_renderer_is_python()
    assert render_depth.__module__ == "pose_verification.rendering.depth"


def test_bounded_run_resumes_and_does_not_assemble_early(tmp_path: Path) -> None:
    root = tmp_path / "root"
    keys = write_development_fixture(root, _views())
    output = tmp_path / "out"
    assert _cli(root, output, "--max-new-views", "2", "--workers", "1") == 0
    status = json.loads((output / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "partial"
    assert status["new_views"] == 2
    assert status["assembled"] is False
    assert not (output / "cohort").exists()
    complete = list((output / "shards").rglob("COMPLETE.json"))
    excluded = list((output / "shards").rglob("EXCLUDED.json"))
    assert len(complete) + len(excluded) == 2

    assert _cli(root, output, "--resume", "--max-new-views", "2", "--workers", "2") == 0
    status = json.loads((output / "run_status.json").read_text(encoding="utf-8"))
    assert status["reconstruction_complete"] is True
    assert status["reused_views"] == 2
    assert status["new_views"] == 2
    assert not (output / "cohort").exists()

    assemble = main(
        [
            "--scope",
            "synthetic",
            "--root",
            str(root),
            "--output-dir",
            str(output),
            "--specification",
            SPEC,
            "--lock",
            LOCK,
            "--skip-candidate",
            "--resume",
            "--workers",
            "1",
        ]
    )
    assert assemble == 0
    cohort = json.loads((output / "cohort" / "cohort_manifest.json").read_text(encoding="utf-8"))
    admitted = cohort["admitted_view_keys"]
    excluded_keys = cohort["excluded_view_keys"]
    assert excluded_keys == [keys[2]]
    assert admitted == [keys[0], keys[1], keys[3]]
    rows = read_csv(output / "cohort" / "candidates.csv")
    assert [row["view_key"] for row in rows] == [keys[0], keys[3]]
    views = read_csv(output / "cohort" / "views.csv")
    assert [row["view_key"] for row in views] == [keys[0], keys[1], keys[3]]
    assert (output / "shards" / "tube_fitting" / "scene_1" / "view_2" / "candidates.csv").is_file()
    empty_rows = read_csv(output / "shards" / "tube_fitting" / "scene_1" / "view_2" / "candidates.csv")
    assert empty_rows == []


def test_incremental_and_uninterrupted_outputs_match(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_development_fixture(root, _views())
    full = tmp_path / "full"
    partial = tmp_path / "partial"
    assert _cli(root, full, "--workers", "1") == 0
    assert _cli(root, partial, "--workers", "1", "--max-new-views", "1") == 0
    assert _cli(root, partial, "--resume", "--workers", "2", "--max-new-views", "3") == 0
    for relative in (
        "tube_fitting/scene_1/view_1/candidates.csv",
        "tube_fitting/scene_1/view_2/candidates.csv",
        "zigzag/scene_1/view_1/candidates.csv",
    ):
        assert (full / "shards" / relative).read_text(encoding="utf-8") == (
            partial / "shards" / relative
        ).read_text(encoding="utf-8")
    assert (full / "shards" / "tube_fitting" / "scene_1" / "view_3" / "EXCLUDED.json").is_file()
    assert (partial / "shards" / "tube_fitting" / "scene_1" / "view_3" / "EXCLUDED.json").is_file()


def test_incompatible_scientific_identity_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_development_fixture(root, _views()[:1])
    output = tmp_path / "out"
    assert _cli(root, output, "--workers", "1") == 0
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scientific = manifest["identity"]["scientific"]
    first = next(iter(scientific))
    scientific[first] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert _cli(root, output, "--resume", "--workers", "1") == 1


def test_incompatible_candidate_identity_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_development_fixture(root, _views()[:1])
    output = tmp_path / "out"
    assert _cli(root, output, "--workers", "1") == 0
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["identity"]["candidate"]["library_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert _cli(root, output, "--resume", "--workers", "1") == 1


def test_telemetry_records_partial_and_category_rates(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_development_fixture(root, _views())
    output = tmp_path / "out"
    assert _cli(root, output, "--max-new-views", "1", "--workers", "1") == 0
    latest = json.loads((output / "telemetry_latest.json").read_text(encoding="utf-8"))
    assert latest["new_views"] == 1
    assert "tube_fitting" in latest["rates_by_category"]
    assert latest["measurement_kinds"]["coordinator_lifetime_peak_rss_bytes"] == "process_lifetime_peak"
    assert (output / "telemetry.jsonl").is_file()
    assert latest["max_in_flight"] <= 1

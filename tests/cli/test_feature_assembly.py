"""Assembly after resumed reconstruction, through the real command and serial coordinator."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from pose_verification.cli import reconstruct_features
from pose_verification.datasets.inference_view import listed_feature_inventory
from pose_verification.evaluation.cache_consume import consume_development_cache
from pose_verification.evaluation.development import read_csv, write_csv
from pose_verification.evaluation.label_store import read_label_rows
from pose_verification.evaluation.reconcile_features import compare_native_maps
from pose_verification.preprocessing.coordinator import serial_dispatcher
from pose_verification.preprocessing.storage import IntegrityError
from pose_verification.preprocessing.worker import FAULT_PARTIAL, FAULT_UNACKNOWLEDGED

from feature_fixtures import (
    every_scene_views,
    install_stand_in_build,
    install_stand_in_renderer,
    locked_identity_record,
    recorded_opens,
    write_development_fixture,
)

pytestmark = pytest.mark.usefixtures("stand_in_identities")


BUILD: dict[str, Path] = {}


@pytest.fixture(scope="module", autouse=True)
def development_build(tmp_path_factory):
    """Development scope always uses the compiled path, here with a stand-in native call."""

    with pytest.MonkeyPatch.context() as patch:
        folder = tmp_path_factory.mktemp("build")
        BUILD.update(install_stand_in_build(folder, patch, attested_by="synthetic operator"))
        install_stand_in_renderer(patch)
        yield
        BUILD.clear()


def _assemble(root: Path, output: Path, *extra: str) -> int:
    return reconstruct_features.main(
        [
            "--scope", "development",
            "--root", str(root),
            "--output-dir", str(output),
            "--specification", "unused",
            "--lock", "unused",
            "--workers", "1",
            "--library", str(BUILD["library"]),
            "--build-record", str(BUILD["build_record"]),
            "--local-record", str(BUILD["local_record"]),
            *extra,
        ]
    )


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, development_build):
    """A small tree covering all scenes, one uninterrupted run and one stopped after reconstruction."""

    base = tmp_path_factory.mktemp("assembly")
    root = base / "root"
    write_development_fixture(root, every_scene_views())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reconstruct_features, "verify_locked_identities", locked_identity_record)
        _assemble(root, base / "clean")
        assert _assemble(root, base / "stopped", "--reconstruction-only") == 0
    return base


@pytest.fixture
def stopped(runs, tmp_path):
    return Path(shutil.copytree(runs / "stopped", tmp_path / "run"))


def _same_cache(left: Path, right: Path) -> bool:
    first, second = (_json(path / "signed_cache" / "index.json") for path in (left, right))
    arrays = [np.load(path / "signed_cache" / "signed_tensors.npy") for path in (left, right)]
    return first["keys"] == second["keys"] and arrays[0].tobytes() == arrays[1].tobytes()


def test_first_pooling_starts_fresh_when_the_parent_run_is_resumed(runs, stopped, capsys) -> None:
    assert not (stopped / "preprocess_run").exists()
    _assemble(runs / "root", stopped, "--resume")
    assert "cannot resume" not in capsys.readouterr().err
    assert (stopped / "preprocess_run" / "plan.json").is_file()
    assert _same_cache(stopped, runs / "clean")


def test_cache_follows_the_canonical_inventory_and_leaves_out_invalid_proposals(runs) -> None:
    keys = _json(runs / "clean" / "signed_cache" / "index.json")["keys"]
    inventory = [v.view_key for v in listed_feature_inventory(runs / "root", scope="development")]
    positions = [(inventory.index(key.rsplit("|", 1)[0]), int(key.rsplit("|", 1)[1])) for key in keys]
    assert positions == sorted(positions) and len(keys) == 37
    assert "zigzag|2|Ensenso|PPF|10|0" not in keys
    assert {"zigzag|2|Ensenso|PPF|10|1", "zigzag|2|Ensenso|PPF|10|2"} <= set(keys)


def test_second_resume_reuses_every_completed_task(runs, stopped) -> None:
    _assemble(runs / "root", stopped, "--resume")
    before = _contents(stopped / "preprocess_run" / "attempts")
    tensors = (stopped / "signed_cache" / "signed_tensors.npy").stat().st_mtime_ns
    _assemble(runs / "root", stopped, "--resume")
    assert _contents(stopped / "preprocess_run" / "attempts") == before
    assert (stopped / "signed_cache" / "signed_tensors.npy").stat().st_mtime_ns == tensors
    resources = _json(stopped / "resources.json")
    assert resources["invocation"]["pooling_tasks_run"] == 0
    assert resources["invocation"]["pooling_tasks_reused"] == len(before) // 3


@pytest.mark.parametrize("fault", [FAULT_PARTIAL, FAULT_UNACKNOWLEDGED])
def test_interrupted_pooling_continues_from_completed_tasks(runs, stopped, monkeypatch, fault) -> None:
    _interrupt_pooling(runs, stopped, monkeypatch, fault)
    assert not (stopped / "signed_cache").exists()
    _assemble(runs / "root", stopped, "--resume")
    assert _same_cache(stopped, runs / "clean")
    resources = _json(stopped / "resources.json")
    pooling = resources["recorded_run"]["pooling"]
    partial = fault == FAULT_PARTIAL
    assert resources["invocation"]["pooling_tasks_reused"] == (2 if partial else 3)
    assert pooling["repeated_attempts"] == pooling["incomplete_attempts"] == int(partial)
    assert (pooling["runs_logged"], pooling["runs_failed"]) == (2, 1)


def _drop_plan(run: Path) -> None:
    (run / "preprocess_run" / "plan.json").unlink()


def _change_plan(run: Path) -> None:
    path = run / "preprocess_run" / "plan.json"
    path.write_text(json.dumps({**_json(path), "n_tasks": 1}), encoding="utf-8")


def _truncate_plan(run: Path) -> None:
    (run / "preprocess_run" / "plan.json").write_text("{", encoding="utf-8")


def _corrupt_tensor(run: Path) -> None:
    second = _json(run / "preprocess_plan.json")["tasks"][1]["task_id"]
    tensors = next((run / "preprocess_run" / "attempts" / second).glob("*/tensors.npy"))
    payload = bytearray(tensors.read_bytes())
    payload[-1] ^= 1
    tensors.write_bytes(payload)


def _empty_run(run: Path) -> None:
    shutil.rmtree(run / "preprocess_run")
    (run / "preprocess_run").mkdir()


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_drop_plan, "without a stored plan"),
        (_change_plan, "stored plan differs"),
        (_truncate_plan, "unreadable artifact"),
        (_corrupt_tensor, "corrupted tensors.npy"),
        (_empty_run, "without a stored plan"),
    ],
)
def test_ambiguous_pooling_state_is_refused_and_left_in_place(
    runs, stopped, monkeypatch, capsys, damage, message
) -> None:
    _interrupt_pooling(runs, stopped, monkeypatch, FAULT_PARTIAL)
    damage(stopped)
    before = _contents(stopped / "preprocess_run")
    assert _assemble(runs / "root", stopped, "--resume") == 1
    assert message in capsys.readouterr().err
    after = _contents(stopped / "preprocess_run")
    assert {name: after.get(name) for name in before} == before
    # Tasks are checked in plan order, so only the valid first task can gain an acceptance record.
    first = _json(stopped / "preprocess_plan.json")["tasks"][0]["task_id"]
    assert set(after) - set(before) <= {f"accepted/{first}.json"}
    assert not (stopped / "signed_cache").exists()


def _drop_run(run: Path) -> None:
    shutil.rmtree(run / "preprocess_run")


def _swap_tensor_identity(run: Path) -> None:
    path = run / "signed_cache" / "index.json"
    index = _json(path)
    index["identities"][index["keys"][0]]["tensor_sha256"] = "0" * 64
    path.write_text(json.dumps(index), encoding="utf-8")


def _swap_cohort(run: Path) -> None:
    path = run / "cohort" / "cohort_manifest.json"
    path.write_text(json.dumps({**_json(path), "fingerprint": "0" * 64}), encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_drop_run, "without the preprocessing run"),
        (_swap_tensor_identity, "differs from the validated preprocessing run"),
        (_swap_cohort, "belongs to another cohort"),
    ],
)
def test_reused_assembly_outputs_must_belong_together(runs, tmp_path, capsys, damage, message) -> None:
    run = Path(shutil.copytree(runs / "clean", tmp_path / "run"))
    damage(run)
    assert _assemble(runs / "root", run, "--resume") == 1
    assert message in capsys.readouterr().err


def test_incomplete_reconstruction_stops_before_assembly(runs, tmp_path) -> None:
    run = tmp_path / "run"
    assert _assemble(runs / "root", run, "--max-new-views", "5") == 0
    assert _assemble(runs / "root", run, "--resume", "--max-new-views", "5") == 0
    assert _json(run / "run_status.json")["status"] == "partial"
    assert not any((run / name).exists() for name in ("cohort", "bundle", "preprocess_run", "labels"))


def test_small_tree_cannot_pass_the_development_census(runs) -> None:
    validation = _json(runs / "clean" / "validation.json")
    assert validation["census"]["observed"]["scenes"] == 18
    assert validation["census"]["observed"]["listed_views"] == 36
    assert validation["label_keys"]["exact"] is True
    assert validation["matched"] is False
    assert _json(runs / "clean" / "summary.json")["status"] == "failed"
    assert _json(runs / "clean" / "run_status.json")["status"] == "failed"


def _drop_reference(historical: Path) -> None:
    write_csv(historical / "references.csv", read_csv(historical / "references.csv")[:-1])


def _repeat_reference(historical: Path) -> None:
    rows = read_csv(historical / "references.csv")
    write_csv(historical / "references.csv", [*rows, rows[0]])


@pytest.mark.parametrize("damage", [None, _drop_reference, _repeat_reference])
def test_validation_requires_one_to_one_historical_labels(runs, stopped, tmp_path, damage) -> None:
    historical = Path(shutil.copytree(runs / "clean" / "cohort", tmp_path / "historical"))
    write_csv(historical / "references.csv", read_label_rows(runs / "clean" / "labels"))
    if damage is not None:
        damage(historical)
    _assemble(
        runs / "root", stopped, "--resume",
        "--historical-cohort", str(historical),
        "--historical-cache", str(runs / "clean" / "signed_cache"),
    )
    validation = _json(stopped / "validation.json")
    for name in ("historical_ledger", "historical_native", "historical_cache"):
        assert validation[name]["exact"] is True
    assert validation["historical_labels"]["n_mismatches"] == 0
    assert validation["historical_labels"]["exact"] is (damage is None)


def test_native_comparison_requires_the_same_views(runs) -> None:
    sources = _json(runs / "clean" / "cohort" / "view_sources.json")
    fewer = dict(list(sources.items())[1:])
    assert compare_native_maps(fresh_sources=sources, historical_sources=sources)["exact"] is True
    missing = compare_native_maps(fresh_sources=fewer, historical_sources=sources)
    extra = compare_native_maps(fresh_sources=sources, historical_sources=fewer)
    assert len(missing["unavailable_views"]) == len(extra["unexpected_views"]) == 1
    assert missing["exact"] is extra["exact"] is False


def test_scene_without_listed_views_never_passes(runs, tmp_path) -> None:
    root = Path(shutil.copytree(runs / "root", tmp_path / "root"))
    listing = next(path for path in root.rglob("list.txt") if "Scene_9" in path.parts)
    listing.write_text("", encoding="utf-8")
    assert _assemble(root, tmp_path / "run") == 1
    validation = tmp_path / "run" / "validation.json"
    if validation.is_file():
        assert len(_json(validation)["census"]["missing_scenes"]) == 1


def test_run_with_a_shared_label_file_is_refused_before_any_write(runs, tmp_path, capsys) -> None:
    run = Path(shutil.copytree(runs / "clean", tmp_path / "run"))
    shutil.rmtree(run / "labels")
    (run / "labels").mkdir()
    (run / "labels" / "labels.csv").write_text("candidate_key\n", encoding="utf-8")
    before = _contents(run)
    assert _assemble(runs / "root", run, "--resume") == 1
    assert "historical evidence" in capsys.readouterr().err
    assert _contents(run) == before


def test_assembly_reports_reused_rendering_as_recorded_work(runs, stopped) -> None:
    first = _json(stopped / "reconstruction_receipts.json")
    rendering = sum(receipt["render_s"] for receipt in first)
    assert rendering > 0.0
    for _ in range(2):
        _assemble(runs / "root", stopped, "--resume")
        resources = _json(stopped / "resources.json")
        assert resources["invocation"]["new_views"] == 0
        assert resources["invocation"]["reference_processing_s"] == 0.0
        recorded = resources["recorded_run"]["reconstruction"]
        assert recorded["reference_processing_s"] == pytest.approx(rendering)
        assert recorded["view_passes_recorded"] == recorded["views"] == 36
        assert recorded["complete"] is True
        assert "overall_wall_s" in resources["unavailable_run_totals"]
        assert "retries" not in resources
    assert resources["invocation"]["label_generation_s"] is None
    assert _json(runs / "clean" / "resources.json")["unavailable_run_totals"] == []


def test_feature_reconstruction_never_opens_annotations(runs, tmp_path) -> None:
    root = Path(shutil.copytree(runs / "root", tmp_path / "root"))
    for path in root.rglob("GT_world2obj.json"):
        path.unlink()
    with recorded_opens() as opened:
        assert _assemble(root, tmp_path / "run", "--reconstruction-only") == 0
    assert any(path.endswith("DEPTH_view_10.png") for path in opened)
    assert not [path for path in opened if "GT_world2obj" in path or "labels" in Path(path).parts]


@pytest.mark.parametrize(
    ("fitting", "held_out"), [("tube_fitting", "zigzag"), ("zigzag", "tube_fitting")]
)
def test_consumer_reads_only_the_fitting_label_partition(runs, tmp_path, fitting, held_out) -> None:
    labels = Path(shutil.copytree(runs / "clean" / "labels", tmp_path / "labels"))
    shutil.rmtree(labels / held_out)

    def consume(fitting_category: str, held_out_category: str) -> dict:
        return consume_development_cache(
            cache_dir=runs / "clean" / "signed_cache",
            cohort_dir=runs / "clean" / "cohort",
            label_store=labels,
            camera_policy="gram",
            fitting_category=fitting_category,
            held_out_category=held_out_category,
        )

    with recorded_opens() as opened:
        result = consume(fitting, held_out)
    assert result["fitting_labels_loaded"] == result["n_fitting_keys"] > 0
    inside = {Path(path).relative_to(labels) for path in opened if Path(path).is_relative_to(labels)}
    assert inside == {Path(fitting, "index.json"), Path(fitting, "operational.csv")}
    with pytest.raises(IntegrityError, match="missing artifact"):
        consume(held_out, fitting)


def _interrupt_pooling(runs: Path, run: Path, monkeypatch, fault: str) -> None:
    """Stop the real coordinator in its third task, then restore normal dispatch."""

    def failing(bundle_dir, run_dir):
        plan = _json(run / "preprocess_plan.json")
        return serial_dispatcher(bundle_dir, run_dir, {plan["tasks"][2]["task_id"]: fault})

    with monkeypatch.context() as patch:
        patch.setattr(reconstruct_features, "serial_dispatcher", failing)
        assert _assemble(runs / "root", run, "--resume") == 1


def _contents(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }

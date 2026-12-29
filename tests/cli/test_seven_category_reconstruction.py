"""Seven generated categories through the real command, storage, pooling and bounded reader."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from pose_verification.cli import reconstruct_features
from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, ScopeError
from pose_verification.datasets.fixture_root import FIXTURE_RECORD
from pose_verification.datasets.synthetic_scenes import (
    synthetic_census,
    synthetic_views,
    write_synthetic_tree,
)
from pose_verification.evaluation import renderer_dispatch, run_guard
from pose_verification.evaluation.cache_consume import consume_fold_cache
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.label_store import read_label_rows, write_label_store
from pose_verification.evaluation.reconcile_features import (
    compare_feature_ledger,
    compare_native_maps,
    compare_signed_caches,
)
from pose_verification.evaluation.renderer_dispatch import (
    Rehearsal,
    RendererSelection,
    select_compiled_renderer,
)
from pose_verification.preprocessing.bundle import load_bundle
from pose_verification.preprocessing.coordinator import serial_dispatcher
from pose_verification.preprocessing.storage import IntegrityError
from pose_verification.preprocessing.worker import FAULT_PARTIAL, FAULT_UNACKNOWLEDGED
from pose_verification.rendering import qualification
from pose_verification.rendering.depth import RenderResult, render_depth

from feature_fixtures import (
    install_stand_in_build,
    install_stand_in_renderer,
    recorded_opens,
    write_development_fixture,
)
from seven_category_fixtures import GEOMETRY, PLAN, PYTHON, identities, rehearsal

ANNOTATIONS = "GT_world2obj.json"
LIBRARY = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")


@pytest.fixture(autouse=True)
def verified_identities(monkeypatch) -> None:
    monkeypatch.setattr(reconstruct_features, "verify_locked_identities", identities)


def _run(root: Path, output: Path, *extra: str, run: Rehearsal | None = None) -> int:
    return reconstruct_features.main(
        [
            "--scope", PLAN.scope,
            "--synthetic",
            "--skip-candidate",
            "--root", str(root),
            "--output-dir", str(output),
            "--specification", "unused",
            "--lock", "unused",
            *extra,
        ],
        rehearsal=run or rehearsal(root),
    )


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _contents(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module")
def reference(tmp_path_factory) -> Path:
    """One uninterrupted Python run over a tree that has no annotation file at all."""

    base = tmp_path_factory.mktemp("seven")
    write_synthetic_tree(base / "root", PLAN)
    removed = list((base / "root").rglob(ANNOTATIONS))
    assert len(removed) == 63
    for path in removed:
        path.unlink()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reconstruct_features, "verify_locked_identities", identities)
        with recorded_opens() as opened:
            assert _run(base / "root", base / "clean") == 0
    names = {Path(path).name for path in opened}
    assert ANNOTATIONS not in names and not {"references.csv", "operational.csv"} & names
    return base


@pytest.fixture(scope="module")
def labels(tmp_path_factory, reference) -> Path:
    """Labels are a separate stage with its own complete tree."""

    base = tmp_path_factory.mktemp("labels")
    write_synthetic_tree(base / "root", PLAN)
    write_label_store(
        root=base / "root",
        inventory=synthetic_views(PLAN),
        admitted_keys=_json(reference / "clean/cohort/cohort_manifest.json")["admitted_view_keys"],
        output_dir=base / "store",
        plan=PLAN,
        **GEOMETRY,
    )
    return base / "store"


@pytest.fixture
def compiled(tmp_path, monkeypatch) -> RendererSelection:
    """A qualified stand-in. It proves orchestration, not native execution."""

    folder = tmp_path / "build"
    folder.mkdir()
    build = install_stand_in_build(folder, monkeypatch)
    install_stand_in_renderer(monkeypatch)
    return select_compiled_renderer(scope=PLAN.scope, **build)


def _require_same_features(run: Path, expected: Path) -> None:
    rows, wanted = (read_csv(path / "cohort/candidates.csv") for path in (run, expected))
    assert rows == wanted and compare_feature_ledger(rows, wanted)["exact"]
    sources = [_json(path / "cohort/view_sources.json") for path in (run, expected)]
    assert compare_native_maps(fresh_sources=sources[0], historical_sources=sources[1])["exact"]
    assert compare_signed_caches(run / "signed_cache", expected / "signed_cache")["exact"]
    left, right = (path / "signed_cache/signed_tensors.npy" for path in (run, expected))
    assert left.read_bytes() == right.read_bytes()


def test_seven_categories_complete_without_labels_or_history(reference) -> None:
    run = reference / "clean"
    status, validation = _json(run / "run_status.json"), _json(run / "validation.json")
    assert (status["status"], status["assembled"]) == ("complete", True)
    assert validation["matched"] is True
    assert validation["census"]["observed"] == synthetic_census(PLAN)
    assert validation["census"]["observed"]["scenes"] == 63
    assert "label_keys" not in validation and "historical_ledger" not in validation
    assert not (run / "labels").exists() and not (run / "consumption.json").exists()
    manifest = _json(run / "run_manifest.json")
    assert manifest["scope"] == PLAN.scope and manifest["evidence_kind"] == "synthetic"
    assert manifest["qualifies_real_run"] is manifest["authorizes_outer_run"] is False
    assert manifest["validation_only_dependencies"] == []
    preparation = _json(run / "feature_preparation.json")
    assert preparation["authorizes_outer_run"] is False
    assert "isolated_reconstruction" in preparation["pending"]
    for name in ("cohort/cohort_manifest.json", "bundle/bundle.json", "preprocess_plan.json"):
        assert _json(run / name)["scope"] == PLAN.scope


def test_cache_keeps_canonical_order_and_float32_bytes(reference) -> None:
    run = reference / "clean"
    keys = _json(run / "signed_cache/index.json")["keys"]
    inventory = [view.view_key for view in synthetic_views(PLAN)]
    positions = [(inventory.index(key.rsplit("|", 1)[0]), int(key.rsplit("|", 1)[1])) for key in keys]
    assert positions == sorted(positions)
    assert keys == _json(run / "cohort/fitting_eligible_index.json")["keys"]
    gear = [key for key in keys if key.startswith("gear|1|")]
    assert list(dict.fromkeys(key.split("|")[4] for key in gear)) == ["12", "3", "10"]
    tensors = np.load(run / "signed_cache/signed_tensors.npy")
    assert tensors.dtype.str == "<f4" and tensors.shape == (len(keys), 4, 64, 64)


def test_exclusions_empty_lists_and_ineligible_rows_are_kept_apart(reference) -> None:
    run = reference / "clean"
    manifest = _json(run / "cohort/cohort_manifest.json")
    assert "d_sub_connector|2|Ensenso|PPF|11" in manifest["excluded_view_keys"]
    assert {
        "din_connector|1|Ensenso|PPF|11",
        "din_connector|4|Ensenso|PPF|10",
        "din_connector|4|Ensenso|PPF|11",
    } <= set(manifest["empty_view_keys"])
    rows = {row["candidate_key"]: row for row in read_csv(run / "cohort/candidates.csv")}
    fitting = set(_json(run / "signed_cache/index.json")["keys"])
    for category in PLAN.reserved:
        view = f"{category}|2|Ensenso|PPF|10"
        invalid, off_image = rows[f"{view}|2"], rows[f"{view}|5"]
        assert invalid["valid_transform"] == "False" and invalid["candidate_key"] not in fitting
        assert off_image["off_image"] == "True" and off_image["candidate_key"] not in fitting
        # The first and last proposals are the same pose at two indices, and both stay.
        first, last = rows[f"{view}|0"], rows[f"{view}|6"]
        assert {first["candidate_key"], last["candidate_key"]} <= fitting
        assert first["support"] == last["support"]
    missing = rows["eye_bolt|3|Ensenso|PPF|11|0"]
    assert missing["missing"] == missing["silhouette_pixels"] != "0"
    assert missing["agreement"] == "0" and missing["valid_transform"] == "True"


def test_distinct_cad_reaches_each_category(reference) -> None:
    rows = read_csv(reference / "clean/cohort/candidates.csv")
    pixels = {
        category: next(
            row["silhouette_pixels"]
            for row in rows
            if row["candidate_key"] == f"{category}|2|Ensenso|PPF|10|3"
        )
        for category in PLAN.reserved
    }
    assert max(Counter(pixels.values()).values()) < len(pixels)


@pytest.mark.parametrize("workers", ["1", "2"])
def test_interrupted_and_resumed_run_equals_the_clean_one(reference, tmp_path, workers) -> None:
    root, run = reference / "root", tmp_path / "run"
    assert _run(root, run, "--max-new-views", "9", "--workers", workers) == 0
    status = _json(run / "run_status.json")
    assert (status["status"], status["assembled"]) == ("partial", False)
    assert status["stop_reason"] == "max_new_views" and not (run / "cohort").exists()
    assert _run(root, run, "--resume", "--workers", workers, "--reconstruction-only") == 0
    status = _json(run / "run_status.json")
    assert (status["status"], status["assembled"]) == ("reconstruction_complete", False)
    assert status["reused_views"] >= 9 and not (run / "preprocess_run").exists()
    assert _run(root, run, "--resume", "--workers", workers) == 0
    status = _json(run / "run_status.json")
    assert (status["status"], status["new_views"]) == ("complete", 0)
    _require_same_features(run, reference / "clean")


@pytest.fixture(scope="module")
def stopped(reference, tmp_path_factory) -> Path:
    run = tmp_path_factory.mktemp("stopped") / "run"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reconstruct_features, "verify_locked_identities", identities)
        assert _run(reference / "root", run, "--reconstruction-only") == 0
    return run


def _interrupt_pooling(root: Path, run: Path, monkeypatch, fault: str) -> None:
    def failing(bundle_dir, run_dir):
        task = _json(run / "preprocess_plan.json")["tasks"][2]["task_id"]
        return serial_dispatcher(bundle_dir, run_dir, {task: fault})

    with monkeypatch.context() as patch:
        patch.setattr(reconstruct_features, "serial_dispatcher", failing)
        assert _run(root, run, "--resume") == 1


@pytest.mark.parametrize("fault", [FAULT_PARTIAL, FAULT_UNACKNOWLEDGED])
def test_interrupted_pooling_resumes_to_the_same_cache(
    reference, stopped, tmp_path, monkeypatch, fault
) -> None:
    # Shards name no absolute path before assembly, so the copy is complete.
    run = Path(shutil.copytree(stopped, tmp_path / "run"))
    _interrupt_pooling(reference / "root", run, monkeypatch, fault)
    assert not (run / "signed_cache").exists()
    assert _run(reference / "root", run, "--resume") == 0
    _require_same_features(run, reference / "clean")


def test_ambiguous_pooling_state_stays_refused_and_in_place(
    reference, stopped, tmp_path, monkeypatch, capsys
) -> None:
    run = Path(shutil.copytree(stopped, tmp_path / "run"))
    _interrupt_pooling(reference / "root", run, monkeypatch, FAULT_PARTIAL)
    (run / "preprocess_run/plan.json").unlink()
    before = _contents(run / "preprocess_run")
    assert _run(reference / "root", run, "--resume") == 1
    assert "without a stored plan" in capsys.readouterr().err
    assert _contents(run / "preprocess_run") == before and not (run / "signed_cache").exists()


def test_stored_outputs_cannot_change_scope(reference) -> None:
    run = reference / "clean"
    with pytest.raises(IntegrityError, match="stored output has scope"):
        load_bundle(run / "bundle")
    with pytest.raises(ScopeError, match="stored output has scope"):
        DEVELOPMENT_PLAN.require_record(_json(run / "cohort/cohort_manifest.json"))


def test_compiled_path_checks_every_planned_reserved_scene_first(
    reference, tmp_path, compiled
) -> None:
    root, run = reference / "root", tmp_path / "run"
    current = rehearsal(root, compiled)
    assert _run(root, run, "--max-new-views", "5", run=current) == 0
    parity = _json(run / "renderer_parity.json")
    scenes = [(item["category"], item["scene"]) for item in parity["selection"]["scenes"]]
    assert scenes == PLAN.reserved_scenes and parity["scope"] == PLAN.scope
    assert parity["result"]["passed"] is True
    assert len(parity["comparisons"]) == parity["native_calls"] == 132 <= 135
    assert parity["selection"]["empty_scenes"] == ["din_connector|4"]
    # A resumed run verifies the stored comparison and never renders it again.
    evidence = (run / "renderer_parity.json").read_bytes()
    assert _run(root, run, "--resume", run=current) == 0
    assert (run / "renderer_parity.json").read_bytes() == evidence
    receipts = _json(run / "reconstruction_receipts.json")
    rendered = [item for item in receipts if not item["reused"]]
    assert len(receipts) - len(rendered) == 5
    assert all(item["native_calls"] == item["n_valid"] for item in rendered)
    assert sum(item["n_valid"] for item in receipts) == synthetic_census(PLAN)["valid_keys"]
    _require_same_features(run, reference / "clean")


def _shifted(mesh, pose, intrinsics) -> RenderResult:
    result = render_depth(mesh, pose, intrinsics)
    depth = np.where(result.silhouette, result.depth_mm + 1e-9, 0.0)
    return RenderResult(depth, result.silhouette, result.skipped_nonpositive_triangles)


def test_failed_parity_is_final_and_has_no_fallback(
    reference, tmp_path, compiled, monkeypatch, capsys
) -> None:
    root, run = reference / "root", tmp_path / "run"
    current = rehearsal(root, compiled)
    install_stand_in_renderer(monkeypatch, _shifted)
    assert _run(root, run, run=current) == 1
    install_stand_in_renderer(monkeypatch)
    assert _run(root, run, "--resume", run=current) == 1
    assert capsys.readouterr().err.count("renderer parity failed") == 2
    assert not list((run / "shards").rglob("*.json")) and not (run / "cohort").exists()


def _drop(path: Path) -> None:
    path.unlink()


def _shorten(path: Path) -> None:
    payload = _json(path)
    payload["comparisons"].pop()
    del payload["evidence_sha256"]
    payload["evidence_sha256"] = run_guard.fingerprint(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _rescope(path: Path) -> None:
    payload = _json(path)
    payload["scope"] = "synthetic"
    del payload["evidence_sha256"]
    payload["evidence_sha256"] = run_guard.fingerprint(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    "damage, message",
    [
        (_drop, "without their parity evidence"),
        (_shorten, "stored parity result differs"),
        (_rescope, "differs on scope"),
    ],
)
def test_resume_refuses_missing_incomplete_or_other_parity(
    reference, tmp_path, compiled, capsys, damage, message
) -> None:
    root, run = reference / "root", tmp_path / "run"
    current = rehearsal(root, compiled)
    assert _run(root, run, "--max-new-views", "2", run=current) == 0
    shards = _contents(run / "shards")
    damage(run / "renderer_parity.json")
    assert _run(root, run, "--resume", run=current) == 1
    assert message in capsys.readouterr().err and _contents(run / "shards") == shards


def test_renderers_and_locks_cannot_be_mixed_on_resume(
    reference, stopped, tmp_path, compiled, monkeypatch, capsys
) -> None:
    root = reference / "root"
    run = Path(shutil.copytree(stopped, tmp_path / "run"))
    before = _contents(run)
    assert _run(root, run, "--resume", run=rehearsal(root, compiled)) == 1
    assert "stored input identity differs on renderer" in capsys.readouterr().err
    monkeypatch.setattr(
        reconstruct_features,
        "verify_locked_identities",
        lambda **_paths: {**identities(), "lock_sha256": "b" * 64},
    )
    assert _run(root, run, "--resume") == 1
    assert "belongs to another version" in capsys.readouterr().err
    assert _contents(run) == before


def test_evidence_and_files_are_checked_before_any_output(reference, tmp_path, capsys) -> None:
    root = tmp_path / "root"
    write_synthetic_tree(root, PLAN)
    ready = rehearsal(root)
    depth = root / "Eye_bolt/Scene_1/Ensenso/Depth/DEPTH_view_10.png"

    def refuse(message: str, run: Rehearsal, *, unread: bool = True) -> None:
        with recorded_opens() as opened:
            assert _run(root, tmp_path / "run", run=run) == 1
        assert message in capsys.readouterr().err and not (tmp_path / "run").exists()
        if unread:
            assert [path for path in opened if str(root) in path] == []

    refuse("missing or untyped", replace(ready, preparation=None))
    refuse("missing or untyped", replace(ready, preparation=True))
    refuse("no typed receipt", replace(ready, preparation=replace(ready.preparation, inputs=True)))
    refuse(
        "no compatibility record",
        replace(ready, preparation=replace(ready.preparation, compatibility=None)),
    )
    refuse("does not describe the current files", rehearsal(reference / "root"), unread=False)
    (root / "Gear/Scene_10").mkdir()
    refuse("does not describe the current files", ready, unread=False)
    refuse("unplanned scene folder: Gear/Scene_10", rehearsal(root))
    (root / "Gear/Scene_10").rmdir()
    depth.unlink()
    refuse("DEPTH_view_10.png", ready, unread=False)


def test_real_looking_tree_is_refused_even_with_valid_evidence(reference, tmp_path, capsys) -> None:
    other = tmp_path / "real"
    write_development_fixture(other, [{"category": "zigzag", "scene": 1, "view": 10}])
    (other / FIXTURE_RECORD).unlink()
    plain = ["--scope", "synthetic", "--skip-candidate", "--root", str(other)]
    plain += ["--output-dir", str(tmp_path / "run"), "--specification", "unused", "--lock", "unused"]
    with recorded_opens() as opened:
        assert _run(other, tmp_path / "run", run=rehearsal(reference / "root")) == 1
        # An inventory file and the two-category scope do not open the directory either.
        assert reconstruct_features.main(plain) == 1
    assert capsys.readouterr().err.count("no fixture record") == 2
    assert [path for path in opened if str(other) in path] == []
    assert not (tmp_path / "run").exists()


def test_command_line_alone_cannot_select_seven_categories(reference, tmp_path, capsys) -> None:
    root = reference / "root"
    base = ["--root", str(root), "--output-dir", str(tmp_path / "run"), "--skip-candidate"]
    base += ["--specification", "unused", "--lock", "unused"]
    with recorded_opens() as opened:
        assert reconstruct_features.main(["--scope", PLAN.scope, *base]) == 1
        assert "unsupported reconstruction scope" in capsys.readouterr().err
        for supplied in (None, rehearsal(root)):
            assert reconstruct_features.main(["--scope", "transfer", *base], rehearsal=supplied) == 1
            assert "transfer scope is rejected before scene access" in capsys.readouterr().err
    mismatched = replace(rehearsal(root), selection=RendererSelection())
    assert _run(root, tmp_path / "run", run=mismatched) == 1
    assert "selected for another scope" in capsys.readouterr().err
    for extra in (["--historical-cache", "x"], ["--preflight-dir", "x"], ["--smoke-only"]):
        assert _run(root, tmp_path / "run", *extra) == 1
        assert "belong to development only" in capsys.readouterr().err
    assert not [path for path in opened if "shards" in path] and not (tmp_path / "run").exists()


def test_label_partitions_keep_operational_and_diagnostic_rows_apart(reference, labels) -> None:
    assert sorted(path.name for path in labels.iterdir()) == sorted(PLAN.categories)
    rows = read_label_rows(labels, plan=PLAN)
    features = read_csv(reference / "clean/cohort/candidates.csv")
    assert [row["candidate_key"] for row in rows] == [row["candidate_key"] for row in features]
    for category in PLAN.categories:
        operational = read_csv(labels / category / "operational.csv")
        diagnostic = read_csv(labels / category / "diagnostic.csv")
        assert {row["valid_transform"] for row in operational} == {"True"}
        assert {row["valid_transform"] for row in diagnostic} == {"False"} and diagnostic
        exact = next(row for row in operational if row["candidate_key"].endswith("|2|Ensenso|PPF|10|0"))
        assert float(exact["max_displacement_sym_mm"]) == 0.0 and exact["label_10pct"] == "True"
    screw = read_csv(labels / "chrome_screw/operational.csv")
    # No generated proposal is borderline, so every stored screw label uses the coarse grid.
    assert {row["axial_samples"] for row in screw} == {"410"}
    assert "axial_samples" not in read_csv(labels / "gear/operational.csv")[0]
    with pytest.raises(ScopeError, match="stored output has scope"):
        read_label_rows(labels)


@pytest.mark.parametrize("omitted", PLAN.reserved)
def test_each_fold_fits_six_categories_without_the_omitted_labels(
    reference, labels, tmp_path, omitted
) -> None:
    run = reference / "clean"
    store = Path(shutil.copytree(labels, tmp_path / "labels"))
    shutil.rmtree(store / omitted)
    before = _contents(run / "signed_cache")
    with recorded_opens() as opened:
        result = consume_fold_cache(
            cache_dir=run / "signed_cache",
            cohort_dir=run / "cohort",
            label_store=store,
            camera_policy="gram",
            omitted_category=omitted,
            plan=PLAN,
            batch_keys=16,
        )
    keys = _json(run / "signed_cache/index.json")["keys"]
    assert result["fitting_keys"] == [key for key in keys if not key.startswith(f"{omitted}|")]
    assert len(result["fitting_categories"]) == 6
    assert result["fitting_categories"][:2] == ["tube_fitting", "zigzag"]
    assert result["n_omitted_keys"] == len(keys) - len(result["fitting_keys"]) > 0
    assert result["label_keys_match"] and result["unsigned_ok"]
    assert not [path for path in opened if str(store / omitted) in path]
    assert not [path for path in opened if path.endswith("diagnostic.csv")]
    # Every fold shares one signed cache and writes no copy of it.
    assert _contents(run / "signed_cache") == before
    assert not list(tmp_path.rglob("*.npy"))


@pytest.mark.parametrize("omitted", ["tube_fitting", "zigzag", "other"])
def test_development_categories_always_belong_to_fitting(reference, labels, omitted) -> None:
    run = reference / "clean"
    with recorded_opens() as opened, pytest.raises(ScopeError, match="omit one reserved category"):
        consume_fold_cache(
            cache_dir=run / "signed_cache",
            cohort_dir=run / "cohort",
            label_store=labels,
            camera_policy="gram",
            omitted_category=omitted,
            plan=PLAN,
        )
    assert opened == []


def _native_skip_reason() -> str | None:
    if not LIBRARY:
        return "compiled rasterizer library is not configured"
    problems = [
        *qualification.build_problems(
            qualification.QUALIFICATION,
            library=Path(LIBRARY),
            build_record=Path(LIBRARY).with_name("compile.json"),
        ),
        *qualification.host_problems(qualification.QUALIFICATION),
    ]
    return "; ".join(problems) or None


NATIVE_SKIP = _native_skip_reason()


@pytest.mark.skipif(NATIVE_SKIP is not None, reason=str(NATIVE_SKIP))
def test_native_seven_category_run_equals_the_python_reference(reference, tmp_path) -> None:
    local = tmp_path / "local.json"
    record = qualification.expected_record(qualification.observe_host())
    local.write_text(json.dumps({**record, "operator_attestation": None}), encoding="utf-8")
    selection = select_compiled_renderer(
        scope=PLAN.scope,
        library=Path(LIBRARY),
        build_record=Path(LIBRARY).with_name("compile.json"),
        local_record=local,
    )
    root, run = reference / "root", tmp_path / "run"
    current = rehearsal(root, selection)
    assert _run(root, run, "--max-new-views", "11", "--workers", "2", run=current) == 0
    assert _run(root, run, "--resume", "--workers", "2", run=current) == 0
    _require_same_features(run, reference / "clean")
    parity = _json(run / "renderer_parity.json")
    assert parity["result"]["passed"] and parity["native_calls"] == 132
    manifest = _json(run / "run_manifest.json")
    assert manifest["renderer_identity"]["library_sha256"] == run_guard.PILOT_LIBRARY_SHA256


def test_python_selection_is_the_reference_identity() -> None:
    assert dict(PYTHON.identity) == renderer_dispatch.PYTHON_IDENTITY and not PYTHON.compiled

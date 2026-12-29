"""From verified files to one cache and separate labels, on generated inputs only."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from pose_verification.datasets.category_plan import DEVELOPMENT_CATEGORIES, TRANSFER, ScopeError
from pose_verification.datasets.input_receipt import InputReceipt, load_input_receipt
from pose_verification.datasets.synthetic_scenes import synthetic_geometry_record, synthetic_views
from pose_verification.evaluation.cache_consume import consume_fold_cache
from pose_verification.evaluation.development_source import (
    development_cache,
    require_development_features,
)
from pose_verification.evaluation.label_store import read_label_rows, write_label_store
from pose_verification.evaluation.renderer_dispatch import (
    ActiveRenderer,
    RendererSelection,
    activate_transfer_renderer,
    select_compiled_renderer,
)
from pose_verification.evaluation.reserved_features import (
    prepare_reserved_features,
    write_reserved_labels,
)
from pose_verification.preprocessing.storage import IntegrityError
from pose_verification.protocol.launch import LaunchBlocked, transfer_launch_problems
from pose_verification.protocol.preparation import PreparationEvidence
from pose_verification.rendering.depth import RenderResult, render_depth

from feature_fixtures import install_stand_in_build, install_stand_in_renderer, recorded_opens
from seven_category_fixtures import NATIVE_SKIP, PLAN, native_selection, identities
from verified_input_fixtures import (
    ACTIVE,
    COMPATIBILITY,
    FILES_NS,
    SPECIFICATION,
    TRANSFER_PLAN,
    certified_parts,
    development_run,
    disguise_as_extracted,
    expected_counts,
    set_time,
    stored_receipt,
    synthetic_evidence,
    trust_generated_parts,
    write_inputs,
)

WORKSPACE = Path(__file__).resolve().parents[2]
GEOMETRY = synthetic_geometry_record(ACTIVE["specification_fingerprint"])
DEPTH = "Gear/Scene_2/Ensenso/Depth/DEPTH_view_10.png"
ANNOTATIONS = "GT_world2obj.json"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _contents(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _compiled(folder: Path, patch) -> dict[str, Path]:
    folder.mkdir()
    build = install_stand_in_build(folder, patch, attested_by="generated test")
    install_stand_in_renderer(patch)
    return build


def _features(base: Path, output: Path, selection, **changes) -> dict[str, object]:
    options = {
        "scope": PLAN.scope,
        "root": base / "root",
        "output_dir": output,
        "development_dir": base / "development",
        "workspace": WORKSPACE,
        "specification": SPECIFICATION,
        "identities": identities(),
        "selection": selection,
        "evidence": changes.pop("evidence", None) or synthetic_evidence(changes.pop("receipt")),
        "expected_counts": expected_counts(),
    }
    return prepare_reserved_features(**{**options, **changes})


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> Path:
    """Verified files, a finished development run and one clean reserved run."""

    folder = tmp_path_factory.mktemp("reserved")
    write_inputs(folder / "root")
    receipt = stored_receipt(folder / "root", folder / "receipt")
    with pytest.MonkeyPatch.context() as patch:
        build = _compiled(folder / "build", patch)
        development_run(folder, select_compiled_renderer(scope="synthetic", **build))
        selection = select_compiled_renderer(scope=PLAN.scope, **build)
        with recorded_opens() as opened:
            result = _features(folder, folder / "features", selection, receipt=receipt)
    assert result["status"] == "complete" and result["authorizes_outer_run"] is False
    # The feature path never opens an annotation, although the verifier compared its bytes.
    assert not [path for path in opened if Path(path).name == ANNOTATIONS]
    return folder


@pytest.fixture
def receipt(base) -> InputReceipt:
    return load_input_receipt(base / "receipt/input_receipt.json")


@pytest.fixture
def compiled(tmp_path, monkeypatch) -> RendererSelection:
    return select_compiled_renderer(scope=PLAN.scope, **_compiled(tmp_path / "build", monkeypatch))


@pytest.fixture
def labels(base, receipt, compiled, tmp_path) -> Path:
    write_reserved_labels(
        scope=PLAN.scope,
        root=base / "root",
        features_dir=base / "features",
        development_dir=base / "development",
        output_dir=tmp_path / "labels",
        specification=SPECIFICATION,
        identities=identities(),
        selection=compiled,
        evidence=synthetic_evidence(receipt),
        generated_geometry=GEOMETRY,
    )
    return tmp_path / "labels"


def test_only_reserved_categories_are_rendered_and_compared(base) -> None:
    run = base / "features"
    manifest, summary = _json(run / "run_manifest.json"), _json(run / "summary.json")
    listed = [view.view_key for view in synthetic_views(PLAN) if view.category in PLAN.reserved]
    assert manifest["ordered_view_keys"] == listed
    assert manifest["rendered_categories"] == list(PLAN.reserved)
    folders = {path.name for path in (run / "shards").iterdir()}
    assert not folders & set(DEVELOPMENT_CATEGORIES)
    parity = _json(run / "renderer_parity.json")
    scenes = [(item["category"], item["scene"]) for item in parity["selection"]["scenes"]]
    assert scenes == PLAN.reserved_scenes and parity["result"]["passed"] is True
    keys = _json(run / "signed_cache/index.json")["keys"]
    assert {key.split("|")[0] for key in keys} == set(PLAN.reserved)
    assert summary["gates_marked_complete"] is summary["authorizes_outer_run"] is False
    assert not (run / "labels").exists()


@pytest.mark.parametrize("omitted", PLAN.reserved)
def test_each_fold_reads_both_caches_without_the_omitted_labels(base, labels, omitted) -> None:
    run, development = base / "features", development_cache(base / "development")
    shutil.rmtree(labels / omitted)
    before = [_contents(path) for path in (run / "signed_cache", development.cache_dir)]
    with recorded_opens() as opened:
        result = consume_fold_cache(
            cache_dir=run / "signed_cache",
            cohort_dir=run / "cohort",
            label_store=labels,
            camera_policy="gram",
            omitted_category=omitted,
            plan=PLAN,
            development=development,
        )
    keys = [
        key
        for folder in (development.cache_dir, run / "signed_cache")
        for key in _json(folder / "index.json")["keys"]
    ]
    assert result["fitting_keys"] == [key for key in keys if not key.startswith(f"{omitted}|")]
    assert result["fitting_categories"][:2] == list(DEVELOPMENT_CATEGORIES)
    assert result["label_keys_match"] and result["unsigned_ok"]
    assert not [path for path in opened if str(labels / omitted) in path]
    assert not [path for path in opened if path.endswith("diagnostic.csv")]
    # No second copy of either cache is written.
    after = [_contents(path) for path in (run / "signed_cache", development.cache_dir)]
    assert after == before and not list(labels.parent.rglob("*.npy"))


def test_joined_cache_refuses_swapped_or_repeated_parts(base, labels) -> None:
    run, development = base / "features", development_cache(base / "development")
    common = {"label_store": labels, "camera_policy": "gram", "omitted_category": "gear", "plan": PLAN}
    for cache, source in (
        (development, development),
        (development, replace(development, cache_dir=run / "signed_cache")),
        (
            replace(development, cache_dir=run / "signed_cache", cohort_dir=run / "cohort"),
            replace(development, cache_dir=run / "signed_cache", cohort_dir=run / "cohort"),
        ),
    ):
        with pytest.raises(ValueError):
            consume_fold_cache(
                cache_dir=cache.cache_dir, cohort_dir=cache.cohort_dir, development=source, **common
            )


def test_labels_cover_seven_categories_in_separate_partitions(base, labels) -> None:
    assert sorted(path.name for path in labels.iterdir()) == sorted(PLAN.categories)
    rows = read_label_rows(labels, plan=PLAN)
    admitted = [
        key
        for name in ("development", "features")
        for key in _json(base / name / "cohort/cohort_manifest.json")["admitted_view_keys"]
    ]
    empty = {
        key
        for name in ("development", "features")
        for key in _json(base / name / "cohort/cohort_manifest.json")["empty_view_keys"]
    }
    assert list(dict.fromkeys(row["view_key"] for row in rows)) == [
        key for key in admitted if key not in empty
    ]


def _shifted(mesh, pose, intrinsics) -> RenderResult:
    result = render_depth(mesh, pose, intrinsics)
    depth = np.where(result.silhouette, result.depth_mm + 1e-9, 0.0)
    return RenderResult(depth, result.silhouette, result.skipped_nonpositive_triangles)


def test_failed_parity_publishes_no_reserved_feature(
    base, receipt, compiled, tmp_path, monkeypatch
) -> None:
    run = tmp_path / "run"
    install_stand_in_renderer(monkeypatch, _shifted)
    with pytest.raises(ValueError, match="renderer parity failed"):
        _features(base, run, compiled, receipt=receipt)
    install_stand_in_renderer(monkeypatch)
    with pytest.raises(ValueError, match="renderer parity failed"):
        _features(base, run, compiled, receipt=receipt, resume=True)
    assert not (run / "shards").exists() or not list((run / "shards").rglob("*.json"))
    assert not (run / "cohort").exists() and not (run / "signed_cache").exists()


def test_stopped_run_resumes_to_the_same_cache(base, receipt, compiled, tmp_path) -> None:
    run = tmp_path / "run"
    result = _features(base, run, compiled, receipt=receipt, max_new_views=7)
    assert result["status"] == "partial" and not (run / "cohort").exists()
    parity = (run / "renderer_parity.json").read_bytes()
    assert _features(base, run, compiled, receipt=receipt, resume=True)["status"] == "complete"
    assert (run / "renderer_parity.json").read_bytes() == parity
    for name in ("signed_cache/signed_tensors.npy", "summary.json"):
        assert (run / name).read_bytes() == (base / "features" / name).read_bytes()


def test_changed_file_stops_a_resumed_run(compiled, base, tmp_path) -> None:
    folder = tmp_path / "own"
    root = write_inputs(folder / "root")
    shutil.copytree(base / "development", folder / "development")
    receipt = stored_receipt(root, folder / "receipt")
    run = tmp_path / "run"
    _features(folder, run, compiled, receipt=receipt, max_new_views=2)
    shards = _contents(run / "shards")
    payload = (root / DEPTH).read_bytes()
    (root / DEPTH).write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    set_time(root / DEPTH, FILES_NS)
    with pytest.raises(IntegrityError, match="changed after verification"):
        _features(folder, run, compiled, receipt=receipt, resume=True)
    assert _contents(run / "shards") == shards


def test_workers_check_the_records_in_their_own_process(tmp_path) -> None:
    """The Python reference needs no stand-in, so spawned workers run the real code."""

    write_inputs(tmp_path / "root")
    receipt = stored_receipt(tmp_path / "root", tmp_path / "receipt")
    python = RendererSelection(scope=PLAN.scope)
    development_run(tmp_path, RendererSelection())
    result = _features(tmp_path, tmp_path / "features", python, receipt=receipt, workers=2)
    assert result["status"] == "complete"


@pytest.mark.skipif(NATIVE_SKIP is not None, reason=str(NATIVE_SKIP))
def test_native_features_equal_the_reference(base, receipt, tmp_path) -> None:
    folder = tmp_path / "native"
    folder.mkdir()
    (folder / "root").symlink_to(base / "root")
    development_run(folder, native_selection("synthetic", tmp_path), "--workers", "2")
    options = {"root": base / "root", "receipt": receipt, "workers": 2}
    _features(folder, folder / "features", native_selection(PLAN.scope, tmp_path), **options)
    assert _json(folder / "features/renderer_parity.json")["result"]["passed"] is True
    name = "signed_cache/signed_tensors.npy"
    assert (folder / "features" / name).read_bytes() == (base / "features" / name).read_bytes()


@pytest.fixture
def development(base, tmp_path) -> Path:
    return Path(shutil.copytree(base / "development", tmp_path / "development"))


def _edit(path: Path, **changes) -> None:
    path.write_text(json.dumps({**_json(path), **changes}), encoding="utf-8")


def _edit_shard(run: Path) -> None:
    marker = sorted(run.glob("shards/**/COMPLETE.json"))[0]
    payload = _json(marker)
    payload["inputs"] = {**payload["inputs"], "depth": "0" * 64}
    marker.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    "change",
    [
        lambda run: _edit(run / "run_manifest.json", bounded_views_per_category=2),
        lambda run: _edit(run / "run_manifest.json", smoke_only=True),
        lambda run: _edit(run / "run_manifest.json", lock_sha256="0" * 64),
        lambda run: _edit(run / "run_manifest.json", scope=PLAN.scope),
        lambda run: _edit(run / "run_manifest.json", renderer_identity={}),
        lambda run: _edit(run / "summary.json", status="partial"),
        lambda run: _edit(run / "summary.json", validation_matched=False),
        lambda run: _edit(run / "summary.json", coverage="bounded rehearsal; never a full cohort"),
        lambda run: _edit(run / "signed_cache/index.json", cohort_fingerprint="0"),
        lambda run: (run / "summary.json").unlink(),
        _edit_shard,
    ],
)
def test_incomplete_or_foreign_development_runs_are_refused(
    base, receipt, compiled, development, tmp_path, change
) -> None:
    change(development)
    with recorded_opens() as opened, pytest.raises(ValueError):
        _features(base, tmp_path / "run", compiled, receipt=receipt, development_dir=development)
    assert not (tmp_path / "run").exists()
    assert not [path for path in opened if str(base / "root/Gear") in path]


def test_a_generated_development_run_cannot_feed_transfer(base, receipt, compiled) -> None:
    payload = {**receipt.payload, "scope": TRANSFER, "evidence_kind": "measured"}
    with pytest.raises(IntegrityError, match="differs on scope"):
        require_development_features(
            base / "development",
            receipt=replace(receipt, payload=payload),
            identities=identities(),
            renderer_identity=compiled.identity,
        )


def test_refusals_come_before_any_dataset_file(base, receipt, compiled, tmp_path) -> None:
    ready = synthetic_evidence(receipt)
    for message, changes in (
        ("no reserved categories", {"scope": "development"}),
        ("no reserved categories", {"scope": "synthetic"}),
        ("missing or untyped", {"evidence": True}),
        ("no typed receipt", {"evidence": replace(ready, inputs=receipt.payload)}),
        ("no compatibility record", {"evidence": replace(ready, compatibility=None)}),
        ("renderer was selected for", {"scope": TRANSFER}),
        ("another version", {"identities": {**identities(), "lock_sha256": "0" * 64}}),
        ("another directory", {"root": tmp_path / "other"}),
    ):
        with recorded_opens() as opened, pytest.raises(ValueError, match=message):
            _features(base, tmp_path / "run", compiled, **{"evidence": ready, **changes})
        assert not [path for path in opened if str(base / "root") in path], message
        assert not (tmp_path / "run").exists()


def test_recorded_counts_are_checked_before_parity(base, receipt, compiled, tmp_path) -> None:
    counts = expected_counts()
    counts["gear"]["proposals"] += 1
    with pytest.raises(IntegrityError, match="gear inventory differs"):
        _features(base, tmp_path / "run", compiled, receipt=receipt, expected_counts=counts)
    assert not (tmp_path / "run/renderer_parity.json").exists()


def test_labels_need_the_evidence_of_their_features(base, receipt, compiled, tmp_path) -> None:
    options = {
        "scope": PLAN.scope,
        "root": base / "root",
        "features_dir": base / "features",
        "development_dir": base / "development",
        "output_dir": tmp_path / "labels",
        "specification": SPECIFICATION,
        "identities": identities(),
        "selection": compiled,
        "evidence": synthetic_evidence(receipt),
    }
    with pytest.raises(ScopeError, match="geometry record"):
        write_reserved_labels(**options)
    features = Path(shutil.copytree(base / "features", tmp_path / "features"))
    _edit(features / "summary.json", status="partial")
    with pytest.raises(IntegrityError, match="complete feature run"):
        write_reserved_labels(
            **{**options, "features_dir": features}, generated_geometry=GEOMETRY
        )
    _edit(features / "feature_preparation.json", compatibility_sha256="0" * 64)
    with pytest.raises(IntegrityError, match="other evidence"):
        write_reserved_labels(
            **{**options, "features_dir": features}, generated_geometry=GEOMETRY
        )
    assert not (tmp_path / "labels").exists()


@pytest.fixture
def transfer(base, tmp_path, monkeypatch) -> dict:
    """Generated files behind replaced trust anchors, to run the code of the real branch."""

    root = write_inputs(tmp_path / "transfer_root")
    disguise_as_extracted(root)
    build = _compiled(tmp_path / "attested", monkeypatch)
    trust_generated_parts(monkeypatch)
    parts = certified_parts()
    selection = activate_transfer_renderer(identities=identities(), **build)
    development = Path(shutil.copytree(base / "development", tmp_path / "development"))
    _edit(
        development / "run_manifest.json",
        scope="development",
        evidence_kind="measured",
        qualifies_real_run=True,
    )
    receipt = stored_receipt(root, tmp_path / "receipt", TRANSFER_PLAN, parts.compatibility)
    return {
        "scope": TRANSFER,
        "root": root,
        "development_dir": development,
        "selection": selection,
        "evidence": PreparationEvidence(
            compatibility=parts.compatibility,
            expected_compatibility=json.loads(json.dumps(parts.compatibility)),
            inputs=receipt,
            geometry=parts.geometry,
        ),
    }


def test_transfer_branch_runs_the_same_steps(base, transfer, tmp_path) -> None:
    run = tmp_path / "features"
    assert _features(base, run, **transfer)["status"] == "complete"
    parity = _json(run / "renderer_parity.json")
    assert parity["scope"] == TRANSFER and parity["result"]["passed"] is True
    name = "signed_cache/signed_tensors.npy"
    assert (run / name).read_bytes() == (base / "features" / name).read_bytes()
    result = write_reserved_labels(
        **transfer,
        features_dir=run,
        output_dir=tmp_path / "labels",
        specification=SPECIFICATION,
        identities=identities(),
    )
    assert result["categories"] == list(TRANSFER_PLAN.categories)
    rows = read_label_rows(tmp_path / "labels", plan=TRANSFER_PLAN)
    screw = [row for row in rows if row["category"] == "chrome_screw"]
    assert {row["axial_samples"] for row in screw if row["valid_transform"] == "True"} == {"410"}
    fold = consume_fold_cache(
        cache_dir=run / "signed_cache",
        cohort_dir=run / "cohort",
        label_store=tmp_path / "labels",
        camera_policy="gram",
        omitted_category="gear",
        plan=TRANSFER_PLAN,
        development=development_cache(transfer["development_dir"]),
    )
    assert fold["label_keys_match"] and len(fold["fitting_categories"]) == 6


def test_transfer_scope_alone_opens_nothing(base, transfer, tmp_path) -> None:
    selection = transfer["selection"]
    with recorded_opens() as opened:
        for changed in (replace(selection, attested=False), replace(selection, library_path=None)):
            with pytest.raises(ScopeError, match="attested compiled renderer"):
                ActiveRenderer(changed)
        with pytest.raises(IntegrityError, match="receipt and a preparation record"):
            ActiveRenderer(selection)
        with pytest.raises(ScopeError, match="verified inputs"):
            write_label_store(
                root=transfer["root"],
                inventory=synthetic_views(PLAN),
                admitted_keys=[],
                output_dir=tmp_path / "labels",
                plan=TRANSFER_PLAN,
                geometry=transfer["evidence"].geometry.payload,
                specification=SPECIFICATION,
            )
        with pytest.raises(LaunchBlocked, match="not certified|not the one bound"):
            broken = replace(transfer["evidence"].geometry, sha256="0" * 64)
            _features(
                base, tmp_path / "run",
                **{**transfer, "evidence": replace(transfer["evidence"], geometry=broken)},
            )
    assert not [path for path in opened if str(transfer["root"]) in path]
    assert not (tmp_path / "run").exists() and not (tmp_path / "labels").exists()


def test_finished_generated_features_do_not_open_the_launch(base, receipt) -> None:
    problems = transfer_launch_problems(
        specification=SPECIFICATION,
        lock_sha256=ACTIVE["lock_sha256"],
        compatibility=COMPATIBILITY,
        expected_compatibility=json.loads(json.dumps(COMPATIBILITY)),
        input_check=receipt.input_check,
        additional_scenes=receipt.additional_scenes,
        gates={},
        parity=_json(base / "features/renderer_parity.json"),
    )
    assert f"{PLAN.scope} parity cannot stand in for reserved parity" in problems
    assert "input check used other archive identities" in problems
    assert "outstanding gate: isolated_reconstruction" in problems

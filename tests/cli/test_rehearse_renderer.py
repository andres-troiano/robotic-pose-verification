"""Synthetic rehearsal through the real command, worker, shards, resume and assembly."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from pose_verification.cli import reconstruct_features
from pose_verification.cli.rehearse_renderer import main
from pose_verification.datasets.synthetic_scenes import (
    synthetic_census,
    verify_synthetic_tree,
    write_synthetic_tree,
)
from pose_verification.evaluation import renderer_dispatch, run_guard
from pose_verification.evaluation.cache_consume import consume_development_cache
from pose_verification.evaluation.reconcile_features import (
    compare_feature_ledger,
    compare_native_maps,
    compare_signed_caches,
)
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.renderer_dispatch import Rehearsal, RendererSelection
from pose_verification.rendering import qualification
from pose_verification.rendering.depth import RenderResult, render_depth

from feature_fixtures import install_stand_in_build, locked_identity_record, recorded_opens

pytestmark = pytest.mark.usefixtures("stand_in_identities")

LIBRARY = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")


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
native = pytest.mark.skipif(NATIVE_SKIP is not None, reason=str(NATIVE_SKIP))


def _rehearse(renderer: str, root: Path, output: Path, *extra: str, build=None) -> int:
    arguments = [
        "--renderer", renderer,
        "--root", str(root),
        "--output-dir", str(output),
        "--specification", "unused",
        "--lock", "unused",
        *extra,
    ]
    for name, path in (build or {}).items():
        arguments += [f"--{name.replace('_', '-')}", str(path)]
    return main(arguments)


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _contents(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """One uninterrupted Python run over the generated tree."""

    base = tmp_path_factory.mktemp("rehearsal")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reconstruct_features, "verify_locked_identities", locked_identity_record)
        assert _rehearse("python", base / "root", base / "clean") == 0
    return base


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A qualified stand-in whose native call can be altered. It proves orchestration only."""

    folder = tmp_path / "build"
    folder.mkdir()
    build = install_stand_in_build(folder, monkeypatch)
    monkeypatch.setattr(renderer_dispatch, "CompiledDepthLibrary", lambda path: path)
    monkeypatch.setattr(renderer_dispatch, "_image_path", lambda library: library)

    def install(render=render_depth) -> None:
        monkeypatch.setattr(
            renderer_dispatch,
            "render_depth_compiled",
            lambda mesh, pose, intrinsics, _library: render(mesh, pose, intrinsics),
        )

    install()
    return build, install


def test_python_rehearsal_passes_and_qualifies_nothing(reference) -> None:
    run = reference / "clean"
    validation = _json(run / "validation.json")
    assert validation["matched"] is True
    assert validation["census"]["observed"] == synthetic_census()
    manifest = _json(run / "run_manifest.json")
    assert manifest["evidence_kind"] == "synthetic" and manifest["qualifies_real_run"] is False
    assert manifest["renderer_identity"] == renderer_dispatch.PYTHON_IDENTITY
    assert not (run / "renderer_parity.json").exists()


def test_resumed_rehearsal_equals_the_clean_one_and_records_each_invocation(
    reference, tmp_path, monkeypatch
) -> None:
    run = tmp_path / "run"
    assert _rehearse("python", reference / "root", run, "--max-new-views", "7") == 0
    first = (run / "run_manifest.json").read_bytes()
    assert not (run / "cohort").exists()
    original = run_guard.code_hashes

    def rescheduled(workspace, relatives):
        name = "src/pose_verification/evaluation/reconstruction_schedule.py"
        return {**original(workspace, relatives), **({name: "0" * 64} if name in relatives else {})}

    monkeypatch.setattr(run_guard, "code_hashes", rescheduled)
    assert _rehearse("python", reference / "root", run, "--resume", "--workers", "2") == 0
    assert (run / "run_manifest.json").read_bytes() == first
    records = [_json(path) for path in sorted((run / "invocations").iterdir())]
    assert [record["execution"]["workers"] for record in records] == [1, 2]
    assert not any(records[0]["changed_since_first"].values())
    changed = records[1]["changed_since_first"]
    assert len(changed["scheduling"]) == 1
    assert changed["feature_affecting"] == changed["downstream"] == []
    _require_same_outputs(run, reference / "clean")


def test_feature_affecting_code_change_blocks_resume(reference, tmp_path, monkeypatch, capsys) -> None:
    run = Path(shutil.copytree(reference / "clean", tmp_path / "run"))
    before = _contents(run)
    original = run_guard.code_hashes

    def edited(workspace, relatives):
        name = "src/pose_verification/evaluation/renderer_dispatch.py"
        return {**original(workspace, relatives), **({name: "0" * 64} if name in relatives else {})}

    monkeypatch.setattr(run_guard, "code_hashes", edited)
    assert _rehearse("python", reference / "root", run, "--resume") == 1
    assert "scientific implementation differs" in capsys.readouterr().err
    assert _contents(run) == before


def test_fitting_labels_stay_in_their_category(reference, tmp_path) -> None:
    run = reference / "clean"
    labels = Path(shutil.copytree(run / "labels", tmp_path / "labels"))
    shutil.rmtree(labels / "zigzag")
    with recorded_opens() as opened:
        result = consume_development_cache(
            cache_dir=run / "signed_cache",
            cohort_dir=run / "cohort",
            label_store=labels,
            camera_policy="gram",
            fitting_category="tube_fitting",
            held_out_category="zigzag",
        )
    assert result["fitting_labels_loaded"] == result["n_fitting_keys"] > 0
    assert not [path for path in opened if "labels" in path and "zigzag" in path]


def test_real_tree_scope_and_observer_are_refused(reference, tmp_path, capsys) -> None:
    other = tmp_path / "real"
    other.mkdir()
    (other / "keep").write_text("x", encoding="utf-8")
    with recorded_opens() as opened:
        assert _rehearse("python", other, tmp_path / "run") == 1
    assert "not the generated synthetic tree" in capsys.readouterr().err
    assert [path for path in opened if str(other) in path] == []

    rehearsal = Rehearsal(selection=RendererSelection(), census={})
    base = ["--root", str(other), "--output-dir", str(tmp_path / "run")]
    base += ["--specification", "unused", "--lock", "unused"]
    for scope, extra in (("development", ["--skip-candidate"]), ("synthetic", [])):
        with recorded_opens() as opened:
            code = reconstruct_features.main(["--scope", scope, *base, *extra], rehearsal=rehearsal)
        assert code == 1 and [path for path in opened if str(other) in path] == []
    assert reconstruct_features.main(["--scope", "transfer", *base], rehearsal=rehearsal) == 1
    with pytest.raises(SystemExit):
        reconstruct_features.main(["--scope", "synthetic", *base, "--renderer", "compiled"])
    assert not (tmp_path / "run").exists()


def test_unqualified_build_stops_before_any_output(tmp_path, stand_in, capsys) -> None:
    build, _install = stand_in
    build["library"].write_bytes(b"another library")
    for selected in (build, {}):
        assert _rehearse("compiled", tmp_path / "root", tmp_path / "run", build=selected) == 1
        assert "QualificationError" in capsys.readouterr().err
    assert _rehearse("python", tmp_path / "root", tmp_path / "run", build=build) == 1
    assert not (tmp_path / "root").exists() and not (tmp_path / "run").exists()


def test_renderers_cannot_be_mixed_in_one_run(reference, tmp_path, stand_in, capsys) -> None:
    build, _install = stand_in
    run = Path(shutil.copytree(reference / "clean", tmp_path / "run"))
    before = _contents(run)
    assert _rehearse("compiled", reference / "root", run, "--resume", build=build) == 1
    assert "stored input identity differs on renderer" in capsys.readouterr().err
    assert _contents(run) == before


def _shifted(mesh, pose, intrinsics) -> RenderResult:
    result = render_depth(mesh, pose, intrinsics)
    depth = np.where(result.silhouette, result.depth_mm + 1e-9, 0.0)
    return RenderResult(depth, result.silhouette, result.skipped_nonpositive_triangles)


def _cropped(mesh, pose, intrinsics) -> RenderResult:
    result = render_depth(mesh, pose, intrinsics)
    return RenderResult(
        result.depth_mm[:-1], result.silhouette[:-1], result.skipped_nonpositive_triangles
    )


@pytest.mark.parametrize("render, check", [(_shifted, "depth"), (_cropped, "shape")])
def test_failed_parity_blocks_features_and_is_never_recomputed(
    reference, tmp_path, stand_in, capsys, render, check
) -> None:
    build, install = stand_in
    run = tmp_path / "run"
    install(render)
    assert _rehearse("compiled", reference / "root", run, build=build) == 1
    assert "renderer parity failed" in capsys.readouterr().err
    evidence = (run / "renderer_parity.json").read_bytes()
    assert json.loads(evidence)["result"]["first_divergence"]["check"] == check
    install()
    assert _rehearse("compiled", reference / "root", run, "--resume", build=build) == 1
    assert (run / "renderer_parity.json").read_bytes() == evidence
    assert not list((run / "shards").rglob("*.json")) and not (run / "cohort").exists()


def _drop(path: Path) -> None:
    path.unlink()


def _edit_result(path: Path) -> None:
    payload = _json(path)
    payload["comparisons"].pop()
    path.write_text(json.dumps(payload), encoding="utf-8")


def _rebind_renderer(path: Path) -> None:
    payload = _json(path)
    payload["renderer_identity"]["library_sha256"] = "0" * 64
    del payload["evidence_sha256"]
    payload["evidence_sha256"] = run_guard.fingerprint(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    "damage, message",
    [
        (_drop, "without their parity evidence"),
        (_edit_result, "changed after it was written"),
        (_rebind_renderer, "differs on renderer_identity"),
    ],
)
def test_resume_requires_intact_parity_evidence(
    reference, tmp_path, stand_in, capsys, damage, message
) -> None:
    build, _install = stand_in
    run = tmp_path / "run"
    arguments = ("compiled", reference / "root", run)
    assert _rehearse(*arguments, "--max-new-views", "3", build=build) == 0
    shards = _contents(run / "shards")
    damage(run / "renderer_parity.json")
    assert _rehearse(*arguments, "--resume", build=build) == 1
    assert message in capsys.readouterr().err
    assert _contents(run / "shards") == shards


def test_tampered_shard_stops_a_resumed_run(reference, tmp_path, capsys) -> None:
    run = Path(shutil.copytree(reference / "clean", tmp_path / "run"))
    target = next((run / "shards").rglob("candidates.csv"))
    target.write_bytes(target.read_bytes() + b"\n")
    assert _rehearse("python", reference / "root", run, "--resume") == 1
    assert "stale, conflicting or corrupt feature shard" in capsys.readouterr().err


def _require_same_outputs(run: Path, expected: Path) -> None:
    rows, wanted = (read_csv(path / "cohort" / "candidates.csv") for path in (run, expected))
    assert rows == wanted and compare_feature_ledger(rows, wanted)["exact"]
    sources = [_json(path / "cohort" / "view_sources.json") for path in (run, expected)]
    assert compare_native_maps(fresh_sources=sources[0], historical_sources=sources[1])["exact"]
    assert compare_signed_caches(run / "signed_cache", expected / "signed_cache")["exact"]
    labels = [_contents(path / "labels") for path in (run, expected)]
    assert labels[0] == labels[1]


@native
@pytest.mark.parametrize("workers", ["1", "2"])
def test_native_rehearsal_equals_the_python_reference(reference, tmp_path, workers) -> None:
    local = tmp_path / "local.json"
    record = qualification.expected_record(qualification.observe_host())
    local.write_text(json.dumps({**record, "operator_attestation": None}), encoding="utf-8")
    build = {
        "library": Path(LIBRARY),
        "build_record": Path(LIBRARY).with_name("compile.json"),
        "local_record": local,
    }
    root = tmp_path / "root"
    write_synthetic_tree(root)
    clean, resumed = tmp_path / "clean", tmp_path / "resumed"
    assert _rehearse("compiled", root, clean, "--workers", workers, build=build) == 0
    for extra in (("--max-new-views", "9"), ("--resume",)):
        assert _rehearse("compiled", root, resumed, "--workers", workers, *extra, build=build) == 0
    verify_synthetic_tree(root)
    for run in (clean, resumed):
        _require_same_outputs(run, reference / "clean")
        parity = _json(run / "renderer_parity.json")
        assert parity["result"]["passed"] and parity["native_calls"] == 51
        manifest = _json(run / "run_manifest.json")
        assert manifest["renderer_identity"]["library_sha256"] == run_guard.PILOT_LIBRARY_SHA256
        receipts = _json(run / "reconstruction_receipts.json")
        assert sum(item["native_calls"] for item in receipts if not item["reused"]) > 0
    receipts = _json(clean / "reconstruction_receipts.json")
    assert sum(item["native_calls"] for item in receipts) == synthetic_census()["valid_keys"]

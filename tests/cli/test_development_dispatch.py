"""Development dispatch and the bounded rehearsal, on synthetic scenes only."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import pytest

from pose_verification.cli import reconstruct_features
from pose_verification.evaluation.development import write_csv
from pose_verification.evaluation.feature_store import BOUNDED_COVERAGE
from pose_verification.evaluation.label_store import read_label_rows
from pose_verification.rendering import qualification

from feature_fixtures import (
    every_scene_views,
    install_stand_in_build,
    install_stand_in_renderer,
    locked_identity_record,
    recorded_opens,
    write_development_fixture,
)

pytestmark = pytest.mark.usefixtures("stand_in_identities")
LIBRARY = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")


@pytest.fixture
def root(tmp_path) -> Path:
    write_development_fixture(tmp_path / "root", every_scene_views())
    return tmp_path / "root"


@pytest.fixture
def build(tmp_path, monkeypatch) -> dict[str, Path]:
    folder = tmp_path / "build"
    folder.mkdir()
    install_stand_in_renderer(monkeypatch)
    return install_stand_in_build(folder, monkeypatch, attested_by="synthetic operator")


def _run(root: Path, output: Path, build: dict, *extra: str, scope: str = "development") -> int:
    arguments = [
        "--scope", scope, "--root", str(root), "--output-dir", str(output),
        "--specification", "unused", "--lock", "unused", "--workers", "1", *extra,
    ]
    for name, path in build.items():
        arguments += [f"--{name.replace('_', '-')}", str(path)]
    return reconstruct_features.main(arguments)


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _edit(path: Path, **changes) -> None:
    path.write_text(json.dumps({**_json(path), **changes}), encoding="utf-8")


def _no_attestation(build, _patch) -> None:
    _edit(build["local_record"], operator_attestation=None)


def _other_statement(build, _patch) -> None:
    _edit(build["local_record"], operator_attestation={"statement": "same model", "by": "x"})


def _other_binary(build, _patch) -> None:
    build["library"].write_bytes(b"another library")


def _other_host(_build, patch) -> None:
    host = {**qualification.observe_host(), "chip": "Apple M5"}
    patch.setattr(qualification, "observe_host", lambda: host)


def _other_runtime(_build, patch) -> None:
    host = {**qualification.observe_host(), "numpy": "another version"}
    patch.setattr(qualification, "observe_host", lambda: host)


def _other_source(_build, patch) -> None:
    original = qualification.packaged_hashes
    patch.setattr(
        qualification, "packaged_hashes", lambda names: {**original(names), "rendering/compiled.py": "0"}
    )


def _unverified_lock(_build, patch) -> None:
    patch.setattr(
        reconstruct_features,
        "verify_locked_identities",
        lambda **_paths: {**locked_identity_record(), "locked_sources_match": False},
    )


@pytest.mark.parametrize(
    "damage",
    [
        _no_attestation, _other_statement, _other_binary, _other_host, _other_runtime,
        _other_source, _unverified_lock,
    ],
)
def test_activation_fails_before_scene_access_or_output(
    root, build, tmp_path, monkeypatch, damage
) -> None:
    damage(build, monkeypatch)
    with recorded_opens() as opened:
        assert _run(root, tmp_path / "run", build) == 1
    assert not [path for path in opened if Path(path).is_relative_to(root)]
    assert not (tmp_path / "run").exists()


def test_scopes_and_builds_cannot_be_combined_otherwise(root, build, tmp_path, capsys) -> None:
    output = tmp_path / "run"
    assert _run(root, output, {}) == 1
    assert "requires --library" in capsys.readouterr().err
    assert _run(root, output, build, scope="synthetic") == 1
    assert "development scope only" in capsys.readouterr().err
    assert _run(root, output, build, scope="transfer") == 1
    assert _run(root, output, build, "--candidate-library", str(build["library"])) == 1
    assert _run(root, output, build, "--rehearse-views", "1") == 1
    assert "requires --historical-cohort" in capsys.readouterr().err
    assert not output.exists()


def test_each_valid_proposal_has_one_native_call(root, build, tmp_path) -> None:
    run = tmp_path / "run"
    assert _run(root, run, build, "--reconstruction-only") == 0
    receipts = _json(run / "reconstruction_receipts.json")
    assert sum(item["native_calls"] for item in receipts) == 37
    assert all(item["native_calls"] == item["n_valid"] for item in receipts)
    manifest = _json(run / "run_manifest.json")
    assert manifest["renderer_identity"]["library_sha256"] == (
        qualification.QUALIFICATION["library_sha256"]
    )


@pytest.fixture
def history(root, build, tmp_path) -> dict[str, Path]:
    run = tmp_path / "full"
    _run(root, run, build)
    cohort = Path(shutil.copytree(run / "cohort", tmp_path / "historical"))
    write_csv(cohort / "references.csv", read_label_rows(run / "labels"))
    return {"historical_cohort": cohort, "historical_cache": run / "signed_cache"}


def test_bounded_rehearsal_compares_its_views_and_is_never_a_full_cohort(
    root, build, history, tmp_path, capsys
) -> None:
    run = tmp_path / "bounded"
    inputs = {**build, **history}
    assert _run(root, run, inputs, "--rehearse-views", "3", "--max-new-views", "2") == 0
    assert not (run / "cohort").exists()
    assert _run(root, run, inputs, "--resume") == 1
    assert "stored input identity differs" in capsys.readouterr().err
    assert _run(root, run, inputs, "--rehearse-views", "3", "--resume") == 0
    validation, summary = _json(run / "validation.json"), _json(run / "summary.json")
    assert validation["matched"] is True
    assert validation["census"]["observed"]["listed_views"] == 6
    assert summary["status"] == "bounded_rehearsal_complete"
    assert summary["gates_marked_complete"] is summary["authorizes_outer_run"] is False
    assert _json(run / "cohort" / "cohort_manifest.json")["coverage"] == BOUNDED_COVERAGE
    assert _json(run / "run_manifest.json")["qualifies_real_run"] is False
    # Its cohort cannot serve as history for another run.
    assert _run(
        root, tmp_path / "next", {**build, **history, "historical_cohort": run / "cohort"}
    ) == 1
    assert "not a full cohort" in capsys.readouterr().err
    assert not (tmp_path / "next").exists()


def test_bounded_rehearsal_detects_a_changed_historical_value(root, build, history, tmp_path) -> None:
    path = history["historical_cohort"] / "references.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("True", "False"), encoding="utf-8")
    assert _run(root, tmp_path / "run", {**build, **history}, "--rehearse-views", "3") == 1


@pytest.mark.skipif(not LIBRARY, reason="compiled rasterizer library is not configured")
def test_qualified_library_runs_through_the_development_worker(root, tmp_path) -> None:
    library = Path(LIBRARY)
    record = library.with_name("compile.json")
    problems = qualification.build_problems(
        qualification.QUALIFICATION, library=library, build_record=record
    ) + qualification.host_problems(qualification.QUALIFICATION)
    if problems:
        pytest.skip("; ".join(problems))
    local = tmp_path / "local.json"
    local.write_text(
        json.dumps(
            {
                **qualification.expected_record(qualification.observe_host()),
                "operator_attestation": {
                    "statement": qualification.ATTESTATION, "by": "synthetic operator",
                },
            }
        ),
        encoding="utf-8",
    )
    build = {"library": library, "build_record": record, "local_record": local}
    assert _run(root, tmp_path / "run", build, "--reconstruction-only") == 0
    receipts = _json(tmp_path / "run" / "reconstruction_receipts.json")
    assert sum(item["native_calls"] for item in receipts) == 37

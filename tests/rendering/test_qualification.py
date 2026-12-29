from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from pose_verification.datasets.archives import sha256_file
from pose_verification.rendering import compiled, qualification
from pose_verification.rendering.qualification import (
    ATTESTATION,
    QualificationError,
    activation_problems,
    build_problems,
    expected_record,
    host_problems,
    observe_host,
    require_qualified_build,
    verify_build_history,
)

from feature_fixtures import STAND_IN_HOST, install_stand_in_build


@pytest.fixture
def build(tmp_path, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the guard must not load or compile a library")

    monkeypatch.setattr(compiled, "CDLL", refuse)
    monkeypatch.setattr(compiled.subprocess, "run", refuse)
    return install_stand_in_build(tmp_path, monkeypatch)


def _rewrite(path: Path, payload) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_matching_build_returns_its_identity_without_loading_or_writing(build, tmp_path) -> None:
    before = sorted(tmp_path.iterdir())
    identity = require_qualified_build(**build)
    assert identity["library_sha256"] == sha256_file(build["library"])
    assert identity["local_record_sha256"] == sha256_file(build["local_record"])
    assert sorted(tmp_path.iterdir()) == before


@pytest.mark.parametrize(
    "name, message",
    [
        ("library", "compiled library is missing"),
        ("build_record", "build record is missing"),
        ("local_record", "local qualification record is missing"),
    ],
)
def test_absent_evidence_is_refused(build, tmp_path, name, message) -> None:
    for value in (None, tmp_path / "absent"):
        with pytest.raises(QualificationError, match=message):
            require_qualified_build(**{**build, name: value})


def test_other_library_source_and_binding_are_refused(build, monkeypatch) -> None:
    build["library"].write_bytes(b"another library")
    with pytest.raises(QualificationError, match="library differs"):
        require_qualified_build(**build)
    for part, message in (("source", "source differs"), ("binding", "binding differs")):
        altered = copy.deepcopy(qualification.QUALIFICATION)
        altered[part]["sha256"] = "0" * 64
        monkeypatch.setattr(qualification, "QUALIFICATION", altered)
        with pytest.raises(QualificationError, match=message):
            require_qualified_build(**build)


def test_incomplete_or_different_build_record_is_refused(build) -> None:
    record = json.loads(build["build_record"].read_text(encoding="utf-8"))
    qualified = qualification.QUALIFICATION

    def problems(payload) -> list[str]:
        _rewrite(build["build_record"], payload)
        found = build_problems(
            qualified, library=build["library"], build_record=build["build_record"]
        )
        assert found[0] == "build record differs from the qualified record"
        return found[1:]

    for name in ("compiler", "compiler_version", "flags"):
        partial = copy.deepcopy(record)
        del partial["candidate"][name]
        assert problems(partial) == [f"build record is incomplete: {name}"]
    for name, reported in (
        ("architecture", "architecture"),
        ("candidate_library_sha256", "library_sha256"),
        ("candidate", "candidate"),
    ):
        partial = {key: value for key, value in record.items() if key != name}
        assert problems(partial) == [f"build record is incomplete: {reported}"]
    fast = copy.deepcopy(record)
    fast["candidate"]["flags"] = [*fast["candidate"]["flags"], "-ffast-math"]
    assert problems(fast) == ["build record differs on flags"]
    build["build_record"].write_text("{", encoding="utf-8")
    assert "build record is not valid JSON" in build_problems(
        qualified, library=build["library"], build_record=build["build_record"]
    )


@pytest.mark.parametrize(
    "name, value",
    [
        ("system", "Linux"),
        ("machine", "x86_64"),
        ("translated", True),
        ("chip", "Apple M4 Pro"),
        ("chip", None),
        ("translated", None),
        ("platform", "macOS-27.3-arm64-arm-64bit"),
        ("python", "3.13.1"),
    ],
)
def test_other_or_undetermined_host_is_refused(build, name, value) -> None:
    host = {**STAND_IN_HOST, name: value}
    with pytest.raises(QualificationError, match=f"host {name}"):
        require_qualified_build(**build, observed_host=host)


def test_architecture_alone_does_not_qualify_a_host() -> None:
    unknown = {**dict.fromkeys(STAND_IN_HOST), "machine": "arm64"}
    assert len(host_problems(qualification.QUALIFICATION, unknown)) == 5


def test_local_record_belongs_to_one_environment(build) -> None:
    # The required host fields still match, but the record was written for another OS build.
    with pytest.raises(QualificationError, match="does not describe this build and environment"):
        require_qualified_build(**build, observed_host={**STAND_IN_HOST, "os_build": "other"})
    record = json.loads(build["local_record"].read_text(encoding="utf-8"))
    _rewrite(build["local_record"], {**record, "source_link": "proved by the build record"})
    with pytest.raises(QualificationError, match="does not describe"):
        require_qualified_build(**build)


def test_activation_needs_the_operator_attestation() -> None:
    record = expected_record(STAND_IN_HOST)
    for attestation in (None, True, {"statement": "same architecture", "by": "x"}, {"by": "x"}):
        assert activation_problems({**record, "operator_attestation": attestation})
    signed = {"statement": ATTESTATION, "by": "operator"}
    assert activation_problems({**record, "operator_attestation": signed}) == []


def test_observed_host_holds_no_persistent_identifier() -> None:
    assert set(observe_host()) == set(STAND_IN_HOST)


@pytest.fixture
def history(build, tmp_path, monkeypatch):
    qualified = qualification.QUALIFICATION
    library = qualified["library_sha256"]
    source, binding = qualified["source"]["sha256"], qualified["binding"]["sha256"]
    payloads = {
        "pilot_manifest": {
            "candidate_library_sha256": library,
            "sources": {
                "triangle_depth.cpp": source,
                "depth.py": qualification.DEPTH_SHA256,
                "compiled.py": qualified["evidence"]["pilot_binding_sha256"],
            },
        },
        "development_manifest": {
            "candidate": {
                "library_sha256": library,
                "source_sha256": source,
                "binding_sha256": binding,
            },
            "environment": {"platform": qualified["host"]["platform"]},
        },
        "development_validation": {"n_compared_candidate": 27580, "n_candidate_mismatch": 0},
    }
    monkeypatch.setattr(qualification, "PILOT_LIBRARY_SHA256", library)
    paths = {}
    for name, payload in payloads.items():
        paths[name] = tmp_path / f"{name}.json"
        _rewrite(paths[name], payload)
        qualified["evidence"][f"{name}_sha256"] = sha256_file(paths[name])
    return {"library": build["library"], "build_record": build["build_record"], **paths}


def test_retrospective_record_separates_roles_and_keeps_the_limitation(history) -> None:
    before = {name: path.read_bytes() for name, path in history.items()}
    record = verify_build_history(**history)
    assert {name: path.read_bytes() for name, path in history.items()} == before
    assert record["roles"]["build_record"]["does_not_show"].startswith("the hash of the source")
    pilot = record["roles"]["pilot_manifest"]["recorded_binding_sha256"]
    assert pilot != record["roles"]["current_package"]["binding_sha256"]
    assert "does not prove which source" in record["source_link"]
    assert record["operator_attestation"] is None and activation_problems(record)
    assert verify_build_history(**history, attested_by="operator")["operator_attestation"]["by"]


@pytest.mark.parametrize(
    "name", ["pilot_manifest", "development_manifest", "development_validation"]
)
def test_changed_or_absent_history_is_refused(history, name) -> None:
    payload = json.loads(history[name].read_text(encoding="utf-8"))
    _rewrite(history[name], {**payload, "note": "edited"})
    with pytest.raises(QualificationError, match="differs from the original file"):
        verify_build_history(**history)
    history[name].unlink()
    with pytest.raises(QualificationError, match="missing or unreadable"):
        verify_build_history(**history)

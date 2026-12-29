from __future__ import annotations

import json
from pathlib import Path

import pytest

import pose_verification
from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation import run_guard
from pose_verification.protocol import freeze
from pose_verification.protocol.certification import rebind_geometry_certification
from pose_verification.protocol.specification import SPECIFICATION_FILE, packaged_specification

from evidence_fixtures import digest, geometry_source

WORKSPACE = Path(pose_verification.__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (WORKSPACE / "uv.lock").is_file(), reason="the package does not run from a source tree"
)


@pytest.fixture
def staged(tmp_path):
    design = tmp_path / "design.md"
    design.write_text("synthetic design\n", encoding="utf-8")
    specification = packaged_specification()
    geometry = rebind_geometry_certification(
        geometry_source(), digest(geometry_source()), specification
    )
    lock = freeze.build_lock(
        workspace=WORKSPACE,
        specification=specification,
        design_sha256=sha256_file(design),
        geometry_record=geometry,
        geometry_sha256=digest(geometry),
        structural_evidence={"preflight.json": "0" * 64},
    )
    return tmp_path, design, lock


def _verify(folder: Path, design: Path, lock: dict, **changes):
    path = folder / "lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    issuance = {**freeze.issuance_record(lock, sha256_file(path)), **changes}
    return run_guard.verify_locked_identities(
        workspace=WORKSPACE,
        specification_path=WORKSPACE / freeze.PACKAGE / "protocol" / SPECIFICATION_FILE,
        lock_path=path,
        design_path=design,
        issuance=issuance,
    )


def test_staged_lock_verifies_and_authorizes_nothing(staged) -> None:
    folder, design, lock = staged
    record = _verify(folder, design, lock)
    assert record["locked_sources_match"] is True and record["unlisted_sources"] == []
    assert lock["authorizes_outer_run"] is False
    assert "isolated_reconstruction" in lock["pending_requirements"]
    names = {name.removeprefix(f"{freeze.PACKAGE}/") for name in lock["source"]}
    assert {
        "cli/reconstruct_features.py",
        "evaluation/feature_store.py",
        "evaluation/feature_worker.py",
        "evaluation/renderer_dispatch.py",
        "evaluation/renderer_parity.py",
        "evaluation/run_guard.py",
        "protocol/launch.py",
        "protocol/structural_evidence.py",
        "rendering/compiled.py",
        "rendering/depth.py",
        "rendering/qualification.py",
        "rendering/triangle_depth.cpp",
    } <= names
    assert f"protocol/{freeze.ISSUANCE_FILE}" not in names


def test_changed_source_dependency_or_version_is_refused(staged) -> None:
    folder, design, lock = staged
    source = f"{freeze.PACKAGE}/rendering/compiled.py"
    for section, name, message in (
        ("source", source, "locked source hash conflict"),
        ("dependencies", "uv.lock", "dependency file differs"),
        ("dependencies", "installed", "installed versions differ"),
    ):
        altered = json.loads(json.dumps(lock))
        altered[section][name] = {} if name == "installed" else "0" * 64
        with pytest.raises(ValueError, match=message):
            _verify(folder, design, altered)


def test_added_source_is_reported(staged) -> None:
    _folder, _design, lock = staged
    name = f"{freeze.PACKAGE}/protocol/launch.py"
    del lock["source"][name]
    assert freeze.unlisted_sources(lock, WORKSPACE) == [name]


def test_wrong_design_lock_or_issuance_is_refused(staged) -> None:
    folder, design, lock = staged
    with pytest.raises(ValueError, match="lock SHA-256"):
        _verify(folder, design, lock, lock_sha256="0" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        _verify(folder, design, lock, specification_fingerprint="0" * 64)
    design.write_text("another design\n", encoding="utf-8")
    with pytest.raises(ValueError, match="design SHA-256"):
        _verify(folder, design, lock)


def test_staged_version_is_not_issued(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(freeze.resources, "files", lambda _package: tmp_path)
    with pytest.raises(freeze.LockError, match="has not been issued"):
        freeze.packaged_issuance()
    path = tmp_path / freeze.ISSUANCE_FILE
    path.write_text(json.dumps({"schema": freeze.ISSUANCE_SCHEMA, "version": 3}), encoding="utf-8")
    with pytest.raises(freeze.LockError, match="another specification version"):
        freeze.packaged_issuance()

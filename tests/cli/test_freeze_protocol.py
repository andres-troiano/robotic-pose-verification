"""Staging on synthetic evidence. Issuing is only tested up to its refusals."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

import pose_verification
from pose_verification.cli import check_transfer_launch, freeze_protocol
from pose_verification.protocol import structural_evidence as reuse

sys.path.insert(0, str(Path(__file__).parents[1] / "protocol"))
from evidence_fixtures import Case  # noqa: E402

WORKSPACE = Path(pose_verification.__file__).resolve().parents[2]
ISSUED = WORKSPACE / "src/pose_verification/protocol/issued_lock.json"
pytestmark = pytest.mark.skipif(
    not (WORKSPACE / "uv.lock").is_file(), reason="the package does not run from a source tree"
)


@pytest.fixture
def arguments(tmp_path) -> list[str]:
    design = tmp_path / "design.md"
    design.write_text("synthetic design\n", encoding="utf-8")
    (tmp_path / "preflight").mkdir()
    for name, record in Case().evidence().items():
        folder = tmp_path / "preflight" if name in reuse.PREFLIGHT_FILES else tmp_path
        (folder / name).write_text(json.dumps(record.payload), encoding="utf-8")
    return [
        "--workspace", str(WORKSPACE),
        "--design", str(design),
        "--preflight-dir", str(tmp_path / "preflight"),
        "--preflight-run-manifest", str(tmp_path / reuse.RUN_MANIFEST),
        "--original-geometry", str(tmp_path / reuse.GEOMETRY_RECORD),
        "--original-lock", str(tmp_path / reuse.ORIGINAL_LOCK),
    ]


def test_foreign_evidence_can_be_staged_but_stays_unverified(arguments, tmp_path, capsys) -> None:
    staged = tmp_path / "staged"
    before = ISSUED.read_bytes() if ISSUED.is_file() else None
    assert freeze_protocol.main(["stage", *arguments, "--output-dir", str(staged)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["state"] == "staged" and summary["authorizes_outer_run"] is False
    assert set(summary["structural_checks"].values()) == {reuse.UNVERIFIED}
    assert freeze_protocol.main(["stage", *arguments, "--output-dir", str(staged)]) == 1
    lock = json.loads((staged / "lock_manifest.json").read_text(encoding="utf-8"))
    lock["authorizes_outer_run"] = True
    (staged / "lock_manifest.json").write_text(json.dumps(lock), encoding="utf-8")
    capsys.readouterr()
    assert freeze_protocol.main(["issue", *arguments, "--staged-dir", str(staged)]) == 1
    assert "lock_manifest.json" in capsys.readouterr().err
    assert (ISSUED.read_bytes() if ISSUED.is_file() else None) == before


def test_launch_check_blocks_a_lock_that_is_not_the_issued_one(arguments, tmp_path, capsys) -> None:
    staged = tmp_path / "staged"
    assert freeze_protocol.main(["stage", *arguments, "--output-dir", str(staged)]) == 0
    capsys.readouterr()
    assert check_transfer_launch.main([*arguments, "--protocol-dir", str(staged)]) == 1
    assert json.loads(capsys.readouterr().out)["launch_allowed"] is False

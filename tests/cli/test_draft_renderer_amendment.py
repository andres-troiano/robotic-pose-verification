from __future__ import annotations

import json

import pytest

from pose_verification.cli import plan_transfer
from pose_verification.cli.draft_renderer_amendment import main
from pose_verification.protocol.specification import packaged_specification


@pytest.fixture
def specification(tmp_path):
    path = tmp_path / "specification.json"
    path.write_text(json.dumps(packaged_specification()), encoding="utf-8")
    return path


def test_command_writes_a_reproducible_inactive_draft(specification, tmp_path, capsys) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    base = ["--specification", str(specification)]
    assert main([*base, "--output-dir", str(first)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["runnable"] is False and summary["local_build"] == "not requested"
    assert main([*base, "--output-dir", str(second)]) == 0
    for name in ("draft.json", "specification_diff.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert main([*base, "--output-dir", str(first)]) == 1
    assert main([*base, "--check", str(first / "draft.json")]) == 0

    draft = json.loads((first / "draft.json").read_text(encoding="utf-8"))
    assert str(tmp_path) not in json.dumps(draft) and "/Users/" not in json.dumps(draft)
    draft["proposed"]["uncertainty"]["seed"] = 1
    (first / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
    capsys.readouterr()
    assert main([*base, "--check", str(first / "draft.json")]) == 1
    assert "unrelated change: modified uncertainty.seed" in capsys.readouterr().err


def test_command_withholds_an_unverified_build_and_still_writes_the_draft(
    specification, tmp_path, capsys
) -> None:
    library = tmp_path / "library.bin"
    library.write_bytes(b"unqualified")
    output = tmp_path / "draft"
    code = main(
        ["--specification", str(specification), "--output-dir", str(output), "--library", str(library)]
    )
    summary = json.loads(capsys.readouterr().out)
    assert code == 1 and summary["local_build"] == "withheld"
    assert "compiled library differs from the qualified library" in summary["build_problems"]
    assert "build record is missing" in summary["build_problems"]
    assert (output / "draft.json").is_file()


def test_stored_draft_cannot_be_planned(specification, tmp_path, capsys) -> None:
    output = tmp_path / "draft"
    assert main(["--specification", str(specification), "--output-dir", str(output)]) == 0
    draft = json.loads((output / "draft.json").read_text(encoding="utf-8"))
    proposed = tmp_path / "proposed.json"
    proposed.write_text(json.dumps(draft["proposed"]), encoding="utf-8")
    for path in (output / "draft.json", proposed):
        assert plan_transfer.main(["--specification", str(path)]) == 1
        assert main(["--specification", str(path), "--output-dir", str(tmp_path / "again")]) == 1
    assert not (tmp_path / "again").exists()

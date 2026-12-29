"""Negative controls: the tests themselves cannot reach local datasets or stored outputs."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

import sitecustomize

ACTIONS = {
    "open": lambda path: open(path, encoding="utf-8"),
    "read": lambda path: path.read_bytes(),
    "stat": lambda path: path.is_file(),
    "lstat": lambda path: path.is_symlink(),
    "list": lambda path: os.listdir(path),
    "iterate": lambda path: list(path.iterdir()),
    "glob": lambda path: list(path.glob("*")),
}


@pytest.mark.parametrize("folder", ["data", "artifacts", "DATA"])
@pytest.mark.parametrize("action", list(ACTIONS))
def test_private_folders_are_refused_even_if_they_are_absent(pytestconfig, folder, action) -> None:
    with pytest.raises(sitecustomize.ForbiddenDataAccess):
        ACTIONS[action](pytestconfig.rootpath / folder / "robi")


def test_subprocesses_inherit_the_guard(pytestconfig) -> None:
    code = "import sys; open(sys.argv[1])"
    result = subprocess.run(
        [sys.executable, "-c", code, str(pytestconfig.rootpath / "data" / "robi" / "list.txt")],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "ForbiddenDataAccess" in result.stderr


def test_other_paths_stay_available(tmp_path: Path) -> None:
    (tmp_path / "data").write_text("x", encoding="utf-8")
    assert (tmp_path / "data").read_text(encoding="utf-8") == "x"

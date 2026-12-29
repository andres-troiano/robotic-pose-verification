"""Run the real lock command inside a copied package, on generated evidence.

Usage: ``python lock_command_driver.py FOLDER COMMAND [ARGUMENT ...]``. Two anchors describe
real files and are replaced: the origin of the structural evidence and the qualified build.
``LOCK_COMMAND_FAULT`` kills the process at one point, without any cleanup.
"""

from __future__ import annotations

from functools import partial
import json
import os
from pathlib import Path
import sys

import pytest

TESTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TESTS / "protocol"), str(TESTS / "evaluation")]

from pose_verification.cli import freeze_protocol  # noqa: E402
from pose_verification.protocol import structural_evidence as reuse  # noqa: E402
from pose_verification.protocol import succession  # noqa: E402

from evidence_fixtures import digest  # noqa: E402
from feature_fixtures import install_stand_in_build  # noqa: E402

FAULTS = ("history", "before exchange", "after exchange")


def _die_at(fault: str) -> None:
    replace = os.replace

    def killed_replace(source, target):
        if fault == "after exchange":
            replace(source, target)
        os._exit(9)

    def killed_rename(self, target):
        os._exit(9)

    if fault == "history":
        Path.rename = killed_rename
    else:
        succession.os.replace = killed_replace


def main(folder: Path, arguments: list[str]) -> int:
    records = {
        name: digest(json.loads((folder / "evidence" / name).read_text(encoding="utf-8")))
        for name in (reuse.ORIGINAL_LOCK, reuse.RUN_MANIFEST)
    }
    freeze_protocol.build_compatibility_record = partial(
        reuse.build_compatibility_record,
        origin=reuse.Origin(records[reuse.ORIGINAL_LOCK], records[reuse.RUN_MANIFEST]),
    )
    build = folder / f"build-{os.getpid()}"
    build.mkdir()
    attested = os.environ.get("LOCK_COMMAND_UNATTESTED") is None
    paths = install_stand_in_build(
        build, pytest.MonkeyPatch(), attested_by="generated test" if attested else None
    )
    if arguments[0] == "replace":
        for name, path in paths.items():
            arguments += [f"--{name.replace('_', '-')}", str(path)]
    fault = os.environ.get("LOCK_COMMAND_FAULT")
    if fault:
        _die_at(fault)
    return freeze_protocol.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))

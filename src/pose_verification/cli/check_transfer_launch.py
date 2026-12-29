"""List what still blocks transfer. Reads stored records only and never starts a run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pose_verification.cli.freeze_protocol import (
    COMPATIBILITY_FILE,
    GEOMETRY_FILE,
    LOCK_FILE,
    add_evidence_arguments,
    original_evidence,
)
from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation.run_guard import verify_locked_identities
from pose_verification.protocol.freeze import PACKAGE
from pose_verification.protocol.launch import transfer_launch_problems
from pose_verification.protocol.specification import SPECIFICATION_FILE, load_specification
from pose_verification.protocol.structural_evidence import build_compatibility_record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True, help="issued lock and records")
    add_evidence_arguments(parser)
    args = parser.parse_args(argv)
    try:
        problems = _problems(args)
    except (OSError, ValueError) as exc:
        problems = [str(exc)]
    print(json.dumps({"launch_allowed": not problems, "problems": problems}, indent=2))
    if problems:
        print("transfer is blocked", file=sys.stderr)
    return 1 if problems else 0


def _problems(args: argparse.Namespace) -> list[str]:
    specification_path = args.workspace / PACKAGE / "protocol" / SPECIFICATION_FILE
    lock_path = args.protocol_dir / LOCK_FILE
    geometry_path = args.protocol_dir / GEOMETRY_FILE
    identities = verify_locked_identities(
        workspace=args.workspace,
        specification_path=specification_path,
        lock_path=lock_path,
        design_path=args.design,
    )
    specification = load_specification(specification_path)
    stored = args.protocol_dir / COMPATIBILITY_FILE
    expected = build_compatibility_record(
        original_evidence(args),
        specification=specification,
        lock=_read(lock_path),
        lock_sha256=identities["lock_sha256"],
        geometry_record=_read(geometry_path),
        geometry_sha256=sha256_file(geometry_path),
    )
    return transfer_launch_problems(
        specification=specification,
        lock_sha256=identities["lock_sha256"],
        compatibility=_read(stored) if stored.is_file() else None,
        expected_compatibility=json.loads(json.dumps(expected)),
        unlisted_sources=identities["unlisted_sources"],
    )


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())

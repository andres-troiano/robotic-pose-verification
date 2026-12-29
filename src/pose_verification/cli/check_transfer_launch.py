"""List what still blocks transfer. Reads stored records only and never starts a run."""

from __future__ import annotations

import argparse
import json
import sys

from pose_verification.cli.issued_evidence import add_issued_arguments, read_issued_evidence
from pose_verification.protocol.launch import transfer_launch_problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_issued_arguments(parser)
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
    issued = read_issued_evidence(args)
    return transfer_launch_problems(
        specification=issued.specification,
        lock_sha256=issued.identities["lock_sha256"],
        compatibility=issued.compatibility,
        expected_compatibility=issued.expected_compatibility,
        unlisted_sources=issued.identities["unlisted_sources"],
    )


if __name__ == "__main__":
    raise SystemExit(main())

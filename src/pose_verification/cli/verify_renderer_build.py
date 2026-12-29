"""Write a retrospective record of the existing compiled rasterizer build on this machine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pose_verification.preprocessing.storage import write_json_once
from pose_verification.rendering.qualification import (
    ATTESTATION,
    activation_problems,
    verify_build_history,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-check the original build evidence and describe this host. Nothing is compiled "
            "or loaded, the original files are not changed and no run is authorized."
        )
    )
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--build-record", required=True, type=Path)
    parser.add_argument("--pilot-manifest", required=True, type=Path)
    parser.add_argument("--development-manifest", required=True, type=Path)
    parser.add_argument("--development-validation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--attested-by",
        default=None,
        help=f"only the operator may give a name here, to declare: {ATTESTATION}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError(f"refusing to overwrite {args.output}")
        record = verify_build_history(
            library=args.library,
            build_record=args.build_record,
            pilot_manifest=args.pilot_manifest,
            development_manifest=args.development_manifest,
            development_validation=args.development_validation,
            attested_by=args.attested_by,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json_once(args.output, record)
    except (ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"record": str(args.output), "missing": activation_problems(record)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

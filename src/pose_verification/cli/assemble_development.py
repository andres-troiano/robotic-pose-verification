"""Assemble a verified development cohort from reconstruction shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pose_verification.datasets.cohort import assemble_development_cohort
from pose_verification.datasets.robi_inventory import listed_development_inventory
from pose_verification.geometry.transforms import CAMERA_POLICIES, camera_policy_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Assemble a development cohort from verified shards. "
            "The camera policy must be named explicitly."
        )
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--camera-policy",
        required=True,
        choices=CAMERA_POLICIES,
    )
    parser.add_argument(
        "--source-dir",
        required=True,
        action="append",
        type=Path,
        help="Reconstruction directory that holds verified per-view shards.",
    )
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        print(f"refusing to overwrite {args.output_dir}", file=sys.stderr)
        return 1
    try:
        camera_policy = camera_policy_name(args.camera_policy)
        inventory = listed_development_inventory(args.root)
        manifest = assemble_development_cohort(
            root=args.root,
            inventory=inventory,
            source_dirs=args.source_dir,
            output_dir=args.output_dir,
            camera_policy=camera_policy,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps({"fingerprint": manifest["fingerprint"], "census": manifest["census"]}, indent=2))
    print(f"wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

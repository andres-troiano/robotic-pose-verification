"""Lock and run the paired signed and unsigned development comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

from pose_verification.evaluation.spatial_verifiers import (
    lock_spatial_comparison,
    run_locked_spatial_comparison,
)
from pose_verification.geometry.transforms import CAMERA_POLICIES, camera_policy_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fit paired signed and unsigned spatial verifiers on one development "
            "category and score the other. Predictions are frozen before target "
            "labels are joined."
        )
    )
    parser.add_argument("--cohort-dir", required=True, type=Path)
    parser.add_argument("--baseline-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--camera-policy",
        required=True,
        choices=CAMERA_POLICIES,
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        camera_policy = camera_policy_name(args.camera_policy)
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            locked = args.output_dir / "locked_config.json"
            if not locked.is_file():
                print(f"refusing to overwrite {args.output_dir}", file=sys.stderr)
                return 1
        lock_spatial_comparison(
            cohort_dir=args.cohort_dir,
            baseline_dir=args.baseline_dir,
            output_dir=args.output_dir,
            camera_policy=camera_policy,
        )
        summary = run_locked_spatial_comparison(
            cohort_dir=args.cohort_dir,
            baseline_dir=args.baseline_dir,
            output_dir=args.output_dir,
            camera_policy=camera_policy,
        )
        usage = resource.getrusage(resource.RUSAGE_SELF)
        footprint = _disk_footprint(args.output_dir)
        resources = {
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": int(usage.ru_maxrss),
            "disk_bytes": footprint,
        }
        (args.output_dir / "resources.json").write_text(
            json.dumps(resources, indent=2) + "\n",
            encoding="utf-8",
        )
        _write_hashes(args.output_dir)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "fingerprint": summary["cohort_fingerprint"],
                "contrasts": summary["equal_direction_mean"]["contrasts"],
                "fits": sorted(summary["fits"]),
            },
            indent=2,
        )
    )
    print(f"wrote {args.output_dir}")
    return 0


def _disk_footprint(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _write_hashes(output_dir: Path) -> None:
    records = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "hashes.json":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            records[str(path.relative_to(output_dir))] = digest
    (output_dir / "hashes.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())

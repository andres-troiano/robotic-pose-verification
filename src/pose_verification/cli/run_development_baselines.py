"""Lock and run the bidirectional development baseline comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from pose_verification.evaluation.development_baselines import (
    lock_development_comparison,
    run_locked_development_baselines,
)
from pose_verification.geometry.transforms import CAMERA_POLICIES, camera_policy_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fit constant, isotonic and fraction baselines on one development "
            "category and score the other. Predictions are frozen before "
            "target labels are joined."
        )
    )
    parser.add_argument("--cohort-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--camera-policy",
        required=True,
        choices=CAMERA_POLICIES,
    )
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        print(f"refusing to overwrite {args.output_dir}", file=sys.stderr)
        return 1
    try:
        camera_policy = camera_policy_name(args.camera_policy)
        lock_development_comparison(
            cohort_dir=args.cohort_dir,
            output_dir=args.output_dir,
            camera_policy=camera_policy,
        )
        summary = run_locked_development_baselines(
            cohort_dir=args.cohort_dir,
            output_dir=args.output_dir,
            camera_policy=camera_policy,
        )
        _write_hashes(args.output_dir)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "fingerprint": summary["cohort_fingerprint"],
                "always_forward": summary["always_forward_reconciliation"],
            },
            indent=2,
        )
    )
    print(f"wrote {args.output_dir}")
    return 0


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

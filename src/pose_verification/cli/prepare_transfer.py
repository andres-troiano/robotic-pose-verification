"""Prepare reserved features, or their labels, under the issued lock.

Both stages need an input receipt and a finished development run. Neither starts an
outer fold, reports an outcome or marks a gate complete.
"""

from __future__ import annotations

from pose_verification.thread_limits import apply_thread_limits

apply_thread_limits()

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

from pose_verification.cli.issued_evidence import (  # noqa: E402
    add_prepared_arguments,
    prepared_options,
    read_issued_evidence,
)
from pose_verification.evaluation.reserved_features import (  # noqa: E402
    prepare_reserved_features,
    specification_counts,
    write_reserved_labels,
)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"transfer preparation stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    features = commands.add_parser("features", help="compare renderers, then build one signed cache")
    labels = commands.add_parser("labels", help="label a finished feature run in a new store")
    for command in (features, labels):
        add_prepared_arguments(command)
    features.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    features.add_argument("--resume", action="store_true")
    features.add_argument("--max-new-views", type=int, default=None)
    features.add_argument("--time-budget-seconds", type=float, default=None)
    labels.add_argument("--features-dir", type=Path, required=True)
    return parser


def _run(args: argparse.Namespace) -> dict[str, object]:
    issued = read_issued_evidence(args)
    common = {**prepared_options(args, issued), "output_dir": args.output_dir}
    if args.command == "labels":
        return write_reserved_labels(**common, features_dir=args.features_dir)
    return prepare_reserved_features(
        **common,
        workspace=args.workspace.resolve(),
        expected_counts=specification_counts(issued.specification),
        workers=args.workers,
        resume=args.resume,
        max_new_views=args.max_new_views,
        time_budget_seconds=args.time_budget_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())

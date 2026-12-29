"""Derive the transfer gates, or run the five folds up to sealed predictions.

``gates`` checks finished features and writes two records for review. It opens no label.
``run`` derives the same records again, asks for launch permission and then fits, scores
and seals. It computes no outcome, and evaluation is a separate step.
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
from pose_verification.evaluation.preparation_gates import (  # noqa: E402
    derive_prepared_transfer,
    read_gate_records,
    write_gate_records,
)
from pose_verification.evaluation.transfer_run import run_transfer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"transfer stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("transfer interrupted; completed units are kept", file=sys.stderr)
        return 130
    print(json.dumps(result, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gates = commands.add_parser("gates", help="derive both gate records from finished features")
    run = commands.add_parser("run", help="fit, score and seal the five folds")
    for command in (gates, run):
        add_prepared_arguments(command)
        command.add_argument("--features-dir", type=Path, required=True)
    run.add_argument("--labels-dir", type=Path, required=True)
    run.add_argument("--gates-dir", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-new-pairs", type=int, default=None, help="stop after this many new pairs")
    return parser


def _run(args: argparse.Namespace) -> dict[str, object]:
    options = prepared_options(args, read_issued_evidence(args))
    if args.command == "gates":
        for source in (args.root, args.features_dir, args.development_dir):
            if args.output_dir.resolve().is_relative_to(source.resolve()):
                raise ValueError("gate records must be outside the input directories")
        prepared = derive_prepared_transfer(**options, features_dir=args.features_dir)
        return {"records": write_gate_records(args.output_dir, prepared.gates)}
    return run_transfer(
        **options,
        features_dir=args.features_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        gates=read_gate_records(args.gates_dir),
        resume=args.resume,
        max_new_pairs=args.max_new_pairs,
    )


if __name__ == "__main__":
    raise SystemExit(main())

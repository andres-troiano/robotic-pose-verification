"""Compare all extracted inputs with their archives and store one receipt.

This reads file bytes, including annotations, and computes no pose, label or score. The
receipt permits no model execution. Nothing is written unless every check succeeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pose_verification.cli.issued_evidence import add_issued_arguments, read_issued_evidence
from pose_verification.datasets.category_plan import TRANSFER, category_plan
from pose_verification.protocol.input_verification import (
    active_version,
    recorded_anchors,
    verification_prerequisites,
    verify_inputs,
    write_input_receipt,
)
from pose_verification.protocol.launch import LaunchBlocked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_issued_arguments(parser)
    parser.add_argument("--root", type=Path, required=True, help="extracted dataset")
    parser.add_argument("--output-dir", type=Path, required=True, help="new private directory")
    args = parser.parse_args(argv)
    try:
        report = _verify(args)
    except (OSError, ValueError) as exc:
        print(f"input verification stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "verified" else 1


def _verify(args: argparse.Namespace) -> dict[str, object]:
    issued = read_issued_evidence(args)
    problems = verification_prerequisites(
        specification=issued.specification,
        identities=issued.identities,
        compatibility=issued.compatibility,
        expected_compatibility=issued.expected_compatibility,
        geometry=issued.geometry,
    )
    if problems:
        raise LaunchBlocked("; ".join(problems))
    output_dir = args.output_dir.resolve()
    if output_dir.exists() or not output_dir.parent.is_dir():
        raise ValueError("the output directory must be new, inside an existing directory")
    if output_dir.is_relative_to(args.root.resolve()):
        raise ValueError("the output directory must be outside the dataset")
    report, receipt = verify_inputs(
        args.root,
        category_plan(TRANSFER),
        anchors=recorded_anchors(
            issued.specification, issued.compatibility, issued.geometry.payload
        ),
        active=active_version(issued.specification, issued.identities),
        compatibility=issued.compatibility,
    )
    if receipt is None:
        return {**report, "receipt": None}
    return {
        **report,
        "receipt": str(write_input_receipt(output_dir, receipt)),
        "receipt_sha256": receipt["receipt_sha256"],
    }


if __name__ == "__main__":
    raise SystemExit(main())

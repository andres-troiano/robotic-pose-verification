"""Read the issued version and the stored evidence that the transfer commands share."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path

from pose_verification.cli.freeze_protocol import (
    COMPATIBILITY_FILE,
    GEOMETRY_FILE,
    LOCK_FILE,
    add_evidence_arguments,
    original_evidence,
)
from pose_verification.datasets.category_plan import TRANSFER
from pose_verification.datasets.input_receipt import load_input_receipt
from pose_verification.evaluation.renderer_dispatch import activate_transfer_renderer
from pose_verification.evaluation.run_guard import verify_locked_identities
from pose_verification.protocol.freeze import PACKAGE
from pose_verification.protocol.original_run_timing import timing_problems
from pose_verification.protocol.preparation import PreparationEvidence
from pose_verification.protocol.specification import SPECIFICATION_FILE, load_specification
from pose_verification.protocol.structural_evidence import (
    StoredRecord,
    build_compatibility_record,
    read_record,
)


@dataclass(frozen=True)
class IssuedEvidence:
    specification: Mapping[str, object]
    identities: Mapping[str, object]
    compatibility: Mapping[str, object] | None
    expected_compatibility: Mapping[str, object]
    geometry: StoredRecord


def add_issued_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True, help="issued lock and records")
    add_evidence_arguments(parser)


def read_issued_evidence(args: argparse.Namespace) -> IssuedEvidence:
    """Verify the lock first, then derive the compatibility record again. No dataset is read."""

    specification_path = args.workspace / PACKAGE / "protocol" / SPECIFICATION_FILE
    lock_path = args.protocol_dir / LOCK_FILE
    identities = verify_locked_identities(
        workspace=args.workspace,
        specification_path=specification_path,
        lock_path=lock_path,
        design_path=args.design,
    )
    specification = load_specification(specification_path)
    evidence = original_evidence(args)
    if problems := timing_problems(evidence):
        raise ValueError("; ".join(problems))
    geometry = read_record(args.protocol_dir / GEOMETRY_FILE)
    if geometry.payload is None:
        raise ValueError("the certified geometry record is missing or unreadable")
    expected = build_compatibility_record(
        evidence,
        specification=specification,
        lock=json.loads(lock_path.read_text(encoding="utf-8")),
        lock_sha256=identities["lock_sha256"],
        geometry_record=geometry.payload,
        geometry_sha256=geometry.sha256,
    )
    return IssuedEvidence(
        specification=specification,
        identities=identities,
        compatibility=read_record(args.protocol_dir / COMPATIBILITY_FILE).payload,
        expected_compatibility=json.loads(json.dumps(expected)),
        geometry=geometry,
    )


def add_prepared_arguments(parser: argparse.ArgumentParser) -> None:
    """Add what every stage after the input verification needs."""

    add_issued_arguments(parser)
    parser.add_argument("--root", type=Path, required=True, help="extracted dataset")
    parser.add_argument("--input-receipt", type=Path, required=True)
    parser.add_argument("--development-dir", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--build-record", type=Path, required=True)
    parser.add_argument("--local-record", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)


def prepared_options(args: argparse.Namespace, issued: IssuedEvidence) -> dict[str, object]:
    """Activate the attested renderer, then load the receipt. Transfer is the only scope."""

    return {
        "scope": TRANSFER,
        "root": args.root,
        "development_dir": args.development_dir,
        "specification": issued.specification,
        "identities": issued.identities,
        "selection": activate_transfer_renderer(
            identities=issued.identities,
            library=args.library,
            build_record=args.build_record,
            local_record=args.local_record,
        ),
        "evidence": PreparationEvidence(
            compatibility=issued.compatibility,
            expected_compatibility=issued.expected_compatibility,
            inputs=load_input_receipt(args.input_receipt),
            geometry=issued.geometry,
        ),
    }

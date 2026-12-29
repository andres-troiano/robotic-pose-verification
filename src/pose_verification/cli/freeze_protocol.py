"""Stage the lock of the active specification, or issue a staged lock once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation.run_guard import verify_locked_identities
from pose_verification.protocol.certification import rebind_geometry_certification
from pose_verification.protocol.freeze import (
    ISSUANCE_FILE,
    PACKAGE,
    build_lock,
    issuance_record,
)
from pose_verification.protocol.specification import SPECIFICATION_FILE, load_specification
from pose_verification.protocol.structural_evidence import (
    build_compatibility_record,
    evidence_digests,
    read_original_evidence,
)

LOCK_FILE = "lock_manifest.json"
GEOMETRY_FILE = "geometry_certification.json"
COMPATIBILITY_FILE = "structural_evidence.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage", help="write a candidate into a new directory")
    issue = commands.add_parser("issue", help="record a verified candidate as the issued lock")
    for command in (stage, issue):
        command.add_argument("--workspace", type=Path, default=Path("."))
        command.add_argument("--design", type=Path, required=True)
        add_evidence_arguments(command)
    stage.add_argument("--output-dir", type=Path, required=True)
    issue.add_argument("--staged-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = _stage(args) if args.command == "stage" else _issue(args)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def add_evidence_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preflight-dir", type=Path, required=True, help="original outputs")
    parser.add_argument("--preflight-run-manifest", type=Path, required=True)
    parser.add_argument("--original-geometry", type=Path, required=True)
    parser.add_argument("--original-lock", type=Path, required=True)


def original_evidence(args: argparse.Namespace):
    return read_original_evidence(
        preflight_dir=args.preflight_dir,
        run_manifest=args.preflight_run_manifest,
        geometry_record=args.original_geometry,
        original_lock=args.original_lock,
    )


def _specification_path(workspace: Path) -> Path:
    return workspace / PACKAGE / "protocol" / SPECIFICATION_FILE


def _derive(args: argparse.Namespace, geometry_sha256: str | None = None):
    """Derive the geometry record and, once its file hash is known, the lock."""

    specification = load_specification(_specification_path(args.workspace))
    evidence = original_evidence(args)
    digests = evidence_digests(evidence)
    source = evidence["geometry_certification.json"]
    geometry = rebind_geometry_certification(source.payload, source.sha256, specification)
    if geometry_sha256 is None:
        return specification, evidence, geometry, None
    lock = build_lock(
        workspace=args.workspace,
        specification=specification,
        design_sha256=sha256_file(args.design),
        geometry_record=geometry,
        geometry_sha256=geometry_sha256,
        structural_evidence=digests,
    )
    return specification, evidence, geometry, lock


def _compatibility(specification, evidence, geometry, lock, folder: Path) -> dict[str, object]:
    return build_compatibility_record(
        evidence,
        specification=specification,
        lock=lock,
        lock_sha256=sha256_file(folder / LOCK_FILE),
        geometry_record=geometry,
        geometry_sha256=sha256_file(folder / GEOMETRY_FILE),
    )


def _stage(args: argparse.Namespace) -> dict[str, object]:
    _specification, _evidence, geometry, _ = _derive(args)
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=False)
    _write_new(folder / GEOMETRY_FILE, geometry)
    specification, evidence, geometry, lock = _derive(args, sha256_file(folder / GEOMETRY_FILE))
    _write_new(folder / LOCK_FILE, lock)
    record = _compatibility(specification, evidence, geometry, lock, folder)
    _write_new(folder / COMPATIBILITY_FILE, record)
    return {"state": "staged", **_summary(folder, lock, record)}


def _issue(args: argparse.Namespace) -> dict[str, object]:
    folder = args.staged_dir
    stored = {
        name: json.loads((folder / name).read_text(encoding="utf-8"))
        for name in (GEOMETRY_FILE, LOCK_FILE, COMPATIBILITY_FILE)
    }
    specification, evidence, geometry, lock = _derive(args, sha256_file(folder / GEOMETRY_FILE))
    record = _compatibility(specification, evidence, geometry, lock, folder)
    for name, derived in zip(stored, (geometry, lock, record), strict=True):
        if stored[name] != json.loads(json.dumps(derived)):
            raise ValueError(f"staged file is not what the current tree and evidence give: {name}")
    issuance = issuance_record(lock, sha256_file(folder / LOCK_FILE))
    verify_locked_identities(
        workspace=args.workspace,
        specification_path=_specification_path(args.workspace),
        lock_path=folder / LOCK_FILE,
        design_path=args.design,
        issuance=issuance,
    )
    _write_new(args.workspace / PACKAGE / "protocol" / ISSUANCE_FILE, issuance)
    return {"state": "issued", **_summary(folder, lock, record)}


def _summary(folder: Path, lock, record) -> dict[str, object]:
    return {
        "version": lock["specification"]["version"],
        "specification_fingerprint": lock["specification"]["fingerprint"],
        "lock_sha256": sha256_file(folder / LOCK_FILE),
        "geometry_record_sha256": sha256_file(folder / GEOMETRY_FILE),
        "compatibility_record_sha256": sha256_file(folder / COMPATIBILITY_FILE),
        "n_locked_sources": len(lock["source"]),
        "structural_checks": {item["condition"]: item["status"] for item in record["checks"]},
        "authorizes_outer_run": False,
    }


def _write_new(path: Path, payload: object) -> None:
    """Write once. An existing file, including an issued lock, is never replaced."""

    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

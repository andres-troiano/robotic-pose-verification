"""Stage the lock of the active specification, issue it once, or replace an issued lock.

``issue`` never replaces a record. ``replace`` exchanges the expected issued lock for a
staged one that differs in its sources only, and keeps the old record in a private history.
"""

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
    record_bytes,
    unlisted_sources,
)
from pose_verification.protocol.specification import (
    CORRECTED_FINGERPRINT,
    CORRECTED_VERSION,
    SPECIFICATION_FILE,
    VERSION,
    fingerprint,
    load_specification,
)
from pose_verification.protocol.structural_evidence import (
    UNVERIFIED,
    build_compatibility_record,
    evidence_digests,
    read_original_evidence,
)
from pose_verification.protocol.succession import (
    SuccessionError,
    history_name,
    only_issuer,
    publish_successor,
    read_issued_records,
    require_separate_folders,
    require_succession,
    require_version_succession,
    succession_record,
)
from pose_verification.rendering.qualification import require_qualified_build

LOCK_FILE = "lock_manifest.json"
GEOMETRY_FILE = "geometry_certification.json"
COMPATIBILITY_FILE = "structural_evidence.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage", help="write a candidate into a new directory")
    issue = commands.add_parser("issue", help="record a verified candidate as the issued lock")
    replace = commands.add_parser("replace", help="exchange the issued lock for a reviewed one")
    for command in (stage, issue, replace):
        command.add_argument("--workspace", type=Path, default=Path("."))
        command.add_argument("--design", type=Path, required=True)
        add_evidence_arguments(command)
    stage.add_argument("--output-dir", type=Path, required=True)
    for command in (issue, replace):
        command.add_argument("--staged-dir", type=Path, required=True)
    issue.add_argument("--predecessor-dir", type=Path, help="issued records of the preceding version")
    issue.add_argument("--expected-predecessor", help="SHA-256 of the preceding issued lock")
    issue.add_argument("--expected-successor", help="SHA-256 of the reviewed lock")
    issue.add_argument("--history-dir", type=Path, help="private history")
    issue.add_argument("--reason")
    for name in ("--library", "--build-record", "--local-record"):
        issue.add_argument(name, type=Path)
    replace.add_argument("--predecessor-dir", type=Path, required=True, help="issued records")
    replace.add_argument("--expected-predecessor", required=True, help="SHA-256 of the issued lock")
    replace.add_argument("--expected-successor", required=True, help="SHA-256 of the reviewed lock")
    replace.add_argument("--history-dir", type=Path, required=True, help="private history")
    replace.add_argument("--reason", required=True)
    for name in ("--library", "--build-record", "--local-record"):
        replace.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = {"stage": _stage, "issue": _issue, "replace": _replace}[args.command](args)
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
    optional = (
        args.predecessor_dir,
        args.expected_predecessor,
        args.expected_successor,
        args.history_dir,
        args.reason,
        args.library,
        args.build_record,
        args.local_record,
    )
    if any(value is not None for value in optional):
        return _issue_version(args)
    pointer = _pointer_path(args.workspace)
    with only_issuer(pointer.parent):
        issuance, lock, record = _verify_staged(args)
        _write_new(pointer, issuance)
    return {"state": "issued", **_summary(args.staged_dir, lock, record)}


def _issue_version(args: argparse.Namespace) -> dict[str, object]:
    """Issue a new specification version over its preserved predecessor."""

    required = {
        name: getattr(args, name)
        for name in (
            "predecessor_dir",
            "expected_predecessor",
            "expected_successor",
            "history_dir",
            "reason",
            "library",
            "build_record",
            "local_record",
        )
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"a version issue needs --{missing[0].replace('_', '-')}")
    names = (LOCK_FILE, GEOMETRY_FILE, COMPATIBILITY_FILE)
    require_separate_folders(
        args.workspace / PACKAGE, args.staged_dir, args.predecessor_dir, args.history_dir
    )
    pointer = _pointer_path(args.workspace)
    specification = load_specification(_specification_path(args.workspace))
    with only_issuer(pointer.parent):
        predecessor = read_issued_records(args.predecessor_dir, names)
        successor = read_issued_records(args.staged_dir, names)
        require_version_succession(
            predecessor,
            successor,
            expected_predecessor=args.expected_predecessor,
            expected_successor=args.expected_successor,
            predecessor_version=CORRECTED_VERSION,
            predecessor_fingerprint=CORRECTED_FINGERPRINT,
            successor_version=VERSION,
            successor_fingerprint=fingerprint(specification),
        )
        _issuance, lock, compatibility = _verify_staged(args)
        if any(item["status"] == UNVERIFIED for item in compatibility["checks"]):
            raise SuccessionError("a structural check of the successor is unverified")
        renderer = require_qualified_build(
            library=args.library,
            build_record=args.build_record,
            local_record=args.local_record,
            require_attestation=True,
        )
        state = publish_successor(
            pointer,
            predecessor,
            successor,
            history_dir=args.history_dir,
            record=succession_record(
                predecessor, successor, renderer_identity=renderer, reason=args.reason
            ),
            recheck=_recheck(args, predecessor, successor, lock),
        )
        try:
            _verify_identities(args)
        except ValueError as exc:
            raise SuccessionError(f"the successor is in force but fails its check: {exc}") from exc
    return {
        "state": state,
        "predecessor_lock_sha256": predecessor.lock_sha256,
        "history_entry": history_name(predecessor, successor),
        **_summary(args.staged_dir, lock, compatibility),
    }


def _replace(args: argparse.Namespace) -> dict[str, object]:
    """Check the whole chain under one issuer, then publish the reviewed successor."""

    names = (LOCK_FILE, GEOMETRY_FILE, COMPATIBILITY_FILE)
    require_separate_folders(
        args.workspace / PACKAGE, args.staged_dir, args.predecessor_dir, args.history_dir
    )
    pointer = _pointer_path(args.workspace)
    with only_issuer(pointer.parent):
        predecessor = read_issued_records(args.predecessor_dir, names)
        successor = read_issued_records(args.staged_dir, names)
        require_succession(
            predecessor,
            successor,
            expected_predecessor=args.expected_predecessor,
            expected_successor=args.expected_successor,
        )
        _issuance, lock, compatibility = _verify_staged(args)
        if any(item["status"] == UNVERIFIED for item in compatibility["checks"]):
            raise SuccessionError("a structural check of the successor is unverified")
        renderer = require_qualified_build(
            library=args.library,
            build_record=args.build_record,
            local_record=args.local_record,
            require_attestation=True,
        )
        state = publish_successor(
            pointer,
            predecessor,
            successor,
            history_dir=args.history_dir,
            record=succession_record(
                predecessor, successor, renderer_identity=renderer, reason=args.reason
            ),
            recheck=_recheck(args, predecessor, successor, lock),
        )
        try:
            _verify_identities(args)
        except ValueError as exc:
            raise SuccessionError(f"the successor is in force but fails its check: {exc}") from exc
    return {
        "state": state,
        "predecessor_lock_sha256": predecessor.lock_sha256,
        "history_entry": history_name(predecessor, successor),
        **_summary(args.staged_dir, lock, compatibility),
    }


def _recheck(args: argparse.Namespace, predecessor, successor, lock):
    """Repeat what another process could have changed since the full check."""

    names = (LOCK_FILE, GEOMETRY_FILE, COMPATIBILITY_FILE)

    def check() -> None:
        if (
            read_issued_records(args.predecessor_dir, names) != predecessor
            or read_issued_records(args.staged_dir, names) != successor
        ):
            raise SuccessionError("a protocol record changed during the replacement")
        _verify_identities(args, issuance_record(lock, successor.lock_sha256))
        if unlisted_sources(lock, args.workspace):
            raise SuccessionError("a source was added during the replacement")

    return check


def _pointer_path(workspace: Path) -> Path:
    return workspace / PACKAGE / "protocol" / ISSUANCE_FILE


def _verify_identities(args: argparse.Namespace, issuance=None) -> dict[str, object]:
    """Check the staged lock against the tree, under ``issuance`` or the record in force."""

    return verify_locked_identities(
        workspace=args.workspace,
        specification_path=_specification_path(args.workspace),
        lock_path=args.staged_dir / LOCK_FILE,
        design_path=args.design,
        issuance=issuance,
    )


def _verify_staged(args: argparse.Namespace):
    """Derive all three records again and require the staged bytes to be exactly those."""

    folder = args.staged_dir
    specification, evidence, geometry, lock = _derive(args, sha256_file(folder / GEOMETRY_FILE))
    record = _compatibility(specification, evidence, geometry, lock, folder)
    derived = {GEOMETRY_FILE: geometry, LOCK_FILE: lock, COMPATIBILITY_FILE: record}
    for name, payload in derived.items():
        if (folder / name).read_bytes() != record_bytes(payload):
            raise ValueError(f"staged file is not what the current tree and evidence give: {name}")
    issuance = issuance_record(lock, sha256_file(folder / LOCK_FILE))
    _verify_identities(args, issuance)
    return issuance, lock, record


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

    with path.open("xb") as handle:
        handle.write(record_bytes(payload))


if __name__ == "__main__":
    raise SystemExit(main())

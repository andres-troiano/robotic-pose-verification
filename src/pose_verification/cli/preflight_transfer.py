"""Run structural transfer-data checks without reconstruction or outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

from pose_verification.protocol.certification import certification_fingerprint
from pose_verification.protocol.preflight import run_preflight
from pose_verification.protocol.specification import fingerprint, load_specification


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate transfer inputs and structural preflight conditions. "
            "The command never starts the outer runner or grants training permission."
        )
    )
    parser.add_argument("--specification", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--scope",
        required=True,
        choices=("development", "transfer", "synthetic"),
    )
    parser.add_argument(
        "--evidence",
        required=True,
        choices=("measured", "synthetic"),
        dest="evidence_kind",
    )
    parser.add_argument("--geometry-record", type=Path, default=None)
    parser.add_argument("--cad-identities", type=Path, default=None)
    parser.add_argument("--ledger-dir", type=Path, default=None)
    parser.add_argument("--cad-archive", type=Path, default=None)
    parser.add_argument("--camera", type=Path, default=None)
    parser.add_argument(
        "--claim-real-transfer",
        action="store_true",
        help="Refuse unless the run is a measured transfer-scope check.",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError(f"refusing to overwrite {args.output_dir}")
        specification = load_specification(args.specification)
        geometry = None
        if args.geometry_record is not None:
            geometry = json.loads(args.geometry_record.read_text(encoding="utf-8"))
        cad_identities = None
        if args.cad_identities is not None:
            cad_identities = _load_cad_identities(args.cad_identities)
        report = run_preflight(
            specification=specification,
            root=args.root,
            output_dir=args.output_dir,
            scope=args.scope,
            evidence_kind=args.evidence_kind,
            geometry_record=geometry,
            cad_identities=cad_identities,
            ledger_dir=args.ledger_dir,
            claim_real_transfer=args.claim_real_transfer,
            cad_archive=args.cad_archive,
            camera_path=args.camera,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak = int(usage.ru_maxrss)
    # Linux reports kilobytes; macOS reports bytes.
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    output_bytes = sum(path.stat().st_size for path in args.output_dir.rglob("*") if path.is_file())
    resources = {
        "wall_time_s": time.perf_counter() - started,
        "peak_rss_bytes": peak_bytes,
        "output_bytes": output_bytes,
        "specification_fingerprint": fingerprint(specification),
        "geometry_record_fingerprint": (
            None if geometry is None else certification_fingerprint(geometry)
        ),
        "outer_execution": "blocked",
        "training_permission": False,
    }
    (args.output_dir / "resources.json").write_text(
        json.dumps(resources, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "scope": report["scope"],
                "evidence_kind": report["evidence_kind"],
                "real_transfer_check": report["real_transfer_check"],
                "outer_execution": report["outer_execution"],
                "unresolved": report["unresolved"],
                "wall_time_s": resources["wall_time_s"],
            },
            indent=2,
        )
    )
    print(f"wrote {args.output_dir}")
    return 0


def _load_cad_identities(path: Path) -> dict[str, dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    members = payload["members"] if "members" in payload else payload
    identities = {}
    for category, entry in members.items():
        identities[category] = {
            "member": entry["member"],
            "sha256": entry["sha256"],
        }
    return identities


if __name__ == "__main__":
    raise SystemExit(main())

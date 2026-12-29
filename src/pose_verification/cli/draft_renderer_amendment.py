"""Write or check the inactive renderer amendment draft without reading any dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pose_verification.protocol.renderer_amendment import build_draft, check_draft
from pose_verification.protocol.specification import load_specification
from pose_verification.rendering.qualification import build_problems


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Derive the inactive renderer amendment draft from the active specification. "
            "The draft cannot be used to start a run."
        )
    )
    parser.add_argument("--specification", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", type=Path, help="write a new draft and its diff here")
    action.add_argument("--check", type=Path, help="compare a stored draft with a fresh derivation")
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--build-record", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        specification = load_specification(args.specification)
        draft = build_draft(specification)
        if args.check is not None:
            check_draft(json.loads(args.check.read_text(encoding="utf-8")), specification)
        elif args.output_dir.exists():
            raise ValueError(f"refusing to overwrite {args.output_dir}")
        else:
            args.output_dir.mkdir(parents=True)
            _write(args.output_dir / "draft.json", draft)
            _write(args.output_dir / "specification_diff.json", draft["diff"])
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    problems = None
    if args.library is not None or args.build_record is not None:
        problems = build_problems(
            draft["proposed"]["geometry"]["renderer"]["qualification"],
            library=args.library,
            build_record=args.build_record,
        )
    build = "not requested" if problems is None else "withheld" if problems else "verified"
    summary = {
        "draft_digest": draft["draft_digest"],
        "runnable": draft["runnable"],
        "current_fingerprint": draft["current"]["fingerprint"],
        "changed_fields": {item["field"]: item["change"] for item in draft["diff"]},
        "local_build": build,
        "build_problems": problems or [],
    }
    print(json.dumps(summary, indent=2))
    return 1 if problems else 0


def _write(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

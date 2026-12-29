"""Run the reconstruction path on the generated synthetic tree with a chosen renderer."""

from __future__ import annotations

from pose_verification.thread_limits import apply_thread_limits

apply_thread_limits()

import argparse
from pathlib import Path
import sys

from pose_verification.cli import reconstruct_features
from pose_verification.datasets.synthetic_scenes import (
    synthetic_census,
    verify_synthetic_tree,
    write_synthetic_tree,
)
from pose_verification.evaluation.renderer_dispatch import (
    Rehearsal,
    RendererSelection,
    select_compiled_renderer,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rehearse reconstruction, resume and assembly on generated synthetic scenes. "
            "Real data cannot be selected and the result qualifies no real run."
        )
    )
    parser.add_argument("--renderer", required=True, choices=("python", "compiled"))
    parser.add_argument("--root", required=True, type=Path, help="synthetic tree, written if absent")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--specification", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--design", type=Path, default=Path("internal/project_design.md"))
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--library", type=Path, default=None)
    parser.add_argument("--build-record", type=Path, default=None)
    parser.add_argument("--local-record", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-new-views", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    build = {
        "library": args.library,
        "build_record": args.build_record,
        "local_record": args.local_record,
    }
    try:
        if args.renderer == "compiled":
            selection = select_compiled_renderer(scope="synthetic", **build)
        elif any(value is not None for value in build.values()):
            raise ValueError("the Python renderer takes no library or build record")
        else:
            selection = RendererSelection()
        if args.root.exists():
            verify_synthetic_tree(args.root)
        else:
            write_synthetic_tree(args.root)
    except (ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    forwarded = [
        "--scope", "synthetic",
        "--synthetic",
        "--skip-candidate",
        "--root", str(args.root),
        "--output-dir", str(args.output_dir),
        "--specification", str(args.specification),
        "--lock", str(args.lock),
        "--design", str(args.design),
        "--workspace", str(args.workspace),
        "--workers", str(args.workers),
    ]
    if args.max_new_views is not None:
        forwarded += ["--max-new-views", str(args.max_new_views)]
    if args.resume:
        forwarded.append("--resume")
    return reconstruct_features.main(
        forwarded, rehearsal=Rehearsal(selection=selection, census=synthetic_census())
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Validate a transfer specification and emit its fold plan without reading data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pose_verification.protocol.folds import folds_from_specification
from pose_verification.protocol.specification import bind_settings, fingerprint, load_specification


def _parse_override(text: str) -> tuple[str, object]:
    key, sep, raw = text.partition("=")
    if not sep or not key:
        raise ValueError(f"override must have the form setting=json_value: {text}")
    try:
        return key, json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"override value for {key} is not valid JSON") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a transfer specification and emit the fold plan and fingerprint."
    )
    parser.add_argument("--specification", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--override", action="append", default=[], metavar="SETTING=JSON")
    args = parser.parse_args(argv)
    try:
        if args.output is not None and args.output.exists():
            raise ValueError(f"refusing to overwrite {args.output}")
        overrides = dict(_parse_override(item) for item in args.override)
        settings = bind_settings(load_specification(args.specification), overrides)
        folds = folds_from_specification(settings)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    plan = {
        "schema": settings["schema"],
        "version": settings["version"],
        "status": settings["status"],
        "fingerprint": fingerprint(settings),
        "folds": [
            {
                "target": fold.target,
                "training": list(fold.training),
                "seeds": settings["models"]["spatial"]["fitting"]["seeds"],
            }
            for fold in folds
        ],
        "unresolved_choices": [item["choice"] for item in settings["unresolved_choices"]],
        "preflight_conditions": [item["condition"] for item in settings["preflight_conditions"]],
    }
    text = json.dumps(plan, indent=2) + "\n"
    if args.output is None:
        sys.stdout.write(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

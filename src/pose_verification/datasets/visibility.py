"""Read ROBI visibility records apart from camera poses."""

from __future__ import annotations

import json
from pathlib import Path


def load_visibility_records(path: Path) -> list[dict[str, object]]:
    """Read visibility records from camera metadata without returning camera poses."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable camera metadata: {path}") from exc
    records: list[dict[str, object]] = []
    for index, raw in enumerate(lines[1:], start=2):
        line = raw.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"unreadable visibility record on line {index} of {path}"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(f"visibility record must be a JSON object in {path}")
        records.append(payload)
    return records

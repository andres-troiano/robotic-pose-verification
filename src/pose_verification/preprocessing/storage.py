"""Canonical fingerprints and write-once files for preprocessing artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import uuid


class IntegrityError(ValueError):
    """Deterministic content failure that a retry cannot repair."""


def canonical_json(payload: object) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def fingerprint(payload: object) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IntegrityError(f"missing artifact: {path.name}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise IntegrityError(f"unreadable artifact: {path.name}") from exc


def write_bytes_once(path: Path, payload: bytes) -> None:
    """Publish a complete file and refuse to replace an existing one."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    with tmp.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError as exc:
        raise IntegrityError(f"refusing to overwrite {path.name}") from exc
    finally:
        tmp.unlink()


def write_json_once(path: Path, payload: object) -> None:
    write_bytes_once(path, canonical_json(payload) + b"\n")


def safe_id(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or not all(
        ch.isascii() and (ch.isalnum() or ch in "-_") for ch in value
    ):
        raise IntegrityError(f"unsafe identifier: {value!r}")
    return value


def relative_path(root: Path, relative: str) -> Path:
    parts = Path(relative).parts
    if not parts or Path(relative).is_absolute() or ".." in parts:
        raise IntegrityError(f"unsafe artifact path: {relative}")
    return Path(root) / relative

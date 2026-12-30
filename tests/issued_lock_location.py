"""Find the unpublished lock that the packaged record names, among a fixed list of folders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

RECORD = Path("src/pose_verification/protocol/issued_lock.json")
#: The lock of the current version, then those of the replaced versions.
LOCKS = (
    Path("artifacts/models/transfer_protocol_v6/lock_manifest.json"),
    Path("artifacts/models/transfer_protocol_v5/lock_manifest.json"),
    Path("artifacts/models/transfer_protocol_v4_successor/lock_manifest.json"),
    Path("artifacts/models/transfer_protocol_v4/lock_manifest.json"),
)


def issued_lock(workspace: Path) -> Path:
    """Return the lock whose hash is the issued one, relative to ``workspace``.

    If locks exist but none matches, return an existing one: the identity test must then
    fail. Only a checkout without any lock lets it be skipped.
    """

    present = [path for path in LOCKS if (workspace / path).is_file()]
    if not present or not (workspace / RECORD).is_file():
        return LOCKS[0]
    named = json.loads((workspace / RECORD).read_text(encoding="utf-8"))["lock_sha256"]
    for path in present:
        if hashlib.sha256((workspace / path).read_bytes()).hexdigest() == named:
            return path
    return present[0]

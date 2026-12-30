"""Replace the issued lock by a reviewed one of the same specification.

Only the locked sources may differ. The replaced record is copied to a private history
before one atomic exchange, so an interruption leaves the old or the new record in force.
A successor is another execution identity: receipts, runs and gates of the replaced lock
stay bound to that lock and are not valid under the new one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import shutil
import tempfile

from pose_verification.datasets.archives import sha256_file
from pose_verification.preprocessing.storage import fingerprint, read_json
from pose_verification.protocol.freeze import LockError, issuance_record, record_bytes

SUCCESSION_SCHEMA = "transfer_lock_succession"
HISTORY_POINTER = "replaced_issued_lock.json"
HISTORY_RECORD = "succession.json"
UNCHANGED_NOTE = (
    "the specification, design, geometry, structural evidence and dependencies are identical; "
    "receipts, runs and gates of the replaced lock are not valid under the successor"
)
VERSION_NOTE = (
    "the specification version changes for a disclosed post-freeze correction; the predecessor "
    "record is preserved and receipts, runs and gates of the replaced lock are not valid under "
    "the successor"
)
PUBLICATION_NOTE = (
    "this record is written before the exchange; the successor was issued only if the issued "
    "record or a later history entry names it"
)


class SuccessionError(LockError):
    """Raised when a replacement is not a coherent step from the issued lock."""


@dataclass(frozen=True)
class IssuedRecords:
    """A lock with the hash of its file and of the two records stored beside it."""

    lock: Mapping[str, object]
    lock_sha256: str
    geometry_sha256: str
    compatibility_sha256: str

    @property
    def pointer(self) -> bytes:
        """The only bytes that may issue this lock."""

        return record_bytes(issuance_record(self.lock, self.lock_sha256))


def read_issued_records(folder: Path, names: tuple[str, str, str]) -> IssuedRecords:
    """Read one protocol directory. ``names`` lists its lock, geometry and structural record.

    The three must be regular files, bind each other and be the only entries.
    """

    folder = Path(folder)
    entries = list(folder.iterdir()) if folder.is_dir() else []
    if {path.name for path in entries} != set(names) or any(
        path.is_symlink() or not path.is_file() for path in entries
    ):
        raise SuccessionError(f"{folder.name} does not hold exactly the three protocol records")
    lock_path, geometry_path, compatibility_path = (folder / name for name in names)
    lock, compatibility = read_json(lock_path), read_json(compatibility_path)
    records = IssuedRecords(
        lock=lock,
        lock_sha256=sha256_file(lock_path),
        geometry_sha256=sha256_file(geometry_path),
        compatibility_sha256=sha256_file(compatibility_path),
    )
    try:
        coherent = (
            lock["geometry_instance"]["sha256"] == records.geometry_sha256
            and compatibility["geometry_record_sha256"] == records.geometry_sha256
            and compatibility["lock_sha256"] == records.lock_sha256
            and compatibility["specification_fingerprint"] == lock["specification"]["fingerprint"]
            and bool(lock["source"])
        )
    except (KeyError, TypeError) as exc:
        raise SuccessionError(f"a record in {folder.name} is incomplete") from exc
    if not coherent:
        raise SuccessionError(f"the records in {folder.name} do not belong together")
    return records


def require_separate_folders(package: Path, *folders: Path) -> None:
    """Keep stage, predecessor and history apart from each other and from the package."""

    resolved = [Path(path).resolve() for path in (package, *folders)]
    for index, folder in enumerate(resolved):
        others = [*resolved[:index], *resolved[index + 1 :]]
        if index and any(folder.is_relative_to(other) for other in others):
            raise SuccessionError("the package, stage, predecessor and history must be separate")


def require_succession(
    predecessor: IssuedRecords,
    successor: IssuedRecords,
    *,
    expected_predecessor: str,
    expected_successor: str,
) -> None:
    """Allow a successor to differ from the expected predecessor in its sources only."""

    if predecessor.lock_sha256 != expected_predecessor:
        raise SuccessionError("the predecessor directory does not hold the expected lock")
    if successor.lock_sha256 == predecessor.lock_sha256:
        raise SuccessionError("a lock cannot replace itself")
    if successor.lock_sha256 != expected_successor:
        raise SuccessionError("the staged lock is not the reviewed one")
    old, new = predecessor.lock, successor.lock
    changed = sorted(
        name for name in {*old, *new} if name != "source" and old.get(name) != new.get(name)
    )
    if changed:
        raise SuccessionError(f"the successor changes more than sources: {', '.join(changed)}")
    if old["source"] == new["source"]:
        raise SuccessionError("the successor locks the same sources")


def require_version_succession(
    predecessor: IssuedRecords,
    successor: IssuedRecords,
    *,
    expected_predecessor: str,
    expected_successor: str,
    predecessor_version: int,
    predecessor_fingerprint: str,
    successor_version: int,
    successor_fingerprint: str,
) -> None:
    """Allow a new specification version to be issued over its reviewed predecessor only."""

    if predecessor.lock_sha256 != expected_predecessor:
        raise SuccessionError("the predecessor directory does not hold the expected lock")
    if successor.lock_sha256 == predecessor.lock_sha256:
        raise SuccessionError("a lock cannot replace itself")
    if successor.lock_sha256 != expected_successor:
        raise SuccessionError("the staged lock is not the reviewed one")
    old = predecessor.lock.get("specification") or {}
    new = successor.lock.get("specification") or {}
    if (old.get("version"), old.get("fingerprint")) != (
        predecessor_version,
        predecessor_fingerprint,
    ):
        raise SuccessionError("the predecessor is not the preceding frozen specification")
    if (new.get("version"), new.get("fingerprint")) != (
        successor_version,
        successor_fingerprint,
    ):
        raise SuccessionError("the successor is not the active frozen specification")


def succession_record(
    predecessor: IssuedRecords,
    successor: IssuedRecords,
    *,
    renderer_identity: Mapping[str, object],
    reason: str,
) -> dict[str, object]:
    """Describe one replacement by hashes and package names, without any local path."""

    if not reason.strip():
        raise SuccessionError("a replacement needs a reason")
    old, new = predecessor.lock["source"], successor.lock["source"]
    note = (
        UNCHANGED_NOTE
        if predecessor.lock.get("specification") == successor.lock.get("specification")
        else VERSION_NOTE
    )
    return {
        "schema": SUCCESSION_SCHEMA,
        "specification": dict(successor.lock["specification"]),
        "reason": reason.strip(),
        "predecessor": _identity(predecessor),
        "successor": _identity(successor),
        "sources": {
            "changed": sorted(name for name in {*old} & {*new} if old[name] != new[name]),
            "added": sorted({*new} - {*old}),
            "removed": sorted({*old} - {*new}),
        },
        "renderer_identity": dict(renderer_identity),
        "unchanged": note,
        "publication": PUBLICATION_NOTE,
        "authorizes_outer_run": False,
    }


def history_name(predecessor: IssuedRecords, successor: IssuedRecords) -> str:
    return f"{predecessor.lock_sha256[:16]}-{successor.lock_sha256[:16]}"


def history_entry_exists(folder: Path, files: Mapping[str, bytes]) -> bool:
    """Tell whether an entry is stored. An entry with other content is an error."""

    folder = Path(folder)
    if not folder.exists():
        return False
    if {path.name for path in folder.iterdir()} != set(files) or any(
        (folder / name).is_symlink() or (folder / name).read_bytes() != payload
        for name, payload in files.items()
    ):
        raise SuccessionError(f"history entry {folder.name} describes another replacement")
    return True


def preserve_history(folder: Path, files: Mapping[str, bytes]) -> None:
    """Store a complete, read-only entry, or accept the identical one of an earlier attempt."""

    folder = Path(folder)
    if history_entry_exists(folder, files):
        return
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=".partial-", dir=folder.parent))
    try:
        for name, payload in files.items():
            _write_synced(partial / name, payload)
            (partial / name).chmod(0o400)
        partial.rename(folder)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    _sync_folder(folder.parent)
    if not history_entry_exists(folder, files):
        raise SuccessionError("the history entry was not stored")


def publish_successor(
    pointer: Path,
    predecessor: IssuedRecords,
    successor: IssuedRecords,
    *,
    history_dir: Path,
    record: Mapping[str, object],
    recheck: Callable[[], None],
) -> str:
    """Keep the old record, then exchange the issued one. The caller holds ``only_issuer``.

    Repeating an interrupted call continues it. After the exchange a repeated call only
    confirms the state. Any other issued record is left alone.
    """

    files = {HISTORY_POINTER: predecessor.pointer, HISTORY_RECORD: record_bytes(record)}
    entry = Path(history_dir) / history_name(predecessor, successor)
    live = Path(pointer).read_bytes()
    if live == successor.pointer:
        if not history_entry_exists(entry, files):
            raise SuccessionError("the successor is in force without its history entry")
        return "already_replaced"
    if live != predecessor.pointer:
        raise SuccessionError("the issued record names neither the predecessor nor the successor")
    preserve_history(entry, files)
    exchange_pointer(
        pointer, expected=predecessor.pointer, successor=successor.pointer, recheck=recheck
    )
    return "replaced"


@contextmanager
def only_issuer(folder: Path) -> Iterator[None]:
    """Hold the folder of the issued record. The system releases it when a process ends."""

    handle = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SuccessionError("another process is issuing a lock") from exc
        yield
    finally:
        os.close(handle)


def exchange_pointer(
    pointer: Path, *, expected: bytes, successor: bytes, recheck: Callable[[], None]
) -> None:
    """Replace the issued record in one step, only while it still holds ``expected``.

    The caller holds ``only_issuer``. The new bytes are complete on the same filesystem
    before the exchange. The live record is never removed first and never restored.
    """

    pointer = Path(pointer)
    # The suffix keeps an abandoned file out of the locked package sources.
    prepared = pointer.with_name(pointer.name + ".part")
    try:
        _write_synced(prepared, successor)
        if prepared.read_bytes() != successor:
            raise SuccessionError("the new issued record was not written completely")
        recheck()
        if pointer.is_symlink() or pointer.read_bytes() != expected:
            raise SuccessionError("the issued record changed during the replacement")
        os.replace(prepared, pointer)
    finally:
        prepared.unlink(missing_ok=True)
    _sync_folder(pointer.parent)


def _identity(records: IssuedRecords) -> dict[str, object]:
    return {
        "lock_sha256": records.lock_sha256,
        "specification": dict(records.lock["specification"]),
        "geometry_record_sha256": records.geometry_sha256,
        "compatibility_record_sha256": records.compatibility_sha256,
        "n_locked_sources": len(records.lock["source"]),
        "sources_sha256": fingerprint(records.lock["source"]),
    }


def _write_synced(path: Path, payload: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _sync_folder(folder: Path) -> None:
    handle = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)

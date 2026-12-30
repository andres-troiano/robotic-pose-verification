"""Rules and publication order of a lock replacement, without the command."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from pose_verification.protocol import succession
from pose_verification.protocol.succession import (
    IssuedRecords,
    SuccessionError,
    publish_successor,
    require_succession,
    require_version_succession,
    succession_record,
)


def _records(
    name: str, source: dict[str, str], *, version: int = 4, fingerprint: str = "f" * 64
) -> IssuedRecords:
    lock = {
        "specification": {"path": "s.json", "version": version, "fingerprint": fingerprint},
        "design_sha256": "d" * 64,
        "source": source,
    }
    return IssuedRecords(lock, name * 64, "1" * 64, name * 64)


OLD = _records("a", {"x.py": "1", "y.py": "1", "z.py": "1"})
NEW = _records("b", {"x.py": "2", "y.py": "1", "w.py": "1"})


def _require(successor: IssuedRecords, predecessor: IssuedRecords = OLD) -> None:
    require_succession(
        predecessor,
        successor,
        expected_predecessor=OLD.lock_sha256,
        expected_successor=NEW.lock_sha256,
    )


def _changed(**fields) -> IssuedRecords:
    lock = {**copy.deepcopy(dict(NEW.lock)), **fields}
    return IssuedRecords(lock, NEW.lock_sha256, NEW.geometry_sha256, NEW.compatibility_sha256)


def test_only_sources_may_differ() -> None:
    _require(NEW)
    for successor, message in (
        (_changed(specification={**NEW.lock["specification"], "fingerprint": "0"}), "specification"),
        (_changed(specification={**NEW.lock["specification"], "version": 5}), "specification"),
        (_changed(design_sha256="0"), "design_sha256"),
        (_changed(new_field=1), "new_field"),
        (_changed(source=OLD.lock["source"]), "same sources"),
        (OLD, "replace itself"),
        (_records("c", {"x.py": "2"}), "not the reviewed one"),
    ):
        with pytest.raises(SuccessionError, match=message):
            _require(successor)
    with pytest.raises(SuccessionError, match="expected lock"):
        _require(NEW, predecessor=_records("c", {"x.py": "1"}))


def test_new_specification_version_may_replace_its_reviewed_predecessor_only() -> None:
    old = _records("a", {"x.py": "1"}, version=4, fingerprint="1" * 64)
    new = _records("b", {"x.py": "2"}, version=5, fingerprint="2" * 64)

    def require(candidate, predecessor=old, **changes) -> None:
        require_version_succession(
            predecessor,
            candidate,
            expected_predecessor=old.lock_sha256,
            expected_successor=new.lock_sha256,
            predecessor_version=4,
            predecessor_fingerprint="1" * 64,
            successor_version=5,
            successor_fingerprint="2" * 64,
            **changes,
        )

    require(new)
    for candidate, predecessor, message in (
        (old, old, "cannot replace itself"),
        (_records("c", {"x.py": "2"}, version=5, fingerprint="2" * 64), old, "not the reviewed one"),
        (new, _records("c", {"x.py": "1"}, version=4, fingerprint="1" * 64), "expected lock"),
        (_records("b", {"x.py": "2"}, version=4, fingerprint="2" * 64), old, "not the active"),
        (_records("b", {"x.py": "2"}, version=5, fingerprint="1" * 64), old, "not the active"),
        (new, _records("a", {"x.py": "1"}, version=5, fingerprint="2" * 64), "not the preceding"),
    ):
        with pytest.raises(SuccessionError, match=message):
            require(candidate, predecessor)


def _record(reason: str = "reviewed") -> dict[str, object]:
    return succession_record(OLD, NEW, renderer_identity={}, reason=reason)


def test_record_names_every_source_difference() -> None:
    record = _record()
    assert record["sources"] == {"changed": ["x.py"], "added": ["w.py"], "removed": ["z.py"]}
    assert record["predecessor"]["n_locked_sources"] == record["successor"]["n_locked_sources"] == 3
    assert record["predecessor"]["specification"]["version"] == 4
    assert record["authorizes_outer_run"] is False


def test_version_record_says_the_specification_changed() -> None:
    old = _records("a", {"x.py": "1"}, version=4, fingerprint="1" * 64)
    new = _records("b", {"x.py": "1"}, version=5, fingerprint="2" * 64)
    record = succession_record(old, new, renderer_identity={}, reason="reviewed correction")
    assert record["unchanged"] == succession.VERSION_NOTE
    assert record["successor"]["specification"]["fingerprint"] == "2" * 64


@pytest.fixture
def pointer(tmp_path) -> Path:
    path = tmp_path / "issued_lock.json"
    path.write_bytes(OLD.pointer)
    return path


def _publish(pointer: Path, recheck=lambda: None, record=None) -> str:
    return publish_successor(
        pointer, OLD, NEW,
        history_dir=pointer.parent / "history", record=record or _record(), recheck=recheck,
    )


def test_history_is_complete_before_the_exchange(pointer) -> None:
    seen = []

    def recheck() -> None:
        entry = next((pointer.parent / "history").iterdir())
        seen.append(sorted(path.name for path in entry.iterdir()))
        assert pointer.read_bytes() == OLD.pointer

    assert _publish(pointer, recheck) == "replaced"
    assert seen == [[succession.HISTORY_POINTER, succession.HISTORY_RECORD]]
    assert pointer.read_bytes() == NEW.pointer
    assert _publish(pointer) == "already_replaced"


def test_failure_before_the_exchange_keeps_the_old_record(pointer, monkeypatch) -> None:
    def failed() -> None:
        raise SuccessionError("late change")

    with pytest.raises(SuccessionError, match="late change"):
        _publish(pointer, failed)
    write = succession._write_synced
    with monkeypatch.context() as patch:
        patch.setattr(
            succession,
            "_write_synced",
            lambda path, payload: write(path, payload[:-9] if path.suffix == ".part" else payload),
        )
        with pytest.raises(SuccessionError, match="not written completely"):
            _publish(pointer)
    assert pointer.read_bytes() == OLD.pointer
    assert [path.name for path in pointer.parent.iterdir() if path.suffix == ".part"] == []
    assert _publish(pointer) == "replaced"


def test_other_record_is_never_replaced_or_restored(pointer) -> None:
    other = _records("c", {"x.py": "3"}).pointer
    with pytest.raises(SuccessionError, match="changed during the replacement"):
        _publish(pointer, lambda: pointer.write_bytes(other))
    assert pointer.read_bytes() == other
    with pytest.raises(SuccessionError, match="neither the predecessor nor the successor"):
        _publish(pointer)
    assert pointer.read_bytes() == other


def test_history_entry_is_never_rewritten(pointer) -> None:
    def stopped() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _publish(pointer, stopped)
    with pytest.raises(SuccessionError, match="describes another replacement"):
        _publish(pointer, record=_record("another reason"))
    assert pointer.read_bytes() == OLD.pointer
    assert _publish(pointer) == "replaced"
    entry = next((pointer.parent / "history").iterdir())
    for path in list(entry.iterdir()):
        path.unlink()
    with pytest.raises(SuccessionError, match="describes another replacement"):
        _publish(pointer)
    entry.rmdir()
    with pytest.raises(SuccessionError, match="without its history entry"):
        _publish(pointer)
    assert pointer.read_bytes() == NEW.pointer

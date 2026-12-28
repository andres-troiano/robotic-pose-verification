"""Local and HTTP Range access for ZIP archives."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import zipfile

RETRY_ATTEMPTS = 12
RETRY_BACKOFF_S = 2.0
RETRY_BACKOFF_CAP_S = 60.0
READAHEAD_BYTES = 2 * 1024 * 1024
ACQUISITION_MODES = ("local", "remote", "auto")


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, timeout: float = 180.0):
        self.url = url
        self.timeout = timeout
        self.pos = 0
        self.requests = 0
        self._buffer = b""
        self._buffer_start = 0
        self.size = self._content_size()

    def _open(self, start: int, end: int):
        requested = end - start + 1
        last_error: Exception | None = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                request = urllib.request.Request(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"},
                )
                response = urllib.request.urlopen(request, timeout=self.timeout)
                status = getattr(response, "status", None) or response.getcode()
                if status not in (200, 206):
                    response.close()
                    raise RuntimeError(f"unexpected HTTP status {status} for {self.url}")
                content_range = response.headers.get("Content-Range")
                content_length = response.headers.get("Content-Length")
                content_type = (response.headers.get("Content-Type") or "").lower()
                if "text/html" in content_type:
                    peek = response.read(256)
                    response.close()
                    raise RuntimeError(
                        f"HTML response from {self.url}: {peek[:80]!r}"
                    )
                if status == 200 and not (
                    start == 0 and end == self.size - 1 and getattr(self, "size", None)
                ):
                    # A full-body 200 response to a range request would download the archive.
                    if content_length is None or int(content_length) != requested:
                        response.close()
                        raise RuntimeError(
                            f"range request was not honored for {self.url}: status {status}"
                            f" content_length={content_length} requested={requested}"
                        )
                if status == 206:
                    if not content_range or not content_range.startswith("bytes "):
                        response.close()
                        raise RuntimeError(f"missing Content-Range for {self.url}")
                    span, _, total = content_range[6:].partition("/")
                    range_start, _, range_end = span.partition("-")
                    if int(range_start) != start or int(range_end) != end:
                        response.close()
                        raise RuntimeError(
                            f"Content-Range {content_range} does not match {start}-{end}"
                        )
                    if total != "*" and hasattr(self, "size") and int(total) != self.size:
                        response.close()
                        raise RuntimeError(
                            f"archive size changed from {self.size} to {total}"
                        )
                if content_length is not None and int(content_length) != requested:
                    response.close()
                    raise RuntimeError(
                        f"Content-Length {content_length} does not match requested {requested}"
                    )
                self.requests += 1
                return response
            except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
                last_error = exc
                if attempt + 1 == RETRY_ATTEMPTS:
                    break
                delay = min(RETRY_BACKOFF_CAP_S, RETRY_BACKOFF_S * (2**attempt))
                if "Quota exceeded" in str(exc) or "HTML response" in str(exc) or "status 200" in str(exc):
                    delay = max(delay, 90.0)
                print(
                    f"retrying range {start}-{end} after {exc} in {delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)
        raise RuntimeError(f"range request failed for {self.url}: {last_error}") from last_error

    def _content_size(self) -> int:
        with self._open_size() as response:
            content_range = response.headers.get("Content-Range")
            if not content_range or "/" not in content_range:
                raise RuntimeError(f"range requests unsupported for {self.url}")
            return int(content_range.split("/")[-1])

    def _open_size(self):
        last_error: Exception | None = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                request = urllib.request.Request(
                    self.url,
                    headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"},
                )
                response = urllib.request.urlopen(request, timeout=self.timeout)
                status = getattr(response, "status", None) or response.getcode()
                if status not in (200, 206):
                    response.close()
                    raise RuntimeError(f"unexpected HTTP status {status} for {self.url}")
                payload = response.read()
                if payload[:15].lower().startswith(b"<!doctype html") or payload[:6].lower() == b"<html>":
                    raise RuntimeError(f"HTML response from {self.url}")
                return _PrefetchedResponse(response, payload)
            except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
                last_error = exc
                if attempt + 1 == RETRY_ATTEMPTS:
                    break
                delay = min(RETRY_BACKOFF_CAP_S, RETRY_BACKOFF_S * (2**attempt))
                if "HTML" in str(exc) or "Quota" in str(exc):
                    delay = max(delay, 90.0)
                time.sleep(delay)
        raise RuntimeError(f"range request failed for {self.url}: {last_error}") from last_error

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        else:
            raise ValueError(whence)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n <= 0 or self.pos >= self.size:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        data = self._read_span(self.pos, end)
        self.pos += len(data)
        return data

    def _read_span(self, start: int, end: int) -> bytes:
        if self._buffer_covers(start, end):
            offset = start - self._buffer_start
            return self._buffer[offset : offset + (end - start + 1)]
        fetch_end = min(self.size - 1, max(end, start + READAHEAD_BYTES - 1))
        with self._open(start, fetch_end) as response:
            payload = response.read()
        if len(payload) != (fetch_end - start + 1):
            raise RuntimeError(
                f"short range read for {self.url}: got {len(payload)} bytes, "
                f"expected {fetch_end - start + 1}"
            )
        if payload[:15].lower().startswith(b"<!doctype html") or payload[:6].lower() == b"<html>":
            raise RuntimeError(f"HTML response from {self.url}")
        self._buffer = payload
        self._buffer_start = start
        return payload[: end - start + 1]

    def _buffer_covers(self, start: int, end: int) -> bool:
        if not self._buffer:
            return False
        buffer_end = self._buffer_start + len(self._buffer) - 1
        return self._buffer_start <= start and end <= buffer_end

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


class _PrefetchedResponse:
    def __init__(self, response, payload: bytes):
        self._response = response
        self._payload = payload
        self.headers = response.headers

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            data = self._payload
            self._payload = b""
            return data
        data = self._payload[:n]
        self._payload = self._payload[n:]
        return data

    def close(self) -> None:
        self._response.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def extract_zip_member(
    url: str,
    member: str,
    destination: Path,
    **kwargs,
) -> dict[str, object]:
    return extract_zip_members(url, [(member, destination)], **kwargs)[0]


def resolve_archive_backend(
    *,
    mode: str,
    remote_url: str,
    local_path: Path | None,
) -> tuple[str, str | Path]:
    if mode not in ACQUISITION_MODES:
        raise ValueError(f"unknown acquisition mode: {mode}")
    local_available = local_path is not None and Path(local_path).is_file()
    if mode == "local":
        if not local_available:
            raise FileNotFoundError(f"local archive missing: {local_path}")
        return "local", Path(local_path)
    if mode == "remote":
        return "remote", remote_url
    if local_available:
        return "local", Path(local_path)
    return "remote", remote_url


def extract_zip_members(
    url: str,
    items: list[tuple[str, Path]],
    *,
    reuse_existing: bool = True,
    index_path: Path | None = None,
    progress=None,
    mode: str = "remote",
    local_path: Path | None = None,
    expected_bytes: int | None = None,
    expected_root: str | None = None,
) -> list[dict[str, object]]:
    backend, source = resolve_archive_backend(
        mode=mode, remote_url=url, local_path=local_path
    )
    opened = _open_archive(
        backend,
        source,
        expected_bytes=expected_bytes,
        expected_root=expected_root,
        required_members=[member for member, _ in items],
        index_path=index_path,
        remote_url=url,
    )
    records: list[dict[str, object]] = []
    try:
        pending: list[tuple[str, Path]] = []
        reused: set[tuple[str, Path]] = set()
        for member, destination in items:
            if member not in opened.infos:
                raise FileNotFoundError(f"{member} missing from {backend} archive")
            payload = _read_validated_member(opened.archive, opened.infos[member], member)
            if destination.is_file() and destination.stat().st_size > 0:
                existing = destination.read_bytes()
                if existing == payload:
                    if reuse_existing:
                        reused.add((member, destination))
                        continue
                    raise RuntimeError(
                        f"refusing to overwrite existing member {destination}"
                    )
                raise RuntimeError(
                    f"existing file conflicts with archive member {member}: {destination}"
                )
            pending.append((member, destination))
        ordered = sorted(
            pending,
            key=lambda item: opened.infos[item[0]].header_offset,
        )
        extracted_payloads = {
            member: _read_validated_member(opened.archive, opened.infos[member], member)
            for member, _ in ordered
        }
        for index, (member, destination) in enumerate(ordered, start=1):
            payload = extracted_payloads[member]
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp = destination.with_suffix(destination.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(destination)
            if progress is not None:
                progress(index, len(ordered), member, opened.requests)
        for member, destination in items:
            records.append(
                {
                    "member": member,
                    "path": str(destination),
                    "bytes": destination.stat().st_size,
                    "sha256": sha256_file(destination),
                    "archive_bytes": opened.archive_bytes,
                    "archive_sha256": opened.archive_sha256,
                    "backend": backend,
                    "source": str(source),
                    "reused_existing": (member, destination) in reused,
                }
            )
    finally:
        opened.close()
    return records


class _OpenedArchive:
    def __init__(
        self,
        *,
        archive: zipfile.ZipFile,
        backend: str,
        archive_bytes: int,
        archive_sha256: str | None,
        remote: HTTPRangeFile | None = None,
        handle=None,
    ):
        self.archive = archive
        self.backend = backend
        self.archive_bytes = archive_bytes
        self.archive_sha256 = archive_sha256
        self.remote = remote
        self.handle = handle
        self.infos = {info.filename: info for info in archive.infolist()}

    @property
    def requests(self) -> int:
        return 0 if self.remote is None else self.remote.requests

    def close(self) -> None:
        self.archive.close()
        if self.handle is not None:
            self.handle.close()


def _open_archive(
    backend: str,
    source: str | Path,
    *,
    expected_bytes: int | None,
    expected_root: str | None,
    required_members: list[str],
    index_path: Path | None,
    remote_url: str,
) -> _OpenedArchive:
    if backend == "local":
        path = Path(source)
        archive_bytes = path.stat().st_size
        if expected_bytes is not None and archive_bytes != expected_bytes:
            raise RuntimeError(
                f"local archive size {archive_bytes} does not match expected {expected_bytes}: {path}"
            )
        if not zipfile.is_zipfile(path):
            raise RuntimeError(f"local archive is not a ZIP file: {path}")
        archive_sha256 = sha256_file(path)
        handle = path.open("rb")
        archive = zipfile.ZipFile(handle)
        opened = _OpenedArchive(
            archive=archive,
            backend=backend,
            archive_bytes=archive_bytes,
            archive_sha256=archive_sha256,
            handle=handle,
        )
    else:
        remote = HTTPRangeFile(str(source))
        archive = zipfile.ZipFile(remote)
        opened = _OpenedArchive(
            archive=archive,
            backend=backend,
            archive_bytes=remote.size,
            archive_sha256=None,
            remote=remote,
        )
        archive_bytes = remote.size
    try:
        _validate_archive_identity(
            opened,
            expected_root=expected_root,
            required_members=required_members,
        )
        if backend == "local":
            bad = opened.archive.testzip()
            if bad is not None:
                raise RuntimeError(f"corrupt ZIP member {bad} in {source}")
        if index_path is not None:
            _reconcile_or_write_index(
                index_path,
                remote_url,
                archive_bytes,
                opened.archive.infolist(),
            )
    except Exception:
        opened.close()
        raise
    return opened


def _validate_archive_identity(
    opened: _OpenedArchive,
    *,
    expected_root: str | None,
    required_members: list[str],
) -> None:
    names = set(opened.infos)
    if expected_root is not None and not any(
        name == expected_root or name.startswith(expected_root) for name in names
    ):
        raise RuntimeError(
            f"archive identity mismatch: expected members under {expected_root}"
        )
    missing = [member for member in required_members if member not in names]
    if missing:
        raise FileNotFoundError(f"required members missing from archive: {missing[:5]}")


def _read_validated_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, member: str) -> bytes:
    payload = archive.read(member)
    if info.CRC and zipfile.crc32(payload) != info.CRC:
        raise RuntimeError(f"CRC mismatch for {member}")
    if len(payload) != info.file_size:
        raise RuntimeError(f"size mismatch for {member}")
    _reject_html(payload, member)
    _validate_payload(member, payload)
    return payload


def _reconcile_or_write_index(path: Path, url: str, archive_bytes: int, infos) -> None:
    current = {
        info.filename: {
            "name": info.filename,
            "header_offset": info.header_offset,
            "compress_size": info.compress_size,
            "file_size": info.file_size,
            "CRC": info.CRC,
        }
        for info in infos
    }
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("archive_bytes") != archive_bytes:
            raise RuntimeError(
                f"archive size {archive_bytes} does not match cached index {path}"
            )
        stored_members = {item["name"]: item for item in stored.get("members", [])}
        if stored_members.keys() != current.keys():
            raise RuntimeError(f"archive member inventory differs from cached index {path}")
        for name, record in current.items():
            previous = stored_members[name]
            for field in ("header_offset", "compress_size", "file_size", "CRC"):
                if previous.get(field) != record[field]:
                    raise RuntimeError(
                        f"archive member {name} differs from cached index on {field}"
                    )
        return
    _write_archive_index(path, url, archive_bytes, infos)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_html(payload: bytes, member: str) -> None:
    if payload[:15].lower().startswith(b"<!doctype html") or payload[:6].lower() == b"<html>":
        raise RuntimeError(f"download for {member} returned HTML")


def _validate_payload(member: str, payload: bytes) -> None:
    if member.endswith(".png") and payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"{member} is not a PNG")
    if member.endswith(".json"):
        text = payload.decode("utf-8")
        first = text.splitlines()[0] if text.splitlines() else text
        json.loads(first if "DEPTH_view_" in member else text)
    if member.endswith(".txt"):
        payload.decode("utf-8")


def _write_archive_index(path: Path, url: str, archive_bytes: int, infos) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "url": url,
        "archive_bytes": archive_bytes,
        "members": [
            {
                "name": info.filename,
                "header_offset": info.header_offset,
                "compress_size": info.compress_size,
                "file_size": info.file_size,
                "CRC": info.CRC,
            }
            for info in infos
        ],
    }
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    tmp.replace(path)

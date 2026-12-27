"""HTTP Range access for remote ZIP archives."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, timeout: float = 180.0):
        self.url = url
        self.timeout = timeout
        self.pos = 0
        self.size = self._content_size()

    def _open(self, start: int, end: int):
        request = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"},
        )
        return urllib.request.urlopen(request, timeout=self.timeout)

    def _content_size(self) -> int:
        with self._open(0, 0) as response:
            content_range = response.headers.get("Content-Range")
            if not content_range or "/" not in content_range:
                raise RuntimeError(f"range requests unsupported for {self.url}")
            return int(content_range.split("/")[-1])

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
        with self._open(self.pos, end) as response:
            data = response.read()
        self.pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def extract_zip_member(url: str, member: str, destination: Path) -> dict[str, object]:
    return extract_zip_members(url, [(member, destination)])[0]


def extract_zip_members(
    url: str,
    items: list[tuple[str, Path]],
    *,
    reuse_existing: bool = True,
) -> list[dict[str, object]]:
    pending = [
        (member, destination)
        for member, destination in items
        if not (reuse_existing and destination.is_file() and destination.stat().st_size > 0)
    ]
    pending_set = set(pending)
    records: list[dict[str, object]] = []
    archive_bytes = None
    if pending:
        remote = HTTPRangeFile(url)
        archive_bytes = remote.size
        with zipfile.ZipFile(remote) as archive:
            names = set(archive.namelist())
            for member, destination in pending:
                if member not in names:
                    raise FileNotFoundError(f"{member} missing from remote archive")
                payload = archive.read(member)
                if payload[:15].lower().startswith(b"<!doctype html") or payload[:6].lower() == b"<html>":
                    raise RuntimeError(f"download for {member} returned HTML")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
    for member, destination in items:
        records.append(
            {
                "member": member,
                "path": str(destination),
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "archive_bytes": archive_bytes,
                "reused_existing": (member, destination) not in pending_set,
            }
        )
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

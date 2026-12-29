"""Acquire ordinary Ensenso members for listed ROBI scenes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

from pose_verification.datasets.archives import extract_zip_members, sha256_file
from pose_verification.datasets.robi_inventory import (
    PILOT_SCENES,
    PILOT_SENSOR,
    parse_listed_view_ids,
)
from pose_verification.datasets.robi_layout import (
    ROBI_LAYOUTS,
    baseline_folder,
    category_layout,
)
from pose_verification.protocol.specification import TRANSFER_TARGETS

BASELINE_DOWNLOAD = (
    "https://drive.usercontent.google.com/download?"
    "id=1Ru3fmcYFBGOufGUp2jCkFaQgLCv7spIh&export=download&confirm=t"
)
BASELINE_URL = "https://drive.google.com/file/d/1Ru3fmcYFBGOufGUp2jCkFaQgLCv7spIh/view"
SCENE_SOURCES = {
    "chrome_screw": {
        "file_id": "1qqG0KVW6_Upxc95Wuk9HecR0JrxGZSd4",
        "archive": "Chrome_screw.zip",
        "root": "Chrome_screw/",
        "bytes": 3855038483,
    },
    "din_connector": {
        "file_id": "1NfHuroh76xL3AuvZOGCDR89RlNufsj9b",
        "archive": "DIN_connector.zip",
        "root": "DIN_connector/",
        "bytes": 3905289270,
    },
    "d_sub_connector": {
        "file_id": "1O914_sp1fnTQ8iN1bj0x_H--ZBhFf7OC",
        "archive": "DSub_connector.zip",
        "root": "DSub_connector/",
        "bytes": 3943736532,
    },
    "eye_bolt": {
        "file_id": "1LCUF0xis1PtsU6TRZPuqtS_r0om0VMUh",
        "archive": "Eye_bolt.zip",
        "root": "Eye_bolt/",
        "bytes": 3883927530,
    },
    "gear": {
        "file_id": "1qWcz7AD_9JwwFGskUfDFUirw0KOiGJ75",
        "archive": "Gear.zip",
        "root": "Gear/",
        "bytes": 3855307583,
    },
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download complete reserved ROBI scene archives and extract ordinary "
            "Ensenso lists, depth, camera metadata, annotations and PPF proposals."
        )
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument(
        "--categories",
        nargs="+",
        default=list(TRANSFER_TARGETS),
        choices=tuple(SCENE_SOURCES),
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument(
        "--mode",
        choices=("auto", "local", "remote"),
        default="local",
        help=(
            "local downloads or reuses complete archives; remote uses HTTP Range; "
            "auto prefers complete local archives and does not fall back to remote ZIP extraction."
        ),
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="download complete archives without extracting members",
    )
    args = parser.parse_args(argv)
    root = args.root
    started = time.perf_counter()
    archive_dir = root / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(root if root.exists() else Path("."))
    required = sum(SCENE_SOURCES[category]["bytes"] for category in args.categories)
    print(
        f"reserved archives estimated at {required} bytes; free disk {usage.free} bytes; "
        f"mode={args.mode}",
        flush=True,
    )
    if args.mode != "remote" and usage.free < required + 8 * 1024**3:
        raise RuntimeError(
            f"insufficient disk space: need about {required + 8 * 1024**3} bytes, "
            f"have {usage.free}"
        )

    records: list[dict[str, object]] = []
    for category in args.categories:
        source = SCENE_SOURCES[category]
        destination = archive_dir / source["archive"]
        url = _download_url(source["file_id"])
        complete = destination.is_file() and destination.stat().st_size == int(source["bytes"])
        if args.mode != "remote" and not args.skip_download and not complete:
            try:
                _download_archive(url, destination, expected_bytes=int(source["bytes"]))
                complete = True
            except RuntimeError as exc:
                print(f"download failed for {category}: {exc}", flush=True)
                records.append(
                    {
                        "category": category,
                        "source": f"https://drive.google.com/file/d/{source['file_id']}/view",
                        "path": str(destination),
                        "bytes": None,
                        "sha256": None,
                        "provenance": "download failed",
                        "backend": "unavailable",
                        "error": str(exc),
                    }
                )
                continue
        if args.mode != "remote" and not complete:
            raise FileNotFoundError(
                f"complete archive missing at {destination}; "
                "a partial download cannot establish archive identity"
            )
        if complete:
            digest = sha256_file(destination)
            records.append(
                {
                    "category": category,
                    "source": f"https://drive.google.com/file/d/{source['file_id']}/view",
                    "path": str(destination),
                    "bytes": destination.stat().st_size,
                    "sha256": digest,
                    "provenance": "newly observed complete-file byte hash",
                    "backend": "local",
                }
            )
        else:
            records.append(
                {
                    "category": category,
                    "source": f"https://drive.google.com/file/d/{source['file_id']}/view",
                    "path": str(destination),
                    "bytes": int(source["bytes"]),
                    "sha256": None,
                    "provenance": "complete-file hash unresolved; members read by HTTP Range",
                    "backend": "remote",
                }
            )
        if args.download_only or not complete:
            continue
        _extract_scene_members(
            root,
            category,
            url=url,
            local_path=destination if complete else None,
            source=source,
            mode="local" if complete else "remote",
        )
        _extract_ppf_members(root, category)

    cad_records = _extract_reserved_cad(root)
    baseline = archive_dir / "Baseline_results.zip"
    payload = {
        "elapsed_s": time.perf_counter() - started,
        "disk_free_bytes": shutil.disk_usage(root).free,
        "archives": records,
        "cad": cad_records,
        "ppf_source": None
        if not baseline.is_file()
        else {
            "path": str(baseline),
            "bytes": baseline.stat().st_size,
            "sha256": sha256_file(baseline),
            "source": BASELINE_URL,
            "provenance": "complete-file byte hash of the reused local archive",
        },
    }
    manifest = root / "acquisition_reserved_manifest.json"
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest}")
    return 0


def _download_url(file_id: str) -> str:
    return (
        "https://drive.usercontent.google.com/download?"
        f"id={file_id}&export=download&confirm=t"
    )


RANGE_CHUNK_BYTES = 8 * 1024 * 1024


def _download_archive(url: str, destination: Path, *, expected_bytes: int) -> None:
    if destination.is_file() and destination.stat().st_size == expected_bytes:
        print(f"reusing {destination}", flush=True)
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    existing = partial.stat().st_size if partial.is_file() else 0
    print(f"downloading {destination.name} from byte {existing}", flush=True)
    _download_full_response(url, partial, existing=existing, expected_bytes=expected_bytes)
    if not partial.is_file() or partial.stat().st_size != expected_bytes:
        size = partial.stat().st_size if partial.is_file() else 0
        raise RuntimeError(
            f"partial download cannot establish archive identity: {partial} "
            f"has {size} bytes, expected {expected_bytes}"
        )
    if not zipfile.is_zipfile(partial):
        raise RuntimeError(f"downloaded file is not a ZIP archive: {partial}")
    partial.replace(destination)
    digest = sha256_file(destination)
    print(f"verified {destination.name} bytes={expected_bytes} sha256={digest}", flush=True)


def _download_full_response(
    url: str,
    partial: Path,
    *,
    existing: int,
    expected_bytes: int,
) -> None:
    headers = {"User-Agent": "Mozilla/5.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        status = getattr(response, "status", None) or response.getcode()
        content_type = (response.headers.get("Content-Type") or "").lower()
        peek = response.read(256)
        if _looks_like_html(content_type, peek):
            title = _html_title(peek)
            raise RuntimeError(
                f"HTML error page while downloading {partial.name}: "
                f"status={status} content_type={content_type!r} title={title!r}"
            )
        if existing and status != 206:
            raise RuntimeError(
                f"resume requested for {partial.name} but server returned status {status}"
            )
        mode = "ab" if existing and status == 206 else "wb"
        written = existing if mode == "ab" else 0
        with partial.open(mode) as handle:
            handle.write(peek)
            written += len(peek)
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                if written == 0 and _looks_like_html("", chunk[:256]):
                    raise RuntimeError(
                        f"HTML error page while downloading {partial.name}"
                    )
                handle.write(chunk)
                written += len(chunk)
                if written == expected_bytes or written % (256 * 1024 * 1024) < 1024 * 1024:
                    print(
                        f"{partial.name}: {written}/{expected_bytes} bytes",
                        flush=True,
                    )


def _looks_like_html(content_type: str, payload: bytes) -> bool:
    if "text/html" in content_type:
        return True
    prefix = payload.lstrip()[:32].lower()
    return prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html")


def _html_title(payload: bytes) -> str:
    text = payload.decode("utf-8", "replace")
    start = text.lower().find("<title>")
    end = text.lower().find("</title>")
    if start >= 0 and end > start:
        return text[start + 7 : end]
    return text[:80]


def _download_complete_ranges(url: str, partial: Path, *, expected_bytes: int) -> None:
    written = partial.stat().st_size if partial.is_file() else 0
    mode = "ab" if written else "wb"
    with partial.open(mode) as handle:
        while written < expected_bytes:
            end = min(expected_bytes - 1, written + RANGE_CHUNK_BYTES - 1)
            chunk = _read_range(url, written, end)
            handle.write(chunk)
            written += len(chunk)
            if written == expected_bytes or written % (256 * 1024 * 1024) < RANGE_CHUNK_BYTES:
                print(f"{partial.name}: {written}/{expected_bytes} bytes", flush=True)


def _read_range(url: str, start: int, end: int) -> bytes:
    last_error: Exception | None = None
    requested = end - start + 1
    for attempt in range(3):
        retry_after = None
        try:
            request = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                status = getattr(response, "status", None) or response.getcode()
                retry_after = response.headers.get("Retry-After")
                content_type = (response.headers.get("Content-Type") or "").lower()
                payload = response.read()
                if "text/html" in content_type or payload[:15].lower().startswith(b"<!doctype html"):
                    raise RuntimeError(
                        "HTML or quota response during Range download; "
                        f"status={status} retry_after={retry_after}"
                    )
                if status != 206:
                    raise RuntimeError(f"range request was not honored: status {status}")
                content_range = response.headers.get("Content-Range") or ""
                if not content_range.startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError(f"unexpected Content-Range {content_range}")
                if len(payload) != requested:
                    raise RuntimeError(
                        f"range length {len(payload)} does not match requested {requested}"
                    )
                return payload
        except Exception as exc:
            last_error = exc
            if attempt + 1 == 3:
                break
            delay = 30.0 * (attempt + 1)
            if retry_after and str(retry_after).isdigit():
                delay = max(delay, float(retry_after))
            print(f"retrying range {start}-{end} after {exc} in {delay:.1f}s", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"range download failed for {start}-{end}: {last_error}") from last_error


def _extract_scene_members(
    root: Path,
    category: str,
    *,
    url: str,
    local_path: Path | None,
    source: dict[str, object],
    mode: str,
) -> None:
    spec = category_layout(category)
    folder = spec.folder
    list_items = []
    annotation_items = []
    for scene in PILOT_SCENES:
        list_items.append(
            (
                f"{folder}/Scene_{scene}/{PILOT_SENSOR}/list.txt",
                root / folder / f"Scene_{scene}" / PILOT_SENSOR / "list.txt",
            )
        )
        annotation_items.append(
            (
                f"{folder}/Scene_{scene}/GT_world2obj.json",
                root / folder / f"Scene_{scene}" / "GT_world2obj.json",
            )
        )
    extract_zip_members(
        url,
        list_items + annotation_items,
        index_path=root / "archives" / f"{category}_scenes_index.json",
        mode=mode,
        local_path=local_path,
        expected_bytes=int(source["bytes"]),
        expected_root=str(source["root"]),
    )
    depth_items = []
    for scene in PILOT_SCENES:
        list_path = root / folder / f"Scene_{scene}" / PILOT_SENSOR / "list.txt"
        for view_id in parse_listed_view_ids(list_path):
            depth_items.append(
                (
                    f"{folder}/Scene_{scene}/{PILOT_SENSOR}/Depth/DEPTH_view_{view_id}.png",
                    root
                    / folder
                    / f"Scene_{scene}"
                    / PILOT_SENSOR
                    / "Depth"
                    / f"DEPTH_view_{view_id}.png",
                )
            )
            depth_items.append(
                (
                    f"{folder}/Scene_{scene}/{PILOT_SENSOR}/Depth/DEPTH_view_{view_id}.json",
                    root
                    / folder
                    / f"Scene_{scene}"
                    / PILOT_SENSOR
                    / "Depth"
                    / f"DEPTH_view_{view_id}.json",
                )
            )
    extract_zip_members(
        url,
        depth_items,
        index_path=root / "archives" / f"{category}_scenes_index.json",
        progress=_progress(category),
        mode=mode,
        local_path=local_path,
        expected_bytes=int(source["bytes"]),
        expected_root=str(source["root"]),
    )


def _extract_ppf_members(root: Path, category: str) -> None:
    spec = category_layout(category)
    source_folder = baseline_folder(category)
    archive_path = root / "archives" / "Baseline_results.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(f"PPF source archive missing at {archive_path}")
    items = []
    for scene in PILOT_SCENES:
        list_path = root / spec.folder / f"Scene_{scene}" / PILOT_SENSOR / "list.txt"
        for view_id in parse_listed_view_ids(list_path):
            items.append(
                (
                    (
                        f"Baseline_results/{PILOT_SENSOR}/{source_folder}/PPF/"
                        f"Scene{scene}/view_{view_id}.json"
                    ),
                    (
                        root
                        / "baseline"
                        / PILOT_SENSOR
                        / spec.folder
                        / "PPF"
                        / f"Scene{scene}"
                        / f"view_{view_id}.json"
                    ),
                )
            )
    extract_zip_members(
        str(archive_path),
        items,
        index_path=root / "archives" / "baseline_index.json",
        progress=_progress(f"{category}-ppf"),
        mode="local",
        local_path=archive_path,
        expected_bytes=182785489,
        expected_root="Baseline_results/",
    )


def _extract_reserved_cad(root: Path) -> list[dict[str, object]]:
    archive_path = root / "archives" / "_CAD_models.zip"
    if not archive_path.is_file():
        raise FileNotFoundError(f"CAD archive missing at {archive_path}")
    records = []
    cad_dir = root / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for category in TRANSFER_TARGETS:
            spec = ROBI_LAYOUTS[category]
            member = f"_CAD_models/{spec.cad_name}"
            destination = cad_dir / spec.cad_name
            if destination.is_file() and destination.stat().st_size > 0:
                records.append(
                    {
                        "category": category,
                        "member": member,
                        "path": str(destination),
                        "sha256": sha256_file(destination),
                        "reused_existing": True,
                    }
                )
                continue
            payload = archive.read(member)
            destination.write_bytes(payload)
            records.append(
                {
                    "category": category,
                    "member": member,
                    "path": str(destination),
                    "bytes": destination.stat().st_size,
                    "sha256": sha256_file(destination),
                    "reused_existing": False,
                }
            )
    return records


def _progress(label: str):
    def report(index: int, total: int, member: str, requests: int) -> None:
        if index == 1 or index == total or index % 50 == 0:
            print(
                f"{label}: extracted {index}/{total} {member} requests={requests}",
                flush=True,
            )

    return report


if __name__ == "__main__":
    raise SystemExit(main())

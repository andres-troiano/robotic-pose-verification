"""Acquire ordinary Ensenso members for every listed development view."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
import zipfile

from pose_verification.cli.acquire_robi_views import (
    BASELINE_DOWNLOAD,
    BASELINE_URL,
    CAD_URL,
    EXPECTED_ARCHIVE_BYTES,
    EXPECTED_ARCHIVE_ROOTS,
    LOCAL_ARCHIVES,
    SCENE_DOWNLOADS,
    TOOLKIT_CAMERA,
    TOOLKIT_REV,
)
from pose_verification.datasets.archives import (
    ACQUISITION_MODES,
    extract_zip_members,
    sha256_file,
)
from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    PILOT_SCENES,
    PILOT_SENSOR,
    listed_development_inventory,
    scene_archive_members,
    view_paths,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Acquire listed Tube fitting and Zigzag Ensenso views."
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument(
        "--mode",
        choices=ACQUISITION_MODES,
        default="auto",
        help="local uses archives only; remote uses HTTP Range; auto prefers local archives.",
    )
    args = parser.parse_args(argv)
    root = args.root
    started = time.perf_counter()
    usage = shutil.disk_usage(root if root.exists() else Path("."))
    _ensure_cad_meshes(root)
    _ensure_scene_lists(root, args.mode)
    inventory = listed_development_inventory(root)
    estimated_bytes = _estimate_download_bytes(root, inventory)
    print(
        f"listed views: {len(inventory)}; missing members estimated at "
        f"{estimated_bytes} bytes; free disk {usage.free} bytes; mode={args.mode}",
        flush=True,
    )
    if usage.free < estimated_bytes * 3:
        raise RuntimeError(
            f"insufficient disk space: need about {estimated_bytes * 3} bytes, "
            f"have {usage.free}"
        )
    records: list[dict[str, object]] = [
        {
            "disk_free_bytes": usage.free,
            "disk_total_bytes": usage.total,
            "n_listed_views": len(inventory),
            "estimated_download_bytes": estimated_bytes,
            "mode": args.mode,
        }
    ]

    cad_dir = root / "cad"
    for name in ("Tube_fitting.stl", "Zigzag.stl", "readme.txt"):
        path = cad_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"CAD file missing at {path}")
        records.append(
            {
                "source": CAD_URL,
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "reused_existing": True,
            }
        )

    camera_path = root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"
    if not camera_path.is_file():
        raise FileNotFoundError(f"pinned camera file missing at {camera_path}")
    records.append(
        {
            "source": TOOLKIT_CAMERA,
            "revision": TOOLKIT_REV,
            "path": str(camera_path),
            "bytes": camera_path.stat().st_size,
            "sha256": sha256_file(camera_path),
            "reused_existing": True,
        }
    )

    scene_items: dict[str, list[tuple[str, Path]]] = {"tube_fitting": [], "zigzag": []}
    baseline_items: list[tuple[str, Path]] = []
    seen_scene_files: set[Path] = set()
    for view in inventory:
        paths = view_paths(root, view)
        members = scene_archive_members(view)
        for key in ("annotations", "view_list"):
            destination = getattr(paths, key)
            if destination not in seen_scene_files:
                scene_items[view.category].append((members[key], destination))
                seen_scene_files.add(destination)
        scene_items[view.category].extend(
            [
                (members["depth"], paths.depth),
                (members["depth_meta"], paths.depth_meta),
            ]
        )
        baseline_items.append((members["predictions"], paths.predictions))

    index_dir = root / "archives"
    archive_records = []
    for category, items in scene_items.items():
        download, source = SCENE_DOWNLOADS[category]
        extracted = _extract_with_resume(
            download,
            items,
            index_path=index_dir / f"{category}_scenes_index.json",
            progress=_progress(category),
            mode=args.mode,
            local_path=index_dir / LOCAL_ARCHIVES[category],
            expected_bytes=EXPECTED_ARCHIVE_BYTES[category],
            expected_root=EXPECTED_ARCHIVE_ROOTS[category],
        )
        archive_records.append(_archive_record(extracted, source, args.mode))
        for record in extracted:
            record["source"] = source
            records.append(record)

    extracted = _extract_with_resume(
        BASELINE_DOWNLOAD,
        baseline_items,
        index_path=index_dir / "baseline_index.json",
        progress=_progress("baseline"),
        mode=args.mode,
        local_path=index_dir / LOCAL_ARCHIVES["baseline"],
        expected_bytes=EXPECTED_ARCHIVE_BYTES["baseline"],
        expected_root=EXPECTED_ARCHIVE_ROOTS["baseline"],
    )
    archive_records.append(_archive_record(extracted, BASELINE_URL, args.mode))
    for record in extracted:
        record["source"] = BASELINE_URL
        records.append(record)

    manifest = root / "acquisition_development_manifest.json"
    payload = {
        "n_listed_views": len(inventory),
        "mode": args.mode,
        "elapsed_s": time.perf_counter() - started,
        "archives": archive_records,
        "records": records,
    }
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest}")
    return 0


def _ensure_cad_meshes(root: Path) -> None:
    cad_dir = root / "cad"
    required = ("Tube_fitting.stl", "Zigzag.stl", "readme.txt")
    if all((cad_dir / name).is_file() and (cad_dir / name).stat().st_size > 0 for name in required):
        return
    cad_zip = root / "archives" / "_CAD_models.zip"
    if not cad_zip.is_file():
        raise FileNotFoundError(
            f"CAD meshes missing under {cad_dir} and CAD archive missing at {cad_zip}"
        )
    cad_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cad_zip) as archive:
        for member, name in (
            ("_CAD_models/Tube_fitting.stl", "Tube_fitting.stl"),
            ("_CAD_models/Zigzag.stl", "Zigzag.stl"),
            ("_CAD_models/readme.txt", "readme.txt"),
        ):
            destination = cad_dir / name
            if destination.is_file() and destination.stat().st_size > 0:
                continue
            destination.write_bytes(archive.read(member))


def _ensure_scene_lists(root: Path, mode: str) -> None:
    index_dir = root / "archives"
    for category in ("tube_fitting", "zigzag"):
        spec = CATEGORIES[category]
        missing: list[tuple[str, Path]] = []
        for scene in PILOT_SCENES:
            destination = (
                root / spec.folder / f"Scene_{scene}" / PILOT_SENSOR / "list.txt"
            )
            if destination.is_file() and destination.stat().st_size > 0:
                continue
            missing.append(
                (
                    f"{spec.folder}/Scene_{scene}/{PILOT_SENSOR}/list.txt",
                    destination,
                )
            )
        if not missing:
            continue
        download, _source = SCENE_DOWNLOADS[category]
        extract_zip_members(
            download,
            missing,
            index_path=index_dir / f"{category}_scenes_index.json",
            mode=mode,
            local_path=index_dir / LOCAL_ARCHIVES[category],
            expected_bytes=EXPECTED_ARCHIVE_BYTES[category],
            expected_root=EXPECTED_ARCHIVE_ROOTS[category],
        )


def _estimate_download_bytes(root: Path, inventory) -> int:
    missing = 0
    for view in inventory:
        paths = view_paths(root, view)
        for path, fallback in (
            (paths.depth, 700_000),
            (paths.depth_meta, 1_200),
            (paths.predictions, 5_000),
        ):
            if not path.is_file() or path.stat().st_size == 0:
                missing += fallback
    return missing


def _extract_with_resume(url, items, *, index_path, progress, mode, local_path, expected_bytes, expected_root):
    last_error = None
    attempts = 1 if mode == "local" else 6
    for attempt in range(attempts):
        try:
            return extract_zip_members(
                url,
                items,
                index_path=index_path,
                progress=progress,
                mode=mode,
                local_path=local_path,
                expected_bytes=expected_bytes,
                expected_root=expected_root,
            )
        except RuntimeError as exc:
            last_error = exc
            if mode == "local" or attempt + 1 == attempts:
                break
            print(f"archive extract retry {attempt + 1}/{attempts} after {exc}", flush=True)
            time.sleep(min(60.0, 5.0 * (2**attempt)))
    raise RuntimeError(f"archive extract failed for {url}: {last_error}") from last_error


def _archive_record(extracted, source: str, mode: str) -> dict[str, object]:
    first = extracted[0] if extracted else {}
    return {
        "source": source,
        "mode": mode,
        "backend": first.get("backend"),
        "archive_path": first.get("source"),
        "archive_bytes": first.get("archive_bytes"),
        "archive_sha256": first.get("archive_sha256"),
        "n_members": len(extracted),
        "n_reused": sum(1 for record in extracted if record.get("reused_existing")),
    }


def _progress(label: str):
    def report(index: int, total: int, member: str, requests: int) -> None:
        if index == 1 or index == total or index % 25 == 0:
            print(
                f"{label}: extracted {index}/{total} {member} requests={requests}",
                flush=True,
            )

    return report


if __name__ == "__main__":
    raise SystemExit(main())

"""Acquire the ROBI members needed for the development view inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

from pose_verification.datasets.archives import extract_zip_members, sha256_file
from pose_verification.datasets.robi_inventory import (
    development_view_inventory,
    scene_archive_members,
    view_paths,
)

CAD_URL = "https://drive.google.com/file/d/1WkL4DHY-HpwsOIJ3f0Ef4EZg2V4fLpT2/view"
TUBE_URL = "https://drive.google.com/file/d/17HwGES3oqTo4ASOwoFxX4Xz6rdLI0RJt/view"
TUBE_DOWNLOAD = (
    "https://drive.usercontent.google.com/download?"
    "id=17HwGES3oqTo4ASOwoFxX4Xz6rdLI0RJt&export=download&confirm=t"
)
ZIGZAG_URL = "https://drive.google.com/file/d/1lc2yNZo2W8cnd8oUe6Vb5cdUnR1t8YTK/view"
ZIGZAG_DOWNLOAD = (
    "https://drive.usercontent.google.com/download?"
    "id=1lc2yNZo2W8cnd8oUe6Vb5cdUnR1t8YTK&export=download&confirm=t"
)
BASELINE_URL = "https://drive.google.com/file/d/1Ru3fmcYFBGOufGUp2jCkFaQgLCv7spIh/view"
BASELINE_DOWNLOAD = (
    "https://drive.usercontent.google.com/download?"
    "id=1Ru3fmcYFBGOufGUp2jCkFaQgLCv7spIh&export=download&confirm=t"
)
TOOLKIT_REV = "228e67cda9aa49aca3ea03d293948ccad1b06d57"
TOOLKIT_CAMERA = (
    "https://raw.githubusercontent.com/junyang224/ROBI_Toolkit/"
    f"{TOOLKIT_REV}/cam/Ensenso_DEPTH.yml"
)
SCENE_DOWNLOADS = {
    "tube_fitting": (TUBE_DOWNLOAD, TUBE_URL),
    "zigzag": (ZIGZAG_DOWNLOAD, ZIGZAG_URL),
}
LOCAL_ARCHIVES = {
    "tube_fitting": "Tube_fitting.zip",
    "zigzag": "Zigzag.zip",
    "baseline": "Baseline_results.zip",
}
EXPECTED_ARCHIVE_BYTES = {
    "tube_fitting": 3846339047,
    "zigzag": 3994906786,
    "baseline": 182785489,
}
EXPECTED_ARCHIVE_ROOTS = {
    "tube_fitting": "Tube_fitting/",
    "zigzag": "Zigzag/",
    "baseline": "Baseline_results/",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Acquire ordinary Ensenso view-10 members for the development inventory."
    )
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.root
    records: list[dict[str, object]] = []

    cad_zip = root / "archives" / "_CAD_models.zip"
    if not cad_zip.is_file():
        raise FileNotFoundError(
            f"CAD archive missing at {cad_zip}; acquire it before extracting meshes"
        )
    cad_dir = root / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cad_zip) as archive:
        for member, name in (
            ("_CAD_models/Tube_fitting.stl", "Tube_fitting.stl"),
            ("_CAD_models/Zigzag.stl", "Zigzag.stl"),
            ("_CAD_models/readme.txt", "readme.txt"),
        ):
            destination = cad_dir / name
            if not destination.is_file():
                destination.write_bytes(archive.read(member))
            records.append(
                {
                    "source": CAD_URL,
                    "member": member,
                    "path": str(destination),
                    "bytes": destination.stat().st_size,
                    "sha256": sha256_file(destination),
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

    views = development_view_inventory()
    scene_items: dict[str, list[tuple[str, Path]]] = {"tube_fitting": [], "zigzag": []}
    baseline_items: list[tuple[str, Path]] = []
    for view in views:
        paths = view_paths(root, view)
        members = scene_archive_members(view)
        scene_items[view.category].extend(
            [
                (members["annotations"], paths.annotations),
                (members["view_list"], paths.view_list),
                (members["depth"], paths.depth),
                (members["depth_meta"], paths.depth_meta),
            ]
        )
        baseline_items.append((members["predictions"], paths.predictions))

    for category, items in scene_items.items():
        download, source = SCENE_DOWNLOADS[category]
        extracted = extract_zip_members(download, items)
        for record in extracted:
            record["source"] = source
            records.append(record)

    extracted = extract_zip_members(BASELINE_DOWNLOAD, baseline_items)
    for record in extracted:
        record["source"] = BASELINE_URL
        records.append(record)

    manifest = root / "acquisition_views_manifest.json"
    manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

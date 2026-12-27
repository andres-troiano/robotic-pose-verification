"""Acquire the ROBI files needed for one Tube fitting view."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

from pose_verification.datasets.archives import extract_zip_member, sha256_file

CAD_URL = "https://drive.google.com/file/d/1WkL4DHY-HpwsOIJ3f0Ef4EZg2V4fLpT2/view"
CAD_DOWNLOAD = (
    "https://drive.usercontent.google.com/download?"
    "id=1WkL4DHY-HpwsOIJ3f0Ef4EZg2V4fLpT2&export=download"
)
TUBE_URL = "https://drive.google.com/file/d/17HwGES3oqTo4ASOwoFxX4Xz6rdLI0RJt/view"
TUBE_DOWNLOAD = (
    "https://drive.usercontent.google.com/download?"
    "id=17HwGES3oqTo4ASOwoFxX4Xz6rdLI0RJt&export=download&confirm=t"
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acquire one ROBI view into local storage.")
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.root
    records = []

    cad_zip = root / "archives" / "_CAD_models.zip"
    _download(CAD_DOWNLOAD, cad_zip)
    cad_dir = root / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cad_zip) as archive:
        for member, name in (
            ("_CAD_models/Tube_fitting.stl", "Tube_fitting.stl"),
            ("_CAD_models/readme.txt", "readme.txt"),
        ):
            payload = archive.read(member)
            destination = cad_dir / name
            destination.write_bytes(payload)
            records.append(
                {
                    "source": CAD_URL,
                    "member": member,
                    "path": str(destination),
                    "bytes": len(payload),
                    "sha256": sha256_file(destination),
                }
            )
    records.append(
        {
            "source": CAD_URL,
            "member": "_CAD_models.zip",
            "path": str(cad_zip),
            "bytes": cad_zip.stat().st_size,
            "sha256": sha256_file(cad_zip),
        }
    )

    camera_path = root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"
    _download(TOOLKIT_CAMERA, camera_path)
    records.append(
        {
            "source": TOOLKIT_CAMERA,
            "revision": TOOLKIT_REV,
            "path": str(camera_path),
            "bytes": camera_path.stat().st_size,
            "sha256": sha256_file(camera_path),
        }
    )

    members = [
        (
            TUBE_DOWNLOAD,
            TUBE_URL,
            "Tube_fitting/Scene_4/GT_world2obj.json",
            root / "Tube_fitting/Scene_4/GT_world2obj.json",
        ),
        (
            TUBE_DOWNLOAD,
            TUBE_URL,
            "Tube_fitting/Scene_4/Ensenso/list.txt",
            root / "Tube_fitting/Scene_4/Ensenso/list.txt",
        ),
        (
            TUBE_DOWNLOAD,
            TUBE_URL,
            "Tube_fitting/Scene_4/Ensenso/Depth/DEPTH_view_10.png",
            root / "Tube_fitting/Scene_4/Ensenso/Depth/DEPTH_view_10.png",
        ),
        (
            TUBE_DOWNLOAD,
            TUBE_URL,
            "Tube_fitting/Scene_4/Ensenso/Depth/DEPTH_view_10.json",
            root / "Tube_fitting/Scene_4/Ensenso/Depth/DEPTH_view_10.json",
        ),
        (
            BASELINE_DOWNLOAD,
            BASELINE_URL,
            "Baseline_results/Ensenso/Tube_fitting/PPF/Scene4/view_10.json",
            root / "baseline/Ensenso/Tube_fitting/PPF/Scene4/view_10.json",
        ),
    ]
    for download, source, member, destination in members:
        info = extract_zip_member(download, member, destination)
        info["source"] = source
        records.append(info)

    manifest = root / "acquisition_manifest.json"
    manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest}")
    return 0


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read()
    if payload[:15].lower().startswith(b"<!doctype html") or payload[:6].lower() == b"<html>":
        raise RuntimeError(f"HTML response from {url}")
    destination.write_bytes(payload)
    _ = shutil


if __name__ == "__main__":
    raise SystemExit(main())

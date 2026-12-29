"""Compare extracted scene files with the archives they came from.

An archive hash says nothing about files that were extracted from it and can be edited
later. These functions read real inputs, so a caller needs its own authorization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import re
import zipfile

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_inventory import (
    PILOT_GENERATOR,
    PILOT_SCENES,
    PILOT_SENSOR,
    parse_listed_view_ids,
)
from pose_verification.datasets.robi_layout import baseline_folder, category_layout

PPF_ARCHIVE = "Baseline_results.zip"
CAD_ARCHIVE = "_CAD_models.zip"
CALIBRATION = Path("toolkit") / "cam" / "Ensenso_DEPTH.yml"


def check_extracted_inputs(
    root: Path,
    categories: Sequence[str],
    *,
    archives: Mapping[str, str],
    calibration_sha256: str,
) -> dict[str, object]:
    """Compare every file a structural check or reconstruction reads with its archive.

    ``archives`` maps each category, ``ppf`` and ``cad`` to the original archive hash.
    """

    root = Path(root)
    problems: list[str] = []
    checked: list[Path] = []
    opened = {
        name: _verified_archive(root, file, archives.get(name), problems)
        for name, file in (
            ("ppf", PPF_ARCHIVE),
            ("cad", CAD_ARCHIVE),
            *((category, f"{category_layout(category).folder}.zip") for category in categories),
        )
    }
    try:
        for category in categories:
            for source, member, path in _members(root, category, problems):
                if opened[source] is None:
                    continue
                problem = _member_problem(opened[source], member, path)
                if problem:
                    problems.append(f"{problem}: {path.relative_to(root)}")
                else:
                    checked.append(path)
    finally:
        for archive in opened.values():
            if archive is not None:
                archive.close()
    calibration = root / CALIBRATION
    if not calibration.is_file() or sha256_file(calibration) != calibration_sha256:
        problems.append("camera calibration differs from its recorded hash")
    else:
        checked.append(calibration)
    return {
        "categories": list(categories),
        "archives": dict(archives),
        "n_files": len(checked),
        "latest_modified_ns": max((path.stat().st_mtime_ns for path in checked), default=None),
        "problems": problems,
    }


def additional_scene_folders(root: Path, categories: Sequence[str]) -> list[str]:
    """Name scene folders outside the planned scenes, which the inventory never reads."""

    root = Path(root)
    found = []
    for category in categories:
        folder = category_layout(category).folder
        for base, prefix in (
            (root / folder, "Scene_"),
            (root / "baseline" / PILOT_SENSOR / folder / PILOT_GENERATOR, "Scene"),
        ):
            if not base.is_dir():
                raise FileNotFoundError(f"scene folder is missing: {base}")
            planned = {f"{prefix}{scene}" for scene in PILOT_SCENES}
            found += [
                path.relative_to(root).as_posix()
                for path in sorted(base.iterdir())
                if path.is_dir()
                and re.match(r"scene", path.name, re.IGNORECASE)
                and path.name not in planned
            ]
    return found


def _verified_archive(
    root: Path, file: str, expected: str | None, problems: list[str]
) -> zipfile.ZipFile | None:
    path = root / "archives" / file
    if expected is None:
        problems.append(f"original archive hash is unknown: {file}")
    elif not path.is_file():
        problems.append(f"archive is missing: {file}")
    elif sha256_file(path) != expected:
        problems.append(f"archive differs from its original hash: {file}")
    else:
        return zipfile.ZipFile(path)
    return None


def _members(root: Path, category: str, problems: list[str]):
    """List (archive, member, extracted path) in the layout used by scene acquisition."""

    spec = category_layout(category)
    yield "cad", f"_CAD_models/{spec.cad_name}", root / "cad" / spec.cad_name
    for scene in PILOT_SCENES:
        scene_member = f"{spec.folder}/Scene_{scene}"
        listing = f"{scene_member}/{PILOT_SENSOR}/list.txt"
        for member in (listing, f"{scene_member}/GT_world2obj.json"):
            yield category, member, root / member
        if not (root / listing).is_file():
            continue
        try:
            views = parse_listed_view_ids(root / listing)
        except ValueError as exc:
            problems.append(f"unreadable view list {listing}: {exc}")
            continue
        for view in views:
            for suffix in ("png", "json"):
                member = f"{scene_member}/{PILOT_SENSOR}/Depth/DEPTH_view_{view}.{suffix}"
                yield category, member, root / member
            proposals = f"{PILOT_GENERATOR}/Scene{scene}/view_{view}.json"
            yield (
                "ppf",
                f"Baseline_results/{PILOT_SENSOR}/{baseline_folder(category)}/{proposals}",
                root / "baseline" / PILOT_SENSOR / spec.folder / proposals,
            )


def _member_problem(archive: zipfile.ZipFile, member: str, path: Path) -> str | None:
    if not path.is_file():
        return "extracted file is missing"
    try:
        original = archive.read(member)
    except KeyError:
        return "extracted file is not in its archive"
    return None if path.read_bytes() == original else "extracted file differs from its archive"

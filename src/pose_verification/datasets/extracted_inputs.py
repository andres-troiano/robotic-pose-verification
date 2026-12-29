"""Compare extracted scene files with the archives they came from.

An archive hash says nothing about files that were extracted from it and can be edited
later. These functions read real inputs, so a caller needs its own authorization. They
compare bytes only: no pose, label or image is interpreted.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import zipfile
import zlib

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
CHUNK_BYTES = 1 << 20
MAX_LIST_BYTES = 1 << 20
# Everything these libraries raise for a damaged, encrypted or unsupported member.
_ARCHIVE_ERRORS = (OSError, EOFError, RuntimeError, ValueError, zipfile.BadZipFile, zlib.error)


@dataclass(frozen=True)
class RequiredFile:
    """One extracted file, the archive member it must equal and what it contains."""

    source: str
    member: str
    path: str
    kind: str
    category: str


def archive_files(categories: Sequence[str]) -> dict[str, str]:
    """Map each source to its archive. Only proposals and CAD share one archive."""

    return {
        "ppf": PPF_ARCHIVE,
        "cad": CAD_ARCHIVE,
        **{category: f"{category_layout(category).folder}.zip" for category in categories},
    }


def required_files(
    categories: Sequence[str], views: Mapping[tuple[str, int], Sequence[int]]
) -> Iterator[RequiredFile]:
    """List every file that a structural check or reconstruction reads, except calibration."""

    for category in categories:
        spec = category_layout(category)
        yield RequiredFile(
            "cad", f"_CAD_models/{spec.cad_name}", f"cad/{spec.cad_name}", "CAD members", category
        )
        for scene in PILOT_SCENES:
            folder = f"{spec.folder}/Scene_{scene}"
            for name, kind in (
                (f"{folder}/{PILOT_SENSOR}/list.txt", "view lists"),
                (f"{folder}/GT_world2obj.json", "annotations"),
            ):
                yield RequiredFile(category, name, name, kind, category)
            for view in views.get((category, scene), ()):
                for suffix, kind in (("png", "depth"), ("json", "camera metadata")):
                    name = f"{folder}/{PILOT_SENSOR}/Depth/DEPTH_view_{view}.{suffix}"
                    yield RequiredFile(category, name, name, kind, category)
                # The archive and the extracted tree can spell the same category differently.
                name = f"{PILOT_GENERATOR}/Scene{scene}/view_{view}.json"
                yield RequiredFile(
                    "ppf",
                    f"Baseline_results/{PILOT_SENSOR}/{baseline_folder(category)}/{name}",
                    f"baseline/{PILOT_SENSOR}/{spec.folder}/{name}",
                    "PPF proposals",
                    category,
                )


def check_extracted_inputs(
    root: Path,
    categories: Sequence[str],
    *,
    archives: Mapping[str, str],
    calibration_sha256: str,
) -> dict[str, object]:
    """Compare every file a structural check or reconstruction reads with its archive.

    ``archives`` maps each category, ``ppf`` and ``cad`` to the original archive hash. The
    required views come from the archived lists, so an edited local list cannot hide a
    view. Each archive is hashed and read once through one open file.
    """

    root = Path(root)
    if len(set(categories)) != len(categories):
        raise ValueError("categories must be unique")
    problems: list[str] = []
    files: dict[str, dict[str, object]] = {}
    archive_records: dict[str, dict[str, object]] = {}
    links: dict[Path, bool] = {}
    with ExitStack() as stack:
        opened = {
            name: _open_archive(stack, root, file, archives.get(name), problems, archive_records)
            for name, file in archive_files(categories).items()
        }
        views = _archived_views(opened, categories, problems)
        required = list(required_files(categories, views))
        for name, archive in opened.items():
            if archive is None:
                continue
            problems += archive.scene_problems(name, categories)
            members = []
            for item in required:
                if item.source == name:
                    info = archive.member(item, problems)
                    if info is not None:
                        members.append((info.header_offset, item, info))
            # Archive order keeps the read sequential.
            for _offset, item, info in sorted(members, key=lambda entry: entry[0]):
                record = _compared(archive.zip, info, root, item.path, links, problems)
                if record is not None:
                    files[item.path] = {"source": name, "member": item.member, **record}
    record = _hashed(root, CALIBRATION.as_posix(), links, problems)
    if record is None or record["sha256"] != calibration_sha256:
        problems.append("camera calibration differs from its recorded hash")
    else:
        files[CALIBRATION.as_posix()] = {"source": "calibration", "member": None, **record}
    problems += _shared_paths(files)
    problems += unlisted_view_files(root, categories, views)
    problems += _case_variants(root, categories)
    problems += changed_inputs(root, {**archive_records, **files})
    return {
        "categories": list(categories),
        "archives": dict(archives),
        "n_files": len(files),
        "latest_modified_ns": max((item["modified_ns"] for item in files.values()), default=None),
        "problems": problems,
        "views": [
            [category, scene, list(numbers)] for (category, scene), numbers in views.items()
        ],
        "files": dict(sorted(files.items())),
        "archive_files": archive_records,
        "unlisted_archive_members": sum(
            archive.unlisted_views({item.member for item in required})
            for archive in opened.values()
            if archive is not None
        ),
    }


def changed_inputs(root: Path, records: Mapping[str, Mapping[str, object]]) -> list[str]:
    """Compare recorded files with their current metadata. No content is read.

    The change time also moves when content is edited and the modification time restored.
    """

    links: dict[Path, bool] = {}
    problems = []
    for name, record in records.items():
        problem = _unsafe_path(Path(root), name, links)
        if problem is None and _metadata(os.stat(Path(root) / name)) != {
            field: record[field] for field in ("bytes", "modified_ns", "changed_ns", "inode")
        }:
            problem = "file changed after its bytes were compared"
        if problem:
            problems.append(f"{problem}: {name}")
    return problems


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


def unlisted_view_files(
    root: Path, categories: Sequence[str], views: Mapping[tuple[str, int], Sequence[int]]
) -> list[str]:
    """Report view files of planned scenes that no list names. Other files are ignored.

    A scene without a readable list is skipped here, because the list itself is reported.
    """

    planned = {item.path for item in required_files(categories, views)}
    problems = []
    for category in categories:
        folder = category_layout(category).folder
        for scene in PILOT_SCENES:
            if (category, scene) not in views:
                continue
            for base, pattern in (
                (f"{folder}/Scene_{scene}/{PILOT_SENSOR}/Depth", r"DEPTH_view_.*\.(png|json)"),
                (
                    f"baseline/{PILOT_SENSOR}/{folder}/{PILOT_GENERATOR}/Scene{scene}",
                    r"view_.*\.json",
                ),
            ):
                if not (Path(root) / base).is_dir():
                    continue  # Each missing file is already reported by name.
                problems += [
                    f"extracted view file is in no view list: {base}/{name}"
                    for name in sorted(os.listdir(Path(root) / base))
                    if re.fullmatch(pattern, name, re.IGNORECASE)
                    and f"{base}/{name}" not in planned
                ]
    return problems


class _Archive:
    """One verified archive with every member name, including repeated ones."""

    def __init__(self, handle) -> None:
        self.zip = zipfile.ZipFile(handle)
        self.members = {info.filename: info for info in self.zip.infolist()}
        self.count = Counter(info.filename for info in self.zip.infolist())
        self.folded = Counter(info.filename.casefold() for info in self.zip.infolist())

    def member(self, item: RequiredFile, problems: list[str]) -> zipfile.ZipInfo | None:
        info = self.members.get(item.member)
        if info is None:
            problem = "required file is not in its archive"
        elif self.count[item.member] > 1:
            problem = "archive holds a required member more than once"
        elif self.folded[item.member.casefold()] > 1:
            problem = "archive member name differs from another only by case"
        elif stat.S_ISLNK(info.external_attr >> 16):
            problem = "archive member is a link"
        else:
            return info
        problems.append(f"{problem}: {item.member}")
        return None

    def scene_problems(self, source: str, categories: Sequence[str]) -> list[str]:
        """Compare the archived scene folders with the planned scenes."""

        if source == "cad":
            return []
        bases = (
            {
                f"Baseline_results/{PILOT_SENSOR}/{baseline_folder(name)}/{PILOT_GENERATOR}": "Scene"
                for name in categories
            }
            if source == "ppf"
            else {category_layout(source).folder: "Scene_"}
        )
        found: dict[str, set[str]] = {base: set() for base in bases}
        for name in self.members:
            for base in bases:
                if name.startswith(f"{base}/"):
                    head, separator, _rest = name[len(base) + 1 :].partition("/")
                    if separator and re.match(r"scene", head, re.IGNORECASE):
                        found[base].add(head)
        problems = []
        for base, prefix in bases.items():
            planned = {f"{prefix}{scene}" for scene in PILOT_SCENES}
            problems += [
                f"planned scene is missing from its archive: {base}/{name}"
                for name in sorted(planned - found[base])
            ]
            problems += [
                f"archive holds an unplanned scene: {base}/{name}"
                for name in sorted(found[base] - planned)
            ]
        return problems

    def unlisted_views(self, required: set[str]) -> int:
        """Count archived view files that no list names. They were never extracted."""

        pattern = re.compile(
            rf"([^/]+/Scene_\d+/{PILOT_SENSOR}/Depth/DEPTH_view_[^/]*\.(png|json))"
            rf"|(Baseline_results/{PILOT_SENSOR}/[^/]+/{PILOT_GENERATOR}/Scene\d+/view_[^/]*\.json)"
        )
        return sum(bool(pattern.fullmatch(name)) and name not in required for name in self.members)


class _ArchivedList:
    """Let the shared list parser read an archived list."""

    def __init__(self, archive: _Archive, member: str) -> None:
        self._archive, self._member = archive, member

    def read_text(self, encoding: str) -> str:
        with self._archive.zip.open(self._member) as handle:
            content = handle.read(MAX_LIST_BYTES + 1)
        if len(content) > MAX_LIST_BYTES:
            raise ValueError("view list is too large")
        return content.decode(encoding)

    def __str__(self) -> str:
        return self._member


def _open_archive(
    stack: ExitStack,
    root: Path,
    file: str,
    expected: str | None,
    problems: list[str],
    records: dict[str, dict[str, object]],
) -> _Archive | None:
    name = f"archives/{file}"
    if expected is None:
        problems.append(f"original archive hash is unknown: {file}")
        return None
    if not (root / name).is_file():
        problems.append(f"archive is missing: {file}")
        return None
    unsafe = _unsafe_path(root, name, {})
    if unsafe:
        problems.append(f"{unsafe}: {name}")
        return None
    handle = stack.enter_context((root / name).open("rb"))
    before = _metadata(os.fstat(handle.fileno()))
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
        digest.update(block)
    if digest.hexdigest() != expected:
        problems.append(f"archive differs from its original hash: {file}")
        return None
    records[name] = {"sha256": expected, **before}
    try:
        return _Archive(handle)
    except _ARCHIVE_ERRORS as exc:
        problems.append(f"archive is unreadable: {file}: {type(exc).__name__}")
        return None


def _archived_views(
    opened: Mapping[str, _Archive | None], categories: Sequence[str], problems: list[str]
) -> dict[tuple[str, int], list[int]]:
    views: dict[tuple[str, int], list[int]] = {}
    for category in categories:
        archive = opened[category]
        if archive is None:
            continue
        for scene in PILOT_SCENES:
            member = f"{category_layout(category).folder}/Scene_{scene}/{PILOT_SENSOR}/list.txt"
            if archive.count[member] != 1:
                continue  # Reported with the other required members.
            try:
                views[category, scene] = parse_listed_view_ids(_ArchivedList(archive, member))
            except _ARCHIVE_ERRORS as exc:
                problems.append(f"unreadable view list {member}: {exc}")
    return views


def _compared(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    root: Path,
    name: str,
    links: dict[Path, bool],
    problems: list[str],
) -> dict[str, object] | None:
    """Compare one file with its member block by block and return its record."""

    problem = _unsafe_path(root, name, links)
    if problem is None:
        digest = hashlib.sha256()
        try:
            with (root / name).open("rb") as extracted, archive.open(info) as original:
                before = _metadata(os.fstat(extracted.fileno()))
                while True:
                    block, expected = extracted.read(CHUNK_BYTES), original.read(CHUNK_BYTES)
                    if block != expected:
                        problem = "extracted file differs from its archive"
                        break
                    if not block:
                        return {"sha256": digest.hexdigest(), **before}
                    digest.update(block)
        except _ARCHIVE_ERRORS as exc:
            problem = f"file or archive member is unreadable ({type(exc).__name__})"
    problems.append(f"{problem}: {name}")
    return None


def _hashed(
    root: Path, name: str, links: dict[Path, bool], problems: list[str]
) -> dict[str, object] | None:
    problem = _unsafe_path(root, name, links)
    if problem:
        problems.append(f"{problem}: {name}")
        return None
    with (root / name).open("rb") as handle:
        before = _metadata(os.fstat(handle.fileno()))
        return {"sha256": hashlib.file_digest(handle, "sha256").hexdigest(), **before}


def _metadata(status: os.stat_result) -> dict[str, int]:
    return {
        "bytes": status.st_size,
        "modified_ns": status.st_mtime_ns,
        "changed_ns": status.st_ctime_ns,
        "inode": status.st_ino,
    }


def _unsafe_path(root: Path, name: str, links: dict[Path, bool]) -> str | None:
    """Require a regular file that no link below ``root`` leads to."""

    current = root
    for part in Path(name).parts:
        current = current / part
        if current not in links:
            links[current] = current.is_symlink()
        if links[current]:
            return "path passes through a link"
    try:
        mode = os.lstat(current).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return "extracted file is missing"
    return None if stat.S_ISREG(mode) else "path is not a regular file"


def _shared_paths(files: Mapping[str, Mapping[str, object]]) -> list[str]:
    """Two required paths must not be one file on disk."""

    first: dict[object, str] = {}
    problems = []
    for name, record in files.items():
        other = first.setdefault(record["inode"], name)
        if other != name:
            problems.append(f"two required paths name one file: {other} and {name}")
    return problems


def _case_variants(root: Path, categories: Sequence[str]) -> list[str]:
    """Find sibling folders that differ from a category folder only by case."""

    folders = [category_layout(category).folder for category in categories]
    problems = []
    for base in (root, root / "baseline" / PILOT_SENSOR):
        if base.is_dir():
            problems += [
                f"folder name differs from another only by case: {base.relative_to(root) / name}"
                for name in colliding_names(os.listdir(base), folders)
            ]
    return problems


def colliding_names(present: Iterable[str], expected: Iterable[str]) -> list[str]:
    """Return names that share a case-insensitive spelling with an expected one."""

    wanted = {name.casefold() for name in expected}
    present = sorted(present)
    count = Counter(name.casefold() for name in present)
    return [name for name in present if name.casefold() in wanted and count[name.casefold()] > 1]

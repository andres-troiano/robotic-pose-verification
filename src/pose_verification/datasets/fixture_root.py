"""Decide whether a directory is a generated fixture before any of its data is opened.

The generator leaves a record inside each tree it writes. The record names the directory
itself, so a copy of it elsewhere authorizes nothing. A scope name, an inventory file or
a geometry record is never enough. Seven-category trees must also be in the temporary
directory of the system, away from any dataset.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import tempfile

from pose_verification.datasets.category_plan import TRANSFER, CategoryPlan

INVENTORY_FILE = "synthetic_inventory.json"
FIXTURE_RECORD = "fixture_record.json"
FIXTURE_SCHEMA = "generated_synthetic_tree"


class SyntheticInputError(ValueError):
    """Raised when inputs are not exactly the generated synthetic tree."""


def require_fixture_location(root: Path, plan: CategoryPlan) -> None:
    """Keep seven-category trees inside the temporary directory. No file is opened."""

    if plan.scope == TRANSFER:
        raise SyntheticInputError("a generated tree cannot stand in for transfer inputs")
    if not plan.reserved:
        return
    temporary = Path(tempfile.gettempdir()).resolve()
    if temporary not in Path(root).resolve().parents:
        raise SyntheticInputError(
            f"input is not the generated synthetic tree: {root} is outside the temporary directory"
        )


def record_fixture_root(root: Path, plan: CategoryPlan) -> None:
    """Mark a tree that the generator has just finished writing."""

    require_fixture_location(root, plan)
    with (Path(root) / FIXTURE_RECORD).open("x", encoding="utf-8") as handle:
        json.dump(_identity(root, plan), handle, indent=2)


def authorize_fixture_root(root: Path, plan: CategoryPlan, paths: Iterable[Path] = ()) -> None:
    """Accept only a tree the generator wrote here. Opens nothing except its record.

    ``paths`` are the files the caller is about to open. None may pass through a link,
    because a link could lead out of the fixture.
    """

    root = Path(root)
    require_fixture_location(root, plan)
    path = root / FIXTURE_RECORD
    if path.is_symlink() or not path.is_file():
        raise SyntheticInputError(
            f"input is not the generated synthetic tree: no fixture record beside {INVENTORY_FILE}"
        )
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SyntheticInputError(
            "input is not the generated synthetic tree: unreadable fixture record"
        ) from exc
    if stored != _identity(root, plan):
        raise SyntheticInputError(
            "input is not the generated synthetic tree: "
            "the fixture record describes another directory or scope"
        )
    checked: set[Path] = set()
    for target in paths:
        current = root
        for part in Path(target).relative_to(root).parts:
            current = current / part
            if part == ".." or (current not in checked and current.is_symlink()):
                raise SyntheticInputError(
                    f"input is not the generated synthetic tree: link in {target}"
                )
            checked.add(current)


def _identity(root: Path, plan: CategoryPlan) -> dict[str, object]:
    resolved = Path(root).resolve()
    return {
        "schema": FIXTURE_SCHEMA,
        "root": str(resolved),
        "inode": resolved.stat().st_ino,
        "categories": list(plan.categories),
    }

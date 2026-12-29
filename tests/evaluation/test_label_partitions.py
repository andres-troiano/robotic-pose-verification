from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from pose_verification.datasets.inference_view import ScopeError
from pose_verification.evaluation.label_store import (
    LABEL_FIELDS,
    load_fitting_labels,
    read_label_rows,
    write_label_partitions,
)
from pose_verification.preprocessing.storage import IntegrityError

from feature_fixtures import recorded_opens

CATEGORIES = ("tube_fitting", "zigzag")


def _row(category: str, index: int, *, valid: bool = True, accepted: bool = False) -> dict[str, object]:
    return {
        **dict.fromkeys(LABEL_FIELDS, False),
        "category": category,
        "candidate_key": f"{category}|1|Ensenso|PPF|10|{index}",
        "valid_transform": valid,
        "diagnostic_label": not valid,
        "max_displacement_sym_mm": 1.5,
        "label_10pct": accepted,
    }


ROWS = [
    _row("tube_fitting", 0, accepted=True),
    _row("tube_fitting", 1),
    _row("zigzag", 0, valid=False),
    _row("zigzag", 1, accepted=True),
    _row("zigzag", 2),
]
KEYS = [str(row["candidate_key"]) for row in ROWS]


@pytest.fixture
def store(tmp_path: Path) -> Path:
    write_label_partitions(tmp_path / "labels", ROWS, categories=CATEGORIES)
    return tmp_path / "labels"


def _load(store: Path, keys, *allowed: str) -> dict[str, bool]:
    return load_fitting_labels(store, allowed_categories=allowed, keys=keys)


def _rewrite(store: Path, category: str, change) -> None:
    """Edit operational rows and reseal the index, so only content rules can object."""

    folder = store / category
    with (folder / "operational.csv").open(newline="", encoding="utf-8") as handle:
        rows = change(list(csv.DictReader(handle)))
    with (folder / "operational.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    index["files"]["operational.csv"] = hashlib.sha256((folder / "operational.csv").read_bytes()).hexdigest()
    index["keys"] = list(dict.fromkeys([*index["keys"], *(row["candidate_key"] for row in rows)]))
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")


def test_labels_follow_the_requested_order(store: Path) -> None:
    assert _load(store, [KEYS[4], KEYS[3]], "zigzag") == {KEYS[4]: False, KEYS[3]: True}
    assert list(_load(store, [KEYS[4], KEYS[3]], "zigzag")) == [KEYS[4], KEYS[3]]


def test_disallowed_requests_fail_before_any_label_file_is_opened(store: Path) -> None:
    with recorded_opens() as opened:
        with pytest.raises(ScopeError, match="outside the allowed"):
            _load(store, KEYS[:2] + KEYS[3:4], "tube_fitting")
        with pytest.raises(ScopeError, match="reserved category"):
            _load(store, ["gear|1|Ensenso|PPF|10|0"], "gear")
    assert not [path for path in opened if Path(path).is_relative_to(store)]


def test_diagnostic_rows_stay_out_of_operational_labels(store: Path) -> None:
    with recorded_opens() as opened:
        with pytest.raises(IntegrityError, match="fitting labels are missing"):
            _load(store, [KEYS[2]], "zigzag")
    assert not [path for path in opened if path.endswith("diagnostic.csv")]
    rows = read_label_rows(store)
    assert [row["candidate_key"] for row in rows] == KEYS
    assert rows[2]["diagnostic_label"] == "True" and rows[2]["max_displacement_sym_mm"] == "1.5"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: [*rows, {**rows[0], "category": "tube_fitting"}], "another category"),
        (lambda rows: [*rows, {**rows[0], "candidate_key": KEYS[0]}], "another category"),
        (lambda rows: [*rows, rows[0]], "duplicate label keys"),
        (lambda rows: [{**rows[0], "valid_transform": "False"}, rows[1]], "contradicts"),
        (
            lambda rows: [{**rows[0], "valid_transform": "False", "diagnostic_label": "True"}, rows[1]],
            "mixed",
        ),
        (lambda rows: [{**rows[0], "label_10pct": ""}, rows[1]], "undefined operational label"),
        (lambda rows: rows[:1], "fitting labels are missing"),
    ],
)
def test_invalid_partitions_are_rejected(store: Path, change, message: str) -> None:
    _rewrite(store, "zigzag", change)
    with pytest.raises(IntegrityError, match=message):
        _load(store, KEYS[3:], "zigzag")


def test_changed_files_duplicate_requests_and_shared_files_are_rejected(store: Path, tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="must be unique"):
        _load(store, [KEYS[0], KEYS[0]], "tube_fitting")
    with (store / "zigzag" / "operational.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(IntegrityError, match="changed"):
        _load(store, KEYS[3:], "zigzag")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "labels.csv").write_text("category,candidate_key\n", encoding="utf-8")
    with recorded_opens() as opened:
        with pytest.raises(IntegrityError, match="missing artifact"):
            _load(shared, KEYS[:1], "tube_fitting")
    assert str(shared / "labels.csv") not in opened


def test_writer_rejects_rows_it_cannot_place(tmp_path: Path) -> None:
    for rows, message in (
        ([{**ROWS[0], "category": "zigzag"}], "another category"),
        ([ROWS[0], ROWS[0]], "duplicate"),
        ([{**ROWS[0], "diagnostic_label": True}], "contradicts"),
    ):
        with pytest.raises(IntegrityError, match=message):
            write_label_partitions(tmp_path / "labels", rows, categories=CATEGORIES)
    with pytest.raises(IntegrityError, match="outside the requested"):
        write_label_partitions(tmp_path / "labels", ROWS, categories=("zigzag",))
    assert list(tmp_path.iterdir()) == []

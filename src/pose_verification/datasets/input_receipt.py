"""The stored result of comparing extracted inputs with their archives.

A receipt describes files. It permits no model execution, and its own hash detects
damage and careless edits, not a deliberate and consistent forgery. Only repeating the
comparison with the archives can do that.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from pose_verification.datasets.extracted_inputs import CALIBRATION, archive_files, required_files
from pose_verification.datasets.robi_inventory import (
    PILOT_GENERATOR,
    PILOT_SCENES,
    PILOT_SENSOR,
    ViewSpec,
)
from pose_verification.datasets.robi_layout import category_layout
from pose_verification.preprocessing.storage import IntegrityError, fingerprint, read_json

RECEIPT_SCHEMA = "extracted_input_verification"
RECEIPT_FILE = "input_receipt.json"
MEASURED = "measured"
SYNTHETIC = "synthetic"


@dataclass(frozen=True)
class InputAnchors:
    """Original identities, taken from recorded evidence or from the generator."""

    archives: Mapping[str, str]
    calibration_sha256: str
    cad_sha256: Mapping[str, str]
    views: Mapping[str, int]
    reference_ns: int
    # The separate limit of the reserved files, only for the reviewed original run.
    measurement: Mapping[str, object] | None = None

    @property
    def record(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class InputReceipt:
    """A parsed receipt and the file it came from. Loading it proves no binding."""

    path: str
    sha256: str
    payload: Mapping[str, object]

    @property
    def scope(self) -> str:
        return str(self.payload["scope"])

    @property
    def root(self) -> str:
        return str(self.payload["root"])

    @property
    def files(self) -> Mapping[str, Mapping[str, object]]:
        return self.payload["files"]

    @property
    def input_check(self) -> Mapping[str, object]:
        return self.payload["input_check"]

    @property
    def additional_scenes(self) -> Sequence[str]:
        return self.payload["additional_scenes"]

    @property
    def record(self) -> dict[str, object]:
        return {
            "kind": self.payload["evidence_kind"],
            "scope": self.scope,
            "root": self.root,
            "receipt_sha256": self.sha256,
            "inventory_sha256": self.payload["inventory_sha256"],
        }

    def inventory(self, categories: Sequence[str]) -> list[ViewSpec]:
        """Return the verified views of some categories in the order of their lists."""

        return [view for view in listed_views(self.payload["views"]) if view.category in categories]


def load_input_receipt(path: Path) -> InputReceipt:
    """Read a receipt and require its own hash. The caller still checks every binding."""

    payload = read_json(Path(path))
    if not isinstance(payload, dict) or payload.get("schema") != RECEIPT_SCHEMA:
        raise IntegrityError(f"not an input receipt: {path}")
    body = {name: value for name, value in payload.items() if name != "receipt_sha256"}
    if payload.get("receipt_sha256") != fingerprint(body):
        raise IntegrityError(f"input receipt was changed after it was written: {path}")
    return InputReceipt(str(Path(path).resolve()), payload["receipt_sha256"], payload)


def listed_views(views: Sequence[Sequence[object]]) -> list[ViewSpec]:
    return [
        ViewSpec(category, scene, PILOT_SENSOR, PILOT_GENERATOR, view)
        for category, scene, numbers in views
        for view in numbers
    ]


def inventory_sha256(views: Sequence[Sequence[object]]) -> str:
    return fingerprint([view.view_key for view in listed_views(views)])


def coverage_problems(
    check: Mapping[str, object], categories: Sequence[str], anchors: InputAnchors
) -> list[str]:
    """Compare what was checked with the planned scenes, views, files and identities.

    It takes the result of a comparison or a stored receipt, so both follow one rule.
    """

    views = {(category, scene): numbers for category, scene, numbers in check["views"]}
    planned = [(category, scene) for category in categories for scene in PILOT_SCENES]
    problems = []
    if list(views) != planned:
        problems.append("checked scenes differ from the planned scenes and their order")
    for category in categories:
        count = sum(len(views.get((category, scene), ())) for scene in PILOT_SCENES)
        if count != anchors.views[category]:
            problems.append(
                f"{category} lists {count} views instead of the recorded {anchors.views[category]}"
            )
    files = check["files"]
    expected = {item.path: item for item in required_files(categories, views)}
    if set(files) != {*expected, CALIBRATION.as_posix()}:
        problems.append("checked files differ from the files that the lists require")
    elif any(files[name]["member"] != item.member for name, item in expected.items()):
        problems.append("a checked file was compared with another archive member")
    stored = {name: item["sha256"] for name, item in check["archive_files"].items()}
    if stored != {
        f"archives/{file}": anchors.archives.get(name)
        for name, file in archive_files(categories).items()
    }:
        problems.append("checked archives differ from the original archives")
    if (files.get(CALIBRATION.as_posix()) or {}).get("sha256") != anchors.calibration_sha256:
        problems.append("checked calibration differs from the recorded one")
    for category, digest in anchors.cad_sha256.items():
        name = f"cad/{category_layout(category).cad_name}"
        if (files.get(name) or {}).get("sha256") != digest:
            problems.append(f"CAD differs from its recorded identity: {category}")
    return problems


def late_files(check: Mapping[str, object], anchors: InputAnchors) -> list[str]:
    """Name files that are not strictly older than their limit, in nanoseconds.

    The limit is the time of the original run manifest. Reserved files of the reviewed run
    have the limit of its first read instead, for their modification and change times.
    """

    measured = _measured_files(check, anchors)
    return [
        name
        for name, record in check["files"].items()
        if (
            max(record["modified_ns"], record["changed_ns"]) >= anchors.measurement["before_ns"]
            if name in measured
            else record["modified_ns"] >= anchors.reference_ns
        )
    ]


def time_summary(check: Mapping[str, object], anchors: InputAnchors) -> dict[str, object]:
    """Give the latest times under each limit, and keep the result of the manifest rule."""

    files, measured = check["files"], _measured_files(check, anchors)
    others = [record for name, record in files.items() if name not in measured]
    records = [files[name] for name in sorted(measured)]
    return {
        "run_manifest_rule": {
            "before_ns": anchors.reference_ns,
            "n_files": len(others),
            "latest_modified_ns": max((item["modified_ns"] for item in others), default=None),
        },
        "measurement_rule": None
        if anchors.measurement is None
        else {
            "before_ns": anchors.measurement["before_ns"],
            "n_files": len(records),
            "latest_modified_ns": max((item["modified_ns"] for item in records), default=None),
            "latest_changed_ns": max((item["changed_ns"] for item in records), default=None),
        },
        "n_files_not_older_than_run_manifest": sum(
            item["modified_ns"] >= anchors.reference_ns for item in files.values()
        ),
    }


def _measured_files(check: Mapping[str, object], anchors: InputAnchors) -> set[str]:
    """Name the checked files of the categories that the measurement limit covers."""

    if anchors.measurement is None:
        return set()
    views = {(category, scene): numbers for category, scene, numbers in check["views"]}
    required = required_files(anchors.measurement["categories"], views)
    return {item.path for item in required if item.path in check["files"]}

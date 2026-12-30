"""Verify the extracted inputs of all seven categories and bind the result.

Verification comes first in the dependency order. It needs the issued lock, the frozen
specification, supported structural evidence and the geometry record, and never a
receipt, a renderer comparison or a passed gate. Its receipt permits no model execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pose_verification.datasets.category_plan import (
    DEVELOPMENT_CATEGORIES,
    TRANSFER,
    CategoryPlan,
    category_plan,
)
from pose_verification.datasets.extracted_inputs import (
    CALIBRATION,
    additional_scene_folders,
    changed_inputs,
    check_extracted_inputs,
    required_files,
    unlisted_view_files,
)
from pose_verification.datasets.fixture_root import FIXTURE_RECORD, authorize_fixture_root
from pose_verification.datasets.input_receipt import (
    MEASURED,
    RECEIPT_FILE,
    RECEIPT_SCHEMA,
    SYNTHETIC,
    InputAnchors,
    InputReceipt,
    coverage_problems,
    inventory_sha256,
    late_files,
    load_input_receipt,
    time_summary,
)
from pose_verification.datasets.robi_inventory import PILOT_SCENES
from pose_verification.preprocessing.storage import IntegrityError, fingerprint, read_json, write_json_once
from pose_verification.protocol.certification import require_certified_geometry
from pose_verification.protocol.freeze import packaged_issuance
from pose_verification.protocol.launch import (
    LaunchBlocked,
    compatibility_problems,
    identity_problems,
)
from pose_verification.protocol.original_run_timing import measurement_limit
from pose_verification.protocol.specification import fingerprint as specification_fingerprint
from pose_verification.protocol.specification import lookup, require_frozen
from pose_verification.protocol.structural_evidence import StoredRecord
from pose_verification.rendering.qualification import packaged_hashes

# The original run compared the grouping of all 63 scenes but hashed only the reserved
# archives. These two hashes were recorded when the development archives were acquired.
DEVELOPMENT_ARCHIVES = {
    "tube_fitting": "59e2a9943d803f3d41d818c7f9dbd7a0d45946a4dd409a5d28d4d0d8f2b35a1d",
    "zigzag": "30908abc5815743a93496d3dae4ba1e9bdc820d62dfed9eaf29405280a214507",
}
# Code that decides what a receipt means. A receipt is valid only while all of it is unchanged.
VERIFIER_CODE = (
    "datasets/category_plan.py",
    "datasets/extracted_inputs.py",
    "datasets/fixture_root.py",
    "datasets/input_receipt.py",
    "datasets/robi_inventory.py",
    "datasets/robi_layout.py",
    "preprocessing/storage.py",
    "protocol/input_verification.py",
    "protocol/launch.py",
    "protocol/original_run_timing.py",
)
LIMITATION = (
    "equal bytes and older modification times show that the current files fit the original "
    "archives and run; they cannot prove that no file changed and was restored in between"
)
FURTHER_EVIDENCE = (
    "a dated record made before the original run that hashes these files, or a reviewed "
    "decision to repeat only the affected checks; timestamps must not be edited"
)


def verification_prerequisites(
    *,
    specification: Mapping[str, object],
    identities: Mapping[str, object],
    compatibility: Mapping[str, object] | None,
    expected_compatibility: Mapping[str, object] | None,
    geometry: StoredRecord | None,
) -> list[str]:
    """List what must hold before any dataset path is touched. No file is opened."""

    require_frozen(specification)
    active = active_version(specification, identities)
    return [
        *identity_problems(identities, active),
        *compatibility_problems(compatibility, expected_compatibility, active),
        *geometry_problems(specification, compatibility, geometry),
    ]


def active_version(
    specification: Mapping[str, object], identities: Mapping[str, object]
) -> dict[str, object]:
    return {
        "specification_fingerprint": specification_fingerprint(specification),
        "lock_sha256": identities.get("lock_sha256"),
    }


def issued_version() -> dict[str, object]:
    """Name the lock in force. Files of a transfer run must all belong to it."""

    issued = packaged_issuance()
    return {name: issued[name] for name in ("specification_fingerprint", "lock_sha256")}


def geometry_problems(
    specification: Mapping[str, object],
    compatibility: Mapping[str, object] | None,
    geometry: StoredRecord | None,
) -> list[str]:
    """Require the certified geometry file that the structural evidence was bound to."""

    if not isinstance(geometry, StoredRecord) or geometry.payload is None:
        return ["the certified geometry record is missing or untyped"]
    if compatibility is None or geometry.sha256 != compatibility.get("geometry_record_sha256"):
        return ["geometry record is not the one bound to the structural evidence"]
    try:
        require_certified_geometry(specification, geometry.payload)
    except ValueError as exc:
        return [f"geometry record is not certified: {exc}"]
    return []


def recorded_anchors(
    specification: Mapping[str, object],
    compatibility: Mapping[str, object],
    geometry: Mapping[str, object],
) -> InputAnchors:
    """Take every original identity from the frozen specification and recorded evidence."""

    data, origin = lookup(specification, "data"), compatibility["origin"]
    archives = {**origin["input_archives"], **DEVELOPMENT_ARCHIVES}
    if archives["cad"] != data["cad_archive_sha256"]:
        raise LaunchBlocked("the original run used another CAD archive than the specification")
    if tuple(data["scenes"]) != PILOT_SCENES:
        raise LaunchBlocked("the specification plans other scenes than the dataset layout")
    if not isinstance(origin["run_manifest_modified_ns"], int):
        raise LaunchBlocked("the original run manifest has no modification time")
    return InputAnchors(
        archives=archives,
        calibration_sha256=data["camera_calibration"]["sha256"],
        cad_sha256={
            **{name: data["categories"][name]["cad"]["sha256"] for name in DEVELOPMENT_CATEGORIES},
            **{name: item["sha256"] for name, item in geometry["cad"].items()},
        },
        views={name: item["inventory"]["views"] for name, item in data["categories"].items()},
        reference_ns=origin["run_manifest_modified_ns"],
        measurement=measurement_limit(origin),
    )


def verify_inputs(
    root: Path,
    plan: CategoryPlan,
    *,
    anchors: InputAnchors,
    active: Mapping[str, object],
    compatibility: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object] | None]:
    """Compare all planned inputs. Return a full report and, only on success, a receipt.

    The caller must have an empty list of ``verification_prerequisites``. Changed
    content and late timestamps are reported apart, because only the first is an error in
    the current files. Either one prevents a receipt.
    """

    root = Path(root).resolve()
    _require_root_kind(root, plan)
    check = check_extracted_inputs(
        root,
        plan.categories,
        archives=anchors.archives,
        calibration_sha256=anchors.calibration_sha256,
    )
    content = [*check["problems"], *coverage_problems(check, plan.categories, anchors)]
    try:
        scenes = additional_scene_folders(root, plan.categories)
    except OSError as exc:
        scenes = []
        content.append(str(exc))
    late, times = late_files(check, anchors), time_summary(check, anchors)
    status = (
        "content_mismatch" if content or scenes else "timestamp_uncertain" if late else "verified"
    )
    report = {
        "status": status,
        "root": str(root),
        "scope": plan.scope,
        "n_files": check["n_files"],
        "content_problems": content,
        "additional_scenes": scenes,
        "timestamp_reference_ns": anchors.reference_ns,
        "times": times,
        "late_files": late,
        "affected_checks": affected_checks(late, check["views"], plan.categories, compatibility),
        "further_evidence": FURTHER_EVIDENCE if late else None,
        # Harmless operations also move the change time, so this is information only.
        "files_with_later_metadata_change": sum(
            item["changed_ns"] >= anchors.reference_ns for item in check["files"].values()
        ),
        "unlisted_archive_members": check["unlisted_archive_members"],
        "limitation": LIMITATION,
    }
    if status != "verified":
        return report, None
    body = {
        "schema": RECEIPT_SCHEMA,
        "scope": plan.scope,
        "evidence_kind": _evidence_kind(plan),
        "root": str(root),
        **active,
        "compatibility_sha256": fingerprint(compatibility),
        "verifier_code": packaged_hashes(VERIFIER_CODE),
        "anchors": anchors.record,
        "input_check": {
            **active,
            **{
                name: check[name]
                for name in ("categories", "archives", "n_files", "latest_modified_ns", "problems")
            },
            "times": times,
        },
        "additional_scenes": scenes,
        "inventory_sha256": inventory_sha256(check["views"]),
        **{name: check[name] for name in ("views", "files", "archive_files")},
        "limitation": LIMITATION,
        "authorizes_model_execution": False,
        "authorizes_outer_run": False,
    }
    return report, {**body, "receipt_sha256": fingerprint(body)}


def write_input_receipt(output_dir: Path, receipt: Mapping[str, object]) -> Path:
    """Publish a complete receipt in a new private folder."""

    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700)
    write_json_once(output_dir / RECEIPT_FILE, receipt)
    return output_dir / RECEIPT_FILE


def affected_checks(
    late: Sequence[str],
    views: Sequence[Sequence[object]],
    categories: Sequence[str],
    compatibility: Mapping[str, object],
) -> list[str]:
    """Name the structural checks that read any of these files."""

    listed = {(category, scene): numbers for category, scene, numbers in views}
    kinds = {
        item.path: (item.kind, item.category in DEVELOPMENT_CATEGORIES)
        for item in required_files(categories, listed)
    }
    kinds[CALIBRATION.as_posix()] = ("camera calibration", False)
    read = {kinds[name] for name in late if name in kinds}
    return [
        item["condition"]
        for item in compatibility["checks"]
        if any(
            kind in item["inputs_to_check_before_use"]
            and (
                not development
                or "the same files of both development categories"
                in item["inputs_to_check_before_use"]
            )
            for kind, development in read
        )
    ]


def receipt_problems(
    receipt: object,
    *,
    plan: CategoryPlan,
    anchors: InputAnchors,
    active: Mapping[str, object],
    compatibility: Mapping[str, object],
) -> list[str]:
    """Check every binding and the full coverage of a stored receipt. No file is opened."""

    if not isinstance(receipt, InputReceipt):
        return ["inputs have no typed receipt"]
    payload = receipt.payload
    if payload.get("evidence_kind") != _evidence_kind(plan) or payload.get("scope") != plan.scope:
        return [
            f"{payload.get('evidence_kind')} input receipt of {payload.get('scope')} scope "
            f"cannot qualify {plan.scope} inputs"
        ]
    if any(payload.get(name) != value for name, value in active.items()):
        return ["input receipt belongs to another version"]
    try:
        check = payload["input_check"]
        problems = [
            message
            for failed, message in (
                (
                    payload["compatibility_sha256"] != fingerprint(compatibility),
                    "input receipt was made with other structural evidence",
                ),
                (
                    payload["verifier_code"] != packaged_hashes(VERIFIER_CODE),
                    "verification code changed since the input receipt",
                ),
                (payload["anchors"] != anchors.record, "input receipt used other identities"),
                (
                    check["problems"] != [] or check["n_files"] != len(payload["files"]),
                    "input receipt is not a complete successful check",
                ),
                (
                    list(check["categories"]) != list(plan.categories),
                    "input receipt does not cover every category in order",
                ),
                (
                    payload["inventory_sha256"] != inventory_sha256(payload["views"]),
                    "input receipt has another inventory",
                ),
                (
                    bool(late_files(payload, anchors))
                    or check["latest_modified_ns"]
                    != max(item["modified_ns"] for item in payload["files"].values()),
                    "input receipt has files newer than the original run",
                ),
                (
                    check["times"] != time_summary(payload, anchors),
                    "input receipt has another time summary",
                ),
            )
            if failed
        ]
        problems += [
            f"input receipt: {item}" for item in coverage_problems(payload, plan.categories, anchors)
        ]
        problems += [f"unplanned scene folder: {name}" for name in payload["additional_scenes"]]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        return [f"input receipt is incomplete: {type(exc).__name__}"]
    return problems


def require_current_inputs(receipt: InputReceipt, root: Path, plan: CategoryPlan) -> None:
    """Check once per command that the verified tree is still the one on disk.

    It reads metadata and folder names only. The content of each reserved view is hashed
    again when that view is used, so archives need no second reading.
    """

    root = Path(root).resolve()
    if str(root) != receipt.root:
        raise IntegrityError(f"input receipt describes another directory: {receipt.root}")
    _require_root_kind(root, plan)
    views = {(category, scene): numbers for category, scene, numbers in receipt.payload["views"]}
    problems = [
        *changed_inputs(root, {**receipt.payload["archive_files"], **receipt.files}),
        *unlisted_view_files(root, plan.categories, views),
        *(f"unplanned scene folder: {name}" for name in additional_scene_folders(root, plan.categories)),
    ]
    if problems:
        raise IntegrityError(f"inputs changed after verification: {problems[0]}")


@dataclass(frozen=True)
class PreparedInputs:
    """Names a receipt and the preparation record that allows its use. Safe to pickle."""

    receipt_path: str
    receipt_sha256: str
    preparation_path: str
    preparation_sha256: str


class VerifiedInputs:
    """Verified files that one process may open, one view at a time.

    The records are read and checked again in every process. A plan, a root or a receipt
    alone therefore opens nothing.
    """

    def __init__(
        self,
        prepared: PreparedInputs,
        *,
        scope: str,
        renderer_identity: Mapping[str, object] | None = None,
    ) -> None:
        if not isinstance(prepared, PreparedInputs):
            raise IntegrityError(f"{scope} inputs need a receipt and a preparation record")
        self.receipt = load_input_receipt(Path(prepared.receipt_path))
        preparation = read_json(Path(prepared.preparation_path))
        plan = category_plan(scope)
        if (
            self.receipt.sha256 != prepared.receipt_sha256
            or fingerprint(preparation) != prepared.preparation_sha256
            or preparation.get("schema") != "feature_preparation"
            or preparation.get("scope") != scope
            or preparation.get("inputs") != self.receipt.record
            or self.receipt.scope != scope
            or self.receipt.payload["evidence_kind"] != _evidence_kind(plan)
        ):
            raise IntegrityError("preparation record does not allow these inputs")
        versions = [
            {name: record.get(name) for name in ("specification_fingerprint", "lock_sha256")}
            for record in (self.receipt.payload, preparation)
        ]
        if scope == TRANSFER:
            versions.append(issued_version())
        if any(version != versions[0] for version in versions):
            raise IntegrityError("verified inputs do not belong to the issued lock")
        if renderer_identity is not None and preparation.get("renderer_identity") != dict(
            renderer_identity
        ):
            raise IntegrityError("features were prepared for another renderer")

    def authorize(self, root: Path, paths: Sequence[Path]) -> None:
        """Call before opening. Only unchanged files of the receipt are accepted."""

        if str(Path(root).resolve()) != self.receipt.root:
            raise IntegrityError(f"input receipt describes another directory: {self.receipt.root}")
        names = [Path(path).relative_to(root).as_posix() for path in paths]
        unknown = [name for name in names if name not in self.receipt.files]
        if unknown:
            raise IntegrityError(f"input is not in the receipt: {unknown[0]}")
        problems = changed_inputs(root, {name: self.receipt.files[name] for name in names})
        if problems:
            raise IntegrityError(f"input changed after verification: {problems[0]}")

    def check(self, root: Path, paths: Mapping[str, Path], hashes: Mapping[str, str]) -> None:
        """Compare hashes of the current bytes with the receipt."""

        for label, path in paths.items():
            name = Path(path).relative_to(root).as_posix()
            if self.receipt.files.get(name, {}).get("sha256") != hashes[label]:
                raise IntegrityError(f"input changed after verification: {name}")


def _evidence_kind(plan: CategoryPlan) -> str:
    return MEASURED if plan.scope == TRANSFER else SYNTHETIC


def _require_root_kind(root: Path, plan: CategoryPlan) -> None:
    """A generated tree is never real input, and a real tree is never a fixture."""

    if plan.scope != TRANSFER:
        authorize_fixture_root(root, plan)
    elif not root.is_dir():
        raise IntegrityError(f"dataset root is missing: {root}")
    elif (root / FIXTURE_RECORD).exists():
        raise IntegrityError("a generated tree cannot stand in for transfer inputs")

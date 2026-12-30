"""Generated trees with archives, receipts and evidence. Only trust anchors are stand-ins."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import os
from pathlib import Path

import pytest

from pose_verification.cli import reconstruct_features
from pose_verification.datasets.category_plan import TRANSFER, CategoryPlan, category_plan
from pose_verification.datasets.fixture_root import FIXTURE_RECORD
from pose_verification.datasets.input_receipt import InputAnchors, InputReceipt, load_input_receipt
from pose_verification.datasets.robi_layout import category_layout
from pose_verification.datasets.synthetic_scenes import (
    EYE_BOLT_POINT_MM,
    SCREW_POINT_MM,
    _proposals,
    synthetic_anchors,
    synthetic_census,
    synthetic_geometry_record,
    synthetic_views,
    write_synthetic_archives,
    write_synthetic_tree,
)
from pose_verification.evaluation.renderer_dispatch import Rehearsal, RendererSelection
from pose_verification.protocol import input_verification, original_run_timing, preparation
from pose_verification.protocol.certification import rebind_geometry_certification
from pose_verification.protocol.input_verification import (
    active_version,
    verify_inputs,
    write_input_receipt,
)
from pose_verification.protocol.original_run_timing import RunTiming, elapsed_ns, measurement_limit
from pose_verification.protocol.preparation import PreparationEvidence
from pose_verification.protocol.specification import fingerprint, packaged_specification
from pose_verification.protocol.structural_evidence import GEOMETRY_RECORD, StoredRecord
from pose_verification.rendering import qualification

from seven_category_fixtures import PLAN, identities
from evidence_fixtures import Case, digest, geometry_source

# The generated files are older than the generated original run by one second.
REFERENCE_NS = 1_700_000_000_123_456_789
FILES_NS = REFERENCE_NS - 1_000_000_000
TRANSFER_PLAN = category_plan(TRANSFER)
SPECIFICATION = packaged_specification()
ACTIVE = active_version(SPECIFICATION, identities())
ANCHORS = synthetic_anchors(PLAN, REFERENCE_NS)
COMPATIBILITY = Case(modified_ns=REFERENCE_NS).build()[0]


def set_time(path: Path, modified_ns: int = FILES_NS) -> None:
    os.utime(path, ns=(modified_ns, modified_ns))


def write_inputs(root: Path) -> Path:
    write_synthetic_tree(root, PLAN)
    write_synthetic_archives(root, PLAN)
    for path in root.rglob("*"):
        if path.is_file():
            set_time(path)
    return root


def verify(root: Path, plan: CategoryPlan = PLAN, compatibility=COMPATIBILITY, anchors=ANCHORS):
    return verify_inputs(
        root, plan, anchors=anchors, active=ACTIVE, compatibility=compatibility
    )


def stored_receipt(
    root: Path,
    folder: Path,
    plan: CategoryPlan = PLAN,
    compatibility=COMPATIBILITY,
    anchors: InputAnchors = ANCHORS,
) -> InputReceipt:
    report, receipt = verify(root, plan, compatibility, anchors)
    assert report["status"] == "verified", report
    return load_input_receipt(write_input_receipt(folder, receipt))


def synthetic_evidence(receipt: object) -> PreparationEvidence:
    return PreparationEvidence(
        compatibility=COMPATIBILITY,
        expected_compatibility=copy.deepcopy(COMPATIBILITY),
        inputs=receipt,
    )


def expected_counts() -> dict[str, dict[str, int]]:
    """Count the generated lists of each category from their definition."""

    counts = {}
    for category in PLAN.categories:
        views = [view for view in synthetic_views(PLAN) if view.category == category]
        sizes = [len(_proposals(view)) for view in views]
        counts[category] = {
            "scenes": len({view.scene for view in views}),
            "views": len(views),
            "proposals": sum(sizes),
            "empty_lists": sizes.count(0),
        }
    return counts


def development_run(folder: Path, selection: RendererSelection, *extra: str) -> Path:
    """Run the two development categories through their own command, on their own tree."""

    root = folder / "development_root"
    if not root.exists():
        write_synthetic_tree(root)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reconstruct_features, "verify_locked_identities", identities)
        code = reconstruct_features.main(
            [
                "--scope", "synthetic", "--synthetic", "--skip-candidate",
                "--root", str(root),
                "--output-dir", str(folder / "development"),
                "--specification", "unused",
                "--lock", "unused",
                *extra,
            ],
            rehearsal=Rehearsal(selection=selection, census=synthetic_census()),
        )
    assert code == 0
    return folder / "development"


@dataclass(frozen=True)
class CertifiedParts:
    """A certificate of the generated parts and the evidence that is bound to it."""

    geometry: StoredRecord
    compatibility: dict


def certified_parts() -> CertifiedParts:
    source = geometry_source()
    generated = synthetic_geometry_record(fingerprint(SPECIFICATION))
    source["axis_transforms"].update(
        chrome_screw_point_mm=list(SCREW_POINT_MM), eye_bolt_point_mm=list(EYE_BOLT_POINT_MM)
    )
    source["measurements"]["chrome_screw"] = generated["measurements"]["chrome_screw"]
    source["grid_sizes"] = generated["grid_sizes"]
    geometry = rebind_geometry_certification(source, digest(source), SPECIFICATION)
    case = Case(geometry=geometry, modified_ns=REFERENCE_NS)
    case.payloads[GEOMETRY_RECORD] = source
    record, _lock = case.build()
    return CertifiedParts(StoredRecord(digest(geometry), geometry, REFERENCE_NS), record)


def disguise_as_extracted(root: Path) -> None:
    """Remove the generator's mark, as only a test of the transfer branch may do."""

    (root / FIXTURE_RECORD).unlink()


def trust_generated_parts(monkeypatch) -> None:
    """Replace the real trust anchors, so generated files can reach the transfer branch.

    The recorded archives, file counts, build and issued lock describe real inputs. Without
    this replacement, which only a test can make, generated files fail against each of them.
    Install a stand-in build first.
    """

    monkeypatch.setattr(preparation, "QUALIFICATION", qualification.QUALIFICATION)
    monkeypatch.setattr(preparation, "recorded_anchors", lambda *_arguments: ANCHORS)
    monkeypatch.setattr(preparation, "input_problems", lambda *_arguments, **_options: [])
    monkeypatch.setattr(input_verification, "packaged_issuance", lambda: dict(ACTIVE))


def reserved_files(root: Path) -> list[Path]:
    """Name the generated files of the reserved categories, without archives."""

    folders = {category_layout(name).folder for name in PLAN.reserved}
    return [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and "archives" not in path.parts
        and (folders & set(path.parts) or path.stem in folders)
    ]


def extract_after_the_manifest(root: Path) -> int:
    """Give reserved files a later time than the run manifest. Return their latest change time."""

    files = reserved_files(root)
    for path in files:
        set_time(path, REFERENCE_NS + 3_600 * 10**9)
    return max(path.stat().st_ctime_ns for path in files)


def review_generated_run(monkeypatch, compatibility: dict, limit_ns: int) -> InputAnchors:
    """Put the generated run in the place of the reviewed one, with ``limit_ns`` as its limit.

    The limit is still derived from a witness and a duration by the production code.
    """

    origin, duration = compatibility["origin"], "10.5"
    run = RunTiming(
        run_manifest_sha256=origin["run_manifest_sha256"],
        run_manifest_modified_ns=origin["run_manifest_modified_ns"],
        output_created_ns=limit_ns + 5 * 10**9,
        witness="frame_alignment.json",
        witness_sha256=origin["evidence_sha256"]["frame_alignment.json"],
        witness_modified_ns=limit_ns + elapsed_ns(duration),
        duration_record="resources.json",
        duration_sha256=origin["evidence_sha256"]["resources.json"],
        duration_s=duration,
    )
    monkeypatch.setattr(original_run_timing, "REVIEWED_RUN", run)
    limit = measurement_limit(origin)
    assert limit is not None and limit["before_ns"] == limit_ns
    return replace(ANCHORS, measurement=limit)

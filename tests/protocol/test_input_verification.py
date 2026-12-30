"""One comparison and one receipt serve generated and transfer inputs. All files are generated."""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from feature_fixtures import recorded_opens
from verified_input_fixtures import (
    ACTIVE,
    ANCHORS,
    COMPATIBILITY,
    FILES_NS,
    PLAN,
    REFERENCE_NS,
    SPECIFICATION,
    TRANSFER_PLAN,
    certified_parts,
    disguise_as_extracted,
    extract_after_the_manifest,
    reserved_files,
    review_generated_run,
    set_time,
    stored_receipt,
    verify,
    write_inputs,
)
from seven_category_fixtures import identities

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.extracted_inputs import archive_files, required_files
from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, TRANSFER, category_plan
from pose_verification.datasets.fixture_root import FIXTURE_RECORD, SyntheticInputError
from pose_verification.datasets.input_receipt import InputReceipt, load_input_receipt
from pose_verification.datasets.synthetic_scenes import synthetic_views
from pose_verification.preprocessing.storage import IntegrityError, fingerprint, write_json_once
from pose_verification.protocol import input_verification
from pose_verification.protocol.input_verification import (
    PreparedInputs,
    VerifiedInputs,
    receipt_problems,
    recorded_anchors,
    require_current_inputs,
    verification_prerequisites,
    write_input_receipt,
)
from pose_verification.protocol.launch import transfer_launch_problems

DEPTH = "Gear/Scene_2/Ensenso/Depth/DEPTH_view_10.png"
PROPOSALS = "baseline/Ensenso/DIN_connector/PPF/Scene3/view_10.json"


def test_recorded_archives_and_connector_members_keep_their_names() -> None:
    """These hashes were recorded at acquisition. No archive is opened here."""

    files = archive_files(TRANSFER_PLAN.categories)
    recorded = input_verification.DEVELOPMENT_ARCHIVES
    assert {files[name]: value for name, value in recorded.items()} == {
        "Tube_fitting.zip": "59e2a9943d803f3d41d818c7f9dbd7a0d45946a4dd409a5d28d4d0d8f2b35a1d",
        "Zigzag.zip": "30908abc5815743a93496d3dae4ba1e9bdc820d62dfed9eaf29405280a214507",
    }
    connectors = {
        item.category: (item.source, item.member, item.path)
        for item in required_files(("din_connector", "d_sub_connector"), {})
        if item.source == "cad"
    }
    assert connectors == {
        "din_connector": ("cad", "_CAD_models/DIN_connector.stl", "cad/DIN_connector.stl"),
        "d_sub_connector": ("cad", "_CAD_models/DSub_connector.stl", "cad/DSub_connector.stl"),
    }


@pytest.fixture(scope="module")
def clean(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("inputs")
    write_inputs(base / "root")
    stored_receipt(base / "root", base / "receipt")
    return base


@pytest.fixture
def root(tmp_path) -> Path:
    return write_inputs(tmp_path / "root")


@pytest.fixture
def receipt(clean) -> InputReceipt:
    return load_input_receipt(clean / "receipt/input_receipt.json")


def _rewrite(path: Path, payload: bytes, modified_ns: int = FILES_NS) -> None:
    path.write_bytes(payload)
    set_time(path, modified_ns)


def _refused(
    root: Path, message: str, status: str = "content_mismatch", anchors=ANCHORS
) -> dict:
    report, receipt = verify(root, anchors=anchors)
    assert receipt is None and report["status"] == status
    found = [*report["content_problems"], *report["additional_scenes"], *report["late_files"]]
    assert any(message in item for item in found), found
    return report


def test_clean_tree_covers_every_planned_file_and_scene(clean, receipt) -> None:
    payload = receipt.payload
    views = synthetic_views(PLAN)
    assert payload["input_check"]["problems"] == [] and payload["additional_scenes"] == []
    assert len(receipt.files) == 1 + 7 + 2 * 63 + 3 * len(views)
    assert receipt.inventory(PLAN.categories) == views
    assert receipt.inventory(PLAN.reserved) == [v for v in views if v.category in PLAN.reserved]
    assert set(payload["archive_files"]) == {
        f"archives/{path.name}" for path in (clean / "root/archives").iterdir()
    }
    assert payload["evidence_kind"] == "synthetic"
    assert payload["authorizes_model_execution"] is payload["authorizes_outer_run"] is False
    assert (clean / "receipt").stat().st_mode & 0o777 == 0o700


def test_archive_names_that_differ_from_folders_are_mapped(receipt) -> None:
    assert receipt.files[PROPOSALS]["member"].startswith("Baseline_results/Ensenso/DIN_Connector/")
    folders = {name.split("/")[2] for name in receipt.files if name.startswith("baseline/")}
    assert {"DIN_connector", "DSub_connector"} <= folders
    connector = PROPOSALS.replace("DIN_connector", "DSub_connector")
    assert "/DSub_connector/" in receipt.files[connector]["member"]
    kinds = {record["source"] for record in receipt.files.values() if "source" in record}
    assert {"ppf", "cad", *PLAN.categories} <= kinds


def test_altered_bytes_with_equal_size_and_time_are_found(root) -> None:
    payload = (root / DEPTH).read_bytes()
    _rewrite(root / DEPTH, payload[:-1] + bytes([payload[-1] ^ 1]))
    report = _refused(root, "extracted file differs from its archive")
    assert report["late_files"] == [] and DEPTH in " ".join(report["content_problems"])


@pytest.mark.parametrize("late_by, accepted", [(-1, True), (0, False), (1, False)])
def test_time_limit_is_exact_to_one_nanosecond(root, late_by, accepted) -> None:
    set_time(root / PROPOSALS, REFERENCE_NS + late_by)
    if accepted:
        assert verify(root)[0]["status"] == "verified"
        return
    report = _refused(root, PROPOSALS, "timestamp_uncertain")
    assert report["content_problems"] == [] and report["late_files"] == [PROPOSALS]
    assert "inventory_reconciliation" in report["affected_checks"]
    assert "visibility_encoding" not in report["affected_checks"]
    assert "timestamps must not be edited" in report["further_evidence"]


def test_late_development_file_affects_only_the_grouping_check(root) -> None:
    name = "Zigzag/Scene_1/GT_world2obj.json"
    set_time(root / name, REFERENCE_NS)
    assert _refused(root, name, "timestamp_uncertain")["affected_checks"] == ["shared_arrangements"]


def _repack(path: Path, change) -> None:
    with zipfile.ZipFile(path) as archive:
        members = [(name, archive.read(name)) for name in archive.namelist()]
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in change(members):
            archive.writestr(zipfile.ZipInfo(name), payload)
    set_time(path)


def test_changed_archive_is_refused_even_with_equal_members(root) -> None:
    _repack(root / "archives/Gear.zip", lambda members: members[::-1])
    _refused(root, "archive differs from its original hash: Gear.zip")


@pytest.mark.filterwarnings("ignore:Duplicate name")
@pytest.mark.parametrize(
    "change, message",
    [
        (lambda members: members[1:], "required file is not in its archive"),
        (lambda members: [*members, members[-1]], "more than once"),
        (
            lambda members: [*members, (members[-1][0].replace("DEPTH_", "depth_"), b"x")],
            "differs from another only by case",
        ),
        (
            lambda members: [
                (name.replace("Scene_9/", "Scene_12/"), payload) for name, payload in members
            ],
            "planned scene is missing from its archive",
        ),
        (
            lambda members: [*members, ("Gear/Scene_10/GT_world2obj.json", b"{}")],
            "archive holds an unplanned scene",
        ),
    ],
)
def test_ambiguous_or_incomplete_archives_are_visible(root, change, message) -> None:
    """The original hash is replaced, so the member checks cannot hide behind it."""

    _repack(root / "archives/Gear.zip", change)
    archives = {**ANCHORS.archives, "gear": sha256_file(root / "archives/Gear.zip")}
    _refused(root, message, anchors=replace(ANCHORS, archives=archives))


def test_scene_replaced_by_another_does_not_keep_the_count(root) -> None:
    (root / "Gear/Scene_9").rename(root / "Gear/Scene_10")
    report = _refused(root, "Gear/Scene_10")
    assert any("Scene_9" in item for item in report["content_problems"])


def test_additional_folders_views_and_links_are_refused(root, tmp_path) -> None:
    extra = root / "Eye_bolt/Scene_10"
    extra.mkdir()
    assert _refused(root, "Scene_10")["content_problems"] == []
    extra.rmdir()
    unlisted = (root / DEPTH).with_name("DEPTH_view_77.png")
    _rewrite(unlisted, b"x")
    _refused(root, "DEPTH_view_77.png")
    unlisted.unlink()
    moved = tmp_path / "moved.png"
    shutil.copy2(root / DEPTH, moved)
    (root / DEPTH).unlink()
    (root / DEPTH).symlink_to(moved)
    _refused(root, "path passes through a link")


def test_two_required_paths_cannot_share_one_file(root) -> None:
    other = (root / DEPTH).with_name("DEPTH_view_11.png")
    other.unlink()
    os.link(root / DEPTH, other)
    _refused(root, "DEPTH_view_1")


def test_later_changes_are_refused_before_use(root, tmp_path) -> None:
    receipt = stored_receipt(root, tmp_path / "receipt")
    require_current_inputs(receipt, root, PLAN)
    original = (root / DEPTH).read_bytes()
    _rewrite(root / DEPTH, original)
    with pytest.raises(IntegrityError, match="changed after verification"):
        require_current_inputs(receipt, root, PLAN)
    receipt = stored_receipt(root, tmp_path / "again")
    (root / "Gear/Scene_10").mkdir()
    with pytest.raises(IntegrityError, match="unplanned scene folder"):
        require_current_inputs(receipt, root, PLAN)
    (root / "Gear/Scene_10").rmdir()
    with pytest.raises(IntegrityError, match="another directory"):
        require_current_inputs(receipt, tmp_path / "elsewhere", PLAN)


def _prepared(receipt: InputReceipt, folder: Path, **changes) -> PreparedInputs:
    record = {
        "schema": "feature_preparation",
        "scope": receipt.scope,
        **ACTIVE,
        "inputs": receipt.record,
        "renderer_identity": {"implementation": "x"},
        **changes,
    }
    path = folder / f"{fingerprint(record)}.json"
    write_json_once(path, record)
    return PreparedInputs(receipt.path, receipt.sha256, str(path), fingerprint(record))


def test_each_file_is_checked_again_when_it_is_used(root, tmp_path) -> None:
    receipt = stored_receipt(root, tmp_path / "receipt")
    inputs = VerifiedInputs(_prepared(receipt, tmp_path), scope=PLAN.scope)
    path = root / DEPTH
    inputs.authorize(root, [path])
    inputs.check(root, {"depth": path}, {"depth": sha256_file(path)})
    with pytest.raises(IntegrityError, match="changed after verification"):
        inputs.check(root, {"depth": path}, {"depth": "0" * 64})
    with recorded_opens() as opened:
        with pytest.raises(IntegrityError, match="not in the receipt"):
            inputs.authorize(root, [root / "Gear/Scene_10/GT_world2obj.json"])
        set_time(path, FILES_NS + 1)
        with pytest.raises(IntegrityError, match="changed after verification"):
            inputs.authorize(root, [path])
    assert opened == []


def test_a_receipt_opens_nothing_without_its_preparation(receipt, tmp_path) -> None:
    ready = _prepared(receipt, tmp_path)
    VerifiedInputs(ready, scope=PLAN.scope, renderer_identity={"implementation": "x"})
    for prepared, options in (
        (None, {}),
        (replace(ready, receipt_sha256="0" * 64), {}),
        (replace(ready, preparation_sha256="0" * 64), {}),
        (_prepared(receipt, tmp_path, inputs={"kind": "measured"}), {}),
        (_prepared(receipt, tmp_path, lock_sha256="0" * 64), {}),
        (ready, {"renderer_identity": {"implementation": "y"}}),
    ):
        with pytest.raises(IntegrityError):
            VerifiedInputs(prepared, scope=PLAN.scope, **options)
    with pytest.raises(IntegrityError, match="does not allow these inputs"):
        VerifiedInputs(ready, scope=TRANSFER)


def _sealed(receipt: InputReceipt, change) -> InputReceipt:
    """Edit a receipt and repair its own hash, as a careful forger would."""

    payload = copy.deepcopy(dict(receipt.payload))
    change(payload)
    body = {name: value for name, value in payload.items() if name != "receipt_sha256"}
    return InputReceipt(receipt.path, fingerprint(body), {**body, "receipt_sha256": fingerprint(body)})


def _problems(receipt, plan=PLAN, active=ACTIVE, compatibility=COMPATIBILITY) -> list[str]:
    return receipt_problems(
        receipt, plan=plan, anchors=ANCHORS, active=active, compatibility=compatibility
    )


def _late(payload: dict) -> None:
    payload["files"][DEPTH]["modified_ns"] = REFERENCE_NS


def _other_member(payload: dict) -> None:
    payload["files"][PROPOSALS]["member"] = "Baseline_results/other.json"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda p: p["files"].pop(DEPTH), "not a complete successful check"),
        (lambda p: p["input_check"].update(problems=["x"]), "not a complete successful check"),
        (lambda p: p["views"].pop(), "another inventory"),
        (lambda p: p.update(lock_sha256="0" * 64), "another version"),
        (lambda p: p.update(compatibility_sha256="0" * 64), "other structural evidence"),
        (lambda p: p["verifier_code"].update({"protocol/launch.py": "0"}), "code changed"),
        (lambda p: p["anchors"].update(calibration_sha256="0"), "other identities"),
        (lambda p: p["archive_files"].popitem(), "archives differ"),
        (lambda p: p.update(additional_scenes=["Gear/Scene_10"]), "unplanned scene folder"),
        (lambda p: p.pop("anchors"), "incomplete"),
        (_late, "newer than the original run"),
        (_other_member, "another archive member"),
    ],
)
def test_partial_stale_or_resealed_receipts_are_refused(receipt, change, message) -> None:
    assert _problems(receipt) == []
    assert any(message in item for item in _problems(_sealed(receipt, change)))


def test_receipt_kind_and_type_cannot_be_exchanged(receipt) -> None:
    assert "cannot qualify transfer inputs" in _problems(receipt, TRANSFER_PLAN)[0]
    renamed = _sealed(receipt, lambda p: p.update(scope=TRANSFER))
    assert "cannot qualify transfer inputs" in _problems(renamed, TRANSFER_PLAN)[0]
    for value in (None, True, receipt.payload):
        assert _problems(value) == ["inputs have no typed receipt"]
    other = {**ACTIVE, "lock_sha256": "0" * 64}
    assert _problems(receipt, active=other) == ["input receipt belongs to another version"]


def test_damaged_receipt_file_is_refused(receipt, tmp_path) -> None:
    path = tmp_path / "input_receipt.json"
    path.write_text(json.dumps({**receipt.payload, "root": "/elsewhere"}), encoding="utf-8")
    with pytest.raises(IntegrityError, match="changed after it was written"):
        load_input_receipt(path)
    path.write_text(Path(receipt.path).read_text(encoding="utf-8")[:-40], encoding="utf-8")
    with pytest.raises(IntegrityError, match="unreadable"):
        load_input_receipt(path)


def test_interrupted_check_or_write_leaves_no_receipt(clean, receipt, tmp_path, monkeypatch) -> None:
    def interrupt(*_arguments, **_options):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(input_verification, "coverage_problems", interrupt)
        with pytest.raises(KeyboardInterrupt):
            stored_receipt(clean / "root", tmp_path / "receipt")
    assert not (tmp_path / "receipt").exists()
    with monkeypatch.context() as patch:
        patch.setattr(input_verification, "write_json_once", interrupt)
        with pytest.raises(KeyboardInterrupt):
            write_input_receipt(tmp_path / "receipt", receipt.payload)
    assert list((tmp_path / "receipt").iterdir()) == []
    with pytest.raises(FileExistsError):
        write_input_receipt(tmp_path / "receipt", receipt.payload)


def test_root_kind_must_match_the_scope(root) -> None:
    with recorded_opens() as opened, pytest.raises(IntegrityError, match="cannot stand in"):
        verify(root, TRANSFER_PLAN)
    assert [path for path in opened if str(root) in path] == []
    (root / FIXTURE_RECORD).unlink()
    with recorded_opens() as opened, pytest.raises(SyntheticInputError, match="no fixture record"):
        verify(root)
    assert [path for path in opened if str(root) in path] == []


def _prerequisites(**changes) -> list[str]:
    parts = certified_parts()
    values = {
        "specification": SPECIFICATION,
        "identities": identities(),
        "compatibility": parts.compatibility,
        "expected_compatibility": copy.deepcopy(parts.compatibility),
        "geometry": parts.geometry,
    }
    return verification_prerequisites(**{**values, **changes})


def test_prerequisites_need_no_product_of_a_later_step() -> None:
    assert _prerequisites() == []


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"identities": {**identities(), "locked_sources_match": False}}, "not verified against"),
        ({"identities": {**identities(), "unlisted_sources": ["x.py"]}}, "added after the lock"),
        ({"compatibility": None}, "no compatibility record"),
        ({"expected_compatibility": None}, "not supported by the original evidence"),
        ({"geometry": None}, "missing or untyped"),
        ({"geometry": replace(certified_parts().geometry, sha256="0" * 64)}, "not the one bound"),
    ],
)
def test_each_missing_prerequisite_is_named(changes, message) -> None:
    assert any(message in item for item in _prerequisites(**changes))


def test_real_anchors_come_from_the_specification_and_original_evidence() -> None:
    parts = certified_parts()
    anchors = recorded_anchors(SPECIFICATION, parts.compatibility, parts.geometry.payload)
    assert set(anchors.archives) == {"ppf", "cad", *TRANSFER_PLAN.categories}
    # The two connectors have no measured axis and no recorded CAD hash of their own. Their
    # members are bound through the pinned CAD archive.
    assert set(TRANSFER_PLAN.categories) - set(anchors.cad_sha256) == {
        "din_connector", "d_sub_connector",
    }
    assert anchors.archives["cad"] == SPECIFICATION["data"]["cad_archive_sha256"]
    assert anchors.reference_ns == REFERENCE_NS and sum(anchors.views.values()) == 7 * 696


def test_verified_generated_inputs_never_open_the_launch(receipt) -> None:
    problems = transfer_launch_problems(
        specification=SPECIFICATION,
        lock_sha256=ACTIVE["lock_sha256"],
        compatibility=COMPATIBILITY,
        expected_compatibility=copy.deepcopy(COMPATIBILITY),
        input_check=receipt.input_check,
        additional_scenes=receipt.additional_scenes,
    )
    assert "outstanding gate: isolated_reconstruction" in problems
    assert "reserved renderer parity is missing" in problems
    assert any("input" in item or "archive" in item for item in problems)


def test_transfer_branch_uses_the_same_comparison(root, tmp_path) -> None:
    """The mark of the generator is removed only here, to reach the code for real trees."""

    disguise_as_extracted(root)
    receipt = stored_receipt(root, tmp_path / "receipt", TRANSFER_PLAN)
    assert receipt.payload["evidence_kind"] == "measured" and receipt.scope == TRANSFER
    assert _problems(receipt, TRANSFER_PLAN) == []
    assert "cannot qualify" in _problems(receipt, category_plan(SYNTHETIC_TRANSFER))[0]
    # The packaged lock is not the generated one, so no reader accepts this receipt.
    with pytest.raises(ValueError, match="issued"):
        VerifiedInputs(_prepared(receipt, tmp_path), scope=TRANSFER)


HOUR_NS = 3_600 * 10**9


@pytest.fixture
def extracted_late(root) -> int:
    """Reserved files newer than the manifest, as in the original order of events."""

    return extract_after_the_manifest(root)


def test_reserved_files_extracted_before_the_first_read_are_accepted(
    root, extracted_late, tmp_path, monkeypatch
) -> None:
    names = {path.relative_to(root).as_posix() for path in reserved_files(root)}
    failed = _refused(root, DEPTH, "timestamp_uncertain")
    assert set(failed["late_files"]) == names and len(failed["affected_checks"]) == 5
    anchors = review_generated_run(monkeypatch, COMPATIBILITY, extracted_late + 1)
    receipt = stored_receipt(root, tmp_path / "receipt", anchors=anchors)
    times = receipt.input_check["times"]
    assert times["measurement_rule"]["n_files"] == len(names)
    assert times["measurement_rule"]["latest_changed_ns"] == extracted_late
    assert times["run_manifest_rule"]["n_files"] == len(receipt.files) - len(names)
    # The result under the manifest rule stays visible in the receipt.
    assert times["n_files_not_older_than_run_manifest"] == len(names)
    assert receipt.payload["anchors"]["measurement"]["timing"]["duration_s"] == "10.5"
    assert receipt_problems(
        receipt, plan=PLAN, anchors=anchors, active=ACTIVE, compatibility=COMPATIBILITY
    ) == []


@pytest.mark.parametrize("late_by, accepted", [(-1, True), (0, False), (1, False)])
@pytest.mark.parametrize("field", ["modified", "changed"])
def test_first_read_limit_is_exact_for_both_times(
    root, extracted_late, monkeypatch, field, late_by, accepted
) -> None:
    if field == "changed":
        # A test cannot choose a change time, so the limit moves around the latest one.
        anchors = review_generated_run(monkeypatch, COMPATIBILITY, extracted_late - late_by)
    else:
        limit = extracted_late + HOUR_NS
        anchors = review_generated_run(monkeypatch, COMPATIBILITY, limit)
        set_time(root / DEPTH, limit + late_by)
        assert (root / DEPTH).stat().st_ctime_ns < limit
    report, receipt = verify(root, anchors=anchors)
    assert (report["status"], receipt is not None) == (
        ("verified", True) if accepted else ("timestamp_uncertain", False)
    )
    if field == "modified" and not accepted:
        assert report["late_files"] == [DEPTH]


@pytest.mark.parametrize("name", ["Zigzag/Scene_1/GT_world2obj.json", "toolkit/cam/Ensenso_DEPTH.yml"])
def test_first_read_limit_does_not_cover_development_or_calibration(
    root, extracted_late, monkeypatch, name
) -> None:
    anchors = review_generated_run(monkeypatch, COMPATIBILITY, extracted_late + HOUR_NS)
    set_time(root / name, REFERENCE_NS - 1)
    assert verify(root, anchors=anchors)[0]["status"] == "verified"
    set_time(root / name, REFERENCE_NS)
    assert _refused(root, name, "timestamp_uncertain", anchors)["late_files"] == [name]


def test_first_read_limit_does_not_excuse_other_content(root, extracted_late, monkeypatch) -> None:
    anchors = review_generated_run(monkeypatch, COMPATIBILITY, extracted_late + HOUR_NS)
    payload = (root / DEPTH).read_bytes()
    _rewrite(root / DEPTH, payload[:-1] + bytes([payload[-1] ^ 1]), REFERENCE_NS + 1)
    assert _refused(root, "differs from its archive", anchors=anchors)["late_files"] == []


def test_receipts_cannot_choose_or_keep_another_limit(
    root, extracted_late, receipt, tmp_path, monkeypatch
) -> None:
    anchors = review_generated_run(monkeypatch, COMPATIBILITY, extracted_late + 1)
    current = stored_receipt(root, tmp_path / "receipt", anchors=anchors)

    def problems(item: InputReceipt) -> list[str]:
        return receipt_problems(
            item, plan=PLAN, anchors=anchors, active=ACTIVE, compatibility=COMPATIBILITY
        )

    def edited_time(payload: dict) -> None:
        payload["files"][DEPTH]["changed_ns"] = extracted_late + 1

    for item, message in (
        (receipt, "other identities"),  # Made before the correction.
        (_sealed(current, lambda p: p["anchors"].update(measurement=None)), "other identities"),
        (
            _sealed(current, lambda p: p["anchors"]["measurement"].update(before_ns=2**62)),
            "other identities",
        ),
        (_sealed(current, edited_time), "newer than the original run"),
        (_sealed(current, lambda p: p["input_check"]["times"].update(measurement_rule=None)), "time summary"),
        (_sealed(current, lambda p: p["input_check"].pop("times")), "incomplete"),
    ):
        assert any(message in found for found in problems(item)), message
    later = replace(anchors, measurement={**anchors.measurement, "before_ns": 2**62})
    chosen = stored_receipt(root, tmp_path / "chosen", anchors=later)
    assert "input receipt used other identities" in problems(chosen)
    assert "input receipt used other identities" in _problems(current)

"""Permission to prepare features is separate from permission to launch an outer fold."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
import sys

import pytest

from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, category_plan
from pose_verification.datasets.synthetic_scenes import SyntheticInputReceipt, synthetic_tree_sha256
from pose_verification.evaluation.renderer_dispatch import (
    RendererSelection,
    activate_transfer_renderer,
)
from pose_verification.evaluation.run_guard import IdentityError, verify_locked_identities
from pose_verification.protocol import launch, original_run_timing, preparation
from pose_verification.protocol.launch import (
    OUTSTANDING_GATES,
    LaunchBlocked,
    transfer_launch_problems,
)
from pose_verification.protocol.preparation import (
    PreparationEvidence,
    feature_preparation_problems,
    require_feature_preparation,
)
from pose_verification.protocol.specification import (
    packaged_draft_specification,
    packaged_specification,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from evidence_fixtures import LOCK_SHA256, Case, active_identities
from feature_fixtures import install_stand_in_build, recorded_opens
from verified_input_fixtures import (
    ANCHORS,
    TRANSFER_PLAN,
    certified_parts,
    disguise_as_extracted,
    extract_after_the_manifest,
    review_generated_run,
    stored_receipt,
    trust_generated_parts,
    write_inputs,
)
from issued_lock_location import issued_lock

LOCK = issued_lock(Path("."))
DESIGN = "internal/project_design.md"


@pytest.fixture
def ready() -> dict:
    record, _lock = Case().build()
    return {
        "scope": SYNTHETIC_TRANSFER,
        "specification": packaged_specification(),
        "identities": {
            **active_identities(), "locked_sources_match": True, "unlisted_sources": [],
        },
        "selection": RendererSelection(scope=SYNTHETIC_TRANSFER),
        "evidence": PreparationEvidence(
            compatibility=record,
            expected_compatibility=copy.deepcopy(record),
            inputs=SyntheticInputReceipt(
                root="/generated",
                scope=SYNTHETIC_TRANSFER,
                tree_sha256=synthetic_tree_sha256(category_plan(SYNTHETIC_TRANSFER)),
                additional_scenes=(),
                **active_identities(),
            ),
        ),
    }


def _launch(ready: dict, **extra) -> list[str]:
    return transfer_launch_problems(
        specification=ready["specification"],
        lock_sha256=LOCK_SHA256,
        compatibility=ready["evidence"].compatibility,
        expected_compatibility=ready["evidence"].expected_compatibility,
        **extra,
    )


def test_preparation_does_not_wait_for_its_own_products(ready) -> None:
    with recorded_opens() as opened:
        assert feature_preparation_problems(**ready) == []
    assert opened == []
    record = require_feature_preparation(**ready)
    assert set(OUTSTANDING_GATES) < set(record["pending"])
    assert "reserved_renderer_parity" in record["pending"]
    assert record["authorizes_outer_run"] is False


def test_permission_to_prepare_never_launches_an_outer_fold(ready) -> None:
    problems = _launch(ready)
    for name in OUTSTANDING_GATES:
        assert f"outstanding gate: {name}" in problems
    assert "reserved renderer parity is missing" in problems
    problems = _launch(ready, parity={"scope": SYNTHETIC_TRANSFER})
    assert f"{SYNTHETIC_TRANSFER} parity cannot stand in for reserved parity" in problems


def _evidence(**changes):
    return lambda ready: ready.update(evidence=replace(ready["evidence"], **changes))


def _inputs(**changes):
    return lambda ready: ready.update(
        evidence=replace(ready["evidence"], inputs=replace(ready["evidence"].inputs, **changes))
    )


def _unverified(ready) -> None:
    record, _lock = Case(code={"rendering/depth.py": "0" * 64}).build()
    _evidence(compatibility=record, expected_compatibility=copy.deepcopy(record))(ready)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["identities"].update(locked_sources_match=False), "not verified against"),
        (lambda r: r["identities"].update(locked_sources_match="yes"), "not verified against"),
        (lambda r: r["identities"].update(specification_fingerprint="0"), "not verified against"),
        (lambda r: r["identities"].update(unlisted_sources=["runner.py"]), "added after the lock"),
        (lambda r: r["identities"].pop("unlisted_sources"), "were not checked"),
        (lambda r: r.update(selection=RendererSelection()), "selected for synthetic scope"),
        (
            lambda r: r.update(
                selection=RendererSelection(identity={"implementation": "x"}, scope=SYNTHETIC_TRANSFER)
            ),
            "unknown reference renderer",
        ),
        (
            lambda r: r.update(
                selection=RendererSelection({"implementation": "x"}, "x", SYNTHETIC_TRANSFER)
            ),
            "require the configured compiled renderer",
        ),
        (_unverified, "structural check is unverified: frame_alignment"),
        (_evidence(expected_compatibility=None), "not supported by the original evidence"),
        (_evidence(inputs=None), "no typed receipt"),
        (_evidence(inputs=True), "no typed receipt"),
        (_evidence(inputs={"problems": []}), "no typed receipt"),
        (_inputs(lock_sha256="0"), "another version"),
        (_inputs(scope="synthetic"), "does not cover every category"),
        (_inputs(tree_sha256="0"), "describes other files"),
        (_inputs(additional_scenes=("Gear/Scene_10",)), "unplanned scene folder"),
        (lambda r: r.update(evidence=None), "missing or untyped"),
        (lambda r: r.update(evidence=True), "missing or untyped"),
        (lambda r: r.update(evidence={"compatibility": None}), "missing or untyped"),
        (lambda r: r.update(scope="development"), "does not apply to development"),
    ],
)
def test_each_missing_or_stale_requirement_blocks_preparation(ready, change, message) -> None:
    change(ready)
    problems = feature_preparation_problems(**ready)
    assert len(problems) == 1 and message in problems[0]
    with pytest.raises(LaunchBlocked, match=message):
        require_feature_preparation(**ready)


def test_draft_specification_is_refused(ready) -> None:
    ready["specification"] = packaged_draft_specification()
    with pytest.raises(ValueError):
        feature_preparation_problems(**ready)


@pytest.fixture
def transfer_records(ready, tmp_path, monkeypatch) -> dict:
    """Complete transfer evidence that describes generated files."""

    root = write_inputs(tmp_path / "root")
    disguise_as_extracted(root)
    parts = certified_parts()
    folder = tmp_path / "build"
    folder.mkdir()
    build = install_stand_in_build(folder, monkeypatch, attested_by="generated test")
    ready.update(
        scope="transfer",
        selection=activate_transfer_renderer(identities=ready["identities"], **build),
        evidence=PreparationEvidence(
            compatibility=parts.compatibility,
            expected_compatibility=copy.deepcopy(parts.compatibility),
            inputs=stored_receipt(
                root, tmp_path / "receipt", TRANSFER_PLAN, parts.compatibility
            ),
            geometry=parts.geometry,
        ),
    )
    return ready


@pytest.fixture
def transfer(transfer_records, monkeypatch) -> dict:
    trust_generated_parts(monkeypatch)
    return transfer_records


def test_generated_files_fail_against_the_real_anchors(transfer_records) -> None:
    problems = feature_preparation_problems(**transfer_records)
    assert "reserved features require the attested build of the compiled renderer" in problems
    assert "input receipt used other identities" in problems


def test_complete_transfer_evidence_prepares_and_still_launches_nothing(transfer) -> None:
    with recorded_opens() as opened:
        record = require_feature_preparation(**transfer)
    assert not [path for path in opened if "/root/" in path]
    assert record["inputs"]["kind"] == "measured" and record["authorizes_outer_run"] is False
    assert record["geometry_record_sha256"] == transfer["evidence"].geometry.sha256
    problems = _launch(
        transfer,
        input_check=transfer["evidence"].inputs.input_check,
        additional_scenes=transfer["evidence"].inputs.additional_scenes,
    )
    for name in OUTSTANDING_GATES:
        assert f"outstanding gate: {name}" in problems
    assert "reserved renderer parity is missing" in problems


def _selected(**changes):
    return lambda ready: ready.update(selection=replace(ready["selection"], **changes))


def _changed_geometry(ready) -> None:
    record = ready["evidence"].geometry
    payload = {**record.payload, "certified": False}
    _evidence(geometry=replace(record, payload=payload))(ready)


@pytest.mark.parametrize(
    "change, message",
    [
        (_selected(attested=False), "attested build"),
        (_selected(library_path=None), "attested build"),
        (_selected(identity={"library_sha256": "0" * 64}), "attested build"),
        (_selected(scope=SYNTHETIC_TRANSFER), "selected for synthetic_transfer scope"),
        (lambda r: r["identities"].update(locked_sources_match=False), "not verified against"),
        (_unverified, "structural check is unverified"),
        (_evidence(geometry=None), "geometry record is missing or untyped"),
        (_changed_geometry, "not certified"),
        (_evidence(inputs=None), "cannot qualify real inputs"),
        (_evidence(inputs=True), "cannot qualify real inputs"),
        (_evidence(inputs={"problems": []}), "cannot qualify real inputs"),
    ],
)
def test_each_missing_transfer_requirement_blocks(transfer, change, message) -> None:
    change(transfer)
    with recorded_opens() as opened:
        assert any(message in item for item in feature_preparation_problems(**transfer))
    assert not [path for path in opened if "/root/" in path]
    with pytest.raises(LaunchBlocked):
        require_feature_preparation(**transfer)


def test_preparation_and_launch_derive_the_first_read_limit_again(
    transfer, tmp_path, monkeypatch
) -> None:
    """Archive identities and file counts stay stand-ins. The time rule is the production one."""

    monkeypatch.setattr(preparation, "input_problems", launch.input_problems)
    reviewed = original_run_timing.REVIEWED_RUN
    root = tmp_path / "root"
    compatibility = transfer["evidence"].compatibility
    compatibility["origin"]["input_archives"] = dict(ANCHORS.archives)
    latest = extract_after_the_manifest(root)
    anchors = review_generated_run(monkeypatch, compatibility, latest + 1)
    monkeypatch.setattr(preparation, "recorded_anchors", lambda *_arguments: anchors)
    receipt = stored_receipt(root, tmp_path / "late", TRANSFER_PLAN, compatibility, anchors)
    _evidence(
        inputs=receipt, expected_compatibility=copy.deepcopy(compatibility)
    )(transfer)
    files = receipt.input_check["n_files"]
    monkeypatch.setattr(launch, "planned_input_files", lambda _specification: files)
    assert feature_preparation_problems(**transfer) == []

    late = "an input was modified after the original measurement began"

    def problems(change=lambda _check: None) -> list[str]:
        check = copy.deepcopy(dict(receipt.input_check))
        change(check)
        return [item for item in _launch(transfer, input_check=check) if "input" in item]

    assert problems() == []
    for change in (
        lambda c: c.pop("times"),
        lambda c: c["times"].update(measurement_rule=None),
        lambda c: c["times"]["measurement_rule"].update(latest_changed_ns=latest + 1),
        lambda c: c["times"]["measurement_rule"].update(latest_modified_ns=latest + 1),
        lambda c: c["times"]["measurement_rule"].update(n_files=1),
        lambda c: c["times"]["run_manifest_rule"].update(
            latest_modified_ns=anchors.reference_ns
        ),
        lambda c: c.update(latest_modified_ns=1),
    ):
        assert problems(change) == [late]
    # An earlier limit, or none, refuses the same receipt in both places.
    stale = review_generated_run(monkeypatch, compatibility, latest)
    monkeypatch.setattr(preparation, "recorded_anchors", lambda *_arguments: stale)
    assert problems() == [late]
    assert "input receipt used other identities" in feature_preparation_problems(**transfer)
    monkeypatch.setattr(original_run_timing, "REVIEWED_RUN", reviewed)
    assert problems() == [late]


def test_generated_receipts_never_qualify_transfer(transfer, tmp_path) -> None:
    generated = stored_receipt(write_inputs(tmp_path / "generated"), tmp_path / "other")
    for inputs in (generated, SyntheticInputReceipt("/x", "transfer", "0", (), "0", "0")):
        _evidence(inputs=inputs)(transfer)
        assert any("cannot qualify" in item for item in feature_preparation_problems(**transfer))


def test_without_an_attestation_no_transfer_renderer_is_selected(ready, tmp_path, monkeypatch) -> None:
    build = install_stand_in_build(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="attest"):
        activate_transfer_renderer(identities=ready["identities"], **build)


def test_launch_checks_keep_their_mandatory_gates() -> None:
    assert launch.OUTSTANDING_GATES == ("isolated_reconstruction", "bounded_memory_cache")


@pytest.mark.skipif(
    not Path(LOCK).is_file() or not Path(DESIGN).is_file(),
    reason="the unpublished lock and design are absent",
)
def test_issued_lock_refuses_edited_sources(tmp_path) -> None:
    """A changed package is refused by the real lock check, with nothing replaced."""

    workspace = tmp_path / "workspace"
    package = workspace / "src" / "pose_verification"
    package.mkdir(parents=True)
    import pose_verification

    source = Path(pose_verification.__file__).parent
    for path in source.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".json", ".cpp"):
            target = package / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    for name in ("pyproject.toml", "uv.lock"):
        (workspace / name).write_bytes(Path(name).read_bytes())
    edited = package / "evaluation" / "labels.py"
    edited.write_bytes(edited.read_bytes() + b"\n")
    with pytest.raises(IdentityError, match="hash conflict"):
        verify_locked_identities(
            workspace=workspace,
            specification_path=package / "protocol" / "transfer_specification.json",
            lock_path=Path(LOCK),
            design_path=Path(DESIGN),
        )

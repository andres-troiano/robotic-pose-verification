"""Permission to prepare features is separate from permission to launch an outer fold."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
import sys

import pytest

from pose_verification.datasets.category_plan import SYNTHETIC_TRANSFER, category_plan
from pose_verification.datasets.synthetic_scenes import SyntheticInputReceipt, synthetic_tree_sha256
from pose_verification.evaluation.renderer_dispatch import RendererSelection
from pose_verification.evaluation.run_guard import IdentityError, verify_locked_identities
from pose_verification.protocol import launch
from pose_verification.protocol.launch import (
    OUTSTANDING_GATES,
    LaunchBlocked,
    transfer_launch_problems,
)
from pose_verification.protocol.preparation import (
    UNAVAILABLE_COMMANDS,
    PreparationEvidence,
    feature_preparation_problems,
    require_feature_preparation,
)
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    packaged_draft_specification,
    packaged_specification,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from evidence_fixtures import LOCK_SHA256, Case, active_identities
from feature_fixtures import recorded_opens

LOCK = "artifacts/models/transfer_protocol_v4/lock_manifest.json"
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


def test_real_preparation_stays_blocked_with_the_best_possible_records(ready) -> None:
    record = ready["evidence"].compatibility
    files = 1 + sum(
        1 + 2 * item["inventory"]["scenes"] + 3 * item["inventory"]["views"]
        for item in ready["specification"]["data"]["categories"].values()
    )
    check = {
        **active_identities(),
        "problems": [],
        "categories": list(ALL_CATEGORIES),
        "archives": dict(record["origin"]["input_archives"]),
        "n_files": files,
        "latest_modified_ns": 10,
    }
    synthetic = ready["evidence"].inputs
    ready["scope"] = "transfer"
    for inputs, extra in ((check, 0), (synthetic, 1), (True, 1), (None, 1)):
        ready["evidence"] = replace(ready["evidence"], inputs=inputs)
        problems = feature_preparation_problems(**ready)
        assert set(UNAVAILABLE_COMMANDS) < set(problems)
        assert "no renderer selection exists for reserved data" in problems
        assert len(problems) == len(UNAVAILABLE_COMMANDS) + 1 + extra
        with pytest.raises(LaunchBlocked):
            require_feature_preparation(**ready)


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

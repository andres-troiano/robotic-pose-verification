from __future__ import annotations

import copy

import pytest

from pose_verification.evaluation.renderer_parity import (
    COMPARISON_CODE,
    planned_target_scenes,
)
from pose_verification.protocol import launch
from pose_verification.protocol.launch import (
    LaunchBlocked,
    require_transfer_launch,
    transfer_launch_problems,
)
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    packaged_reference_renderer_specification,
    packaged_specification,
    require_frozen,
)
from pose_verification.rendering.qualification import packaged_hashes

from evidence_fixtures import LOCK_SHA256, Case, active_identities


@pytest.fixture
def complete(monkeypatch) -> dict:
    """Every record a launch needs. The parity arithmetic has its own tests."""

    specification = packaged_specification()
    record, _lock = Case().build()
    result = {"passed": True}
    monkeypatch.setattr(launch, "summarize_parity", lambda _selection, _comparisons: result)
    active = active_identities()
    files = 1 + sum(
        1 + 2 * item["inventory"]["scenes"] + 3 * item["inventory"]["views"]
        for item in specification["data"]["categories"].values()
    )
    gates = {
        name: {"status": "passed", "scope": "transfer", **active} for name in launch.OUTSTANDING_GATES
    }
    return {
        "specification": specification,
        "lock_sha256": LOCK_SHA256,
        "compatibility": record,
        "expected_compatibility": copy.deepcopy(record),
        "input_check": {
            **active,
            "problems": [],
            "categories": list(ALL_CATEGORIES),
            "archives": dict(record["origin"]["input_archives"]),
            "n_files": files,
            "latest_modified_ns": 10,
        },
        "additional_scenes": [],
        "gates": gates,
        "expected_gates": copy.deepcopy(gates),
        "parity": {
            "scope": "transfer",
            "specification_fingerprint": active["specification_fingerprint"],
            "comparison_code": packaged_hashes(COMPARISON_CODE),
            "selection": {
                "scenes": [
                    {"category": category, "scene": scene}
                    for category, scene in planned_target_scenes(specification)
                ],
                "candidate_keys": ["key"] * 135,
            },
            "comparisons": [],
            "result": result,
        },
    }


def test_only_complete_evidence_leaves_nothing_to_report(complete) -> None:
    assert transfer_launch_problems(**complete) == []
    require_transfer_launch(**complete)


def test_frozen_specification_alone_grants_no_permission() -> None:
    specification = packaged_specification()
    require_frozen(specification)
    problems = transfer_launch_problems(
        specification=specification,
        lock_sha256=LOCK_SHA256,
        compatibility=None,
        expected_compatibility=None,
    )
    assert len(problems) == 6
    with pytest.raises(LaunchBlocked, match="outstanding gate: isolated_reconstruction"):
        require_transfer_launch(
            specification=specification,
            lock_sha256=LOCK_SHA256,
            compatibility=None,
            expected_compatibility=None,
        )


def test_unchanged_original_pass_flags_are_not_a_compatibility_record(complete) -> None:
    complete["compatibility"] = Case().evidence()["preflight.json"].payload
    problems = transfer_launch_problems(**complete)
    assert any("not a compatibility record" in problem for problem in problems)


def _unverified(complete) -> None:
    record, _lock = Case(code={"rendering/depth.py": "0" * 64}).build()
    complete["compatibility"], complete["expected_compatibility"] = record, copy.deepcopy(record)


def _edited(complete) -> None:
    complete["compatibility"]["checks"][4]["problems"] = ["edited"]


@pytest.mark.parametrize(
    "change, message",
    [
        (_unverified, "structural check is unverified: frame_alignment"),
        (_edited, "not supported by the original evidence"),
        (lambda c: c.update(input_check=None), "have not been compared"),
        (lambda c: c["input_check"].update(problems=["x"]), "input check: x"),
        (lambda c: c["input_check"].update(n_files=1), "every planned file"),
        (lambda c: c["input_check"].update(latest_modified_ns=1_000), "modified after"),
        (lambda c: c["input_check"]["archives"].update(cad="0"), "other archive identities"),
        (lambda c: c["input_check"].update(lock_sha256="0"), "another version"),
        (lambda c: c.update(additional_scenes=None), "have not been checked"),
        (lambda c: c.update(additional_scenes=["Gear/Scene_10"]), "unplanned scene folder"),
        (lambda c: c["gates"].pop("bounded_memory_cache"), "outstanding gate: bounded_memory"),
        (lambda c: c["gates"]["isolated_reconstruction"].update(lock_sha256="0"), "another version"),
        (lambda c: c["gates"]["bounded_memory_cache"].update(scope="synthetic_transfer"), "stand in"),
        (lambda c: c["gates"]["bounded_memory_cache"].update(n_keys=1), "not supported by the prepared"),
        (lambda c: c["expected_gates"].pop("isolated_reconstruction"), "not supported by the prepared"),
        (lambda c: c.update(parity=None), "reserved renderer parity is missing"),
        (lambda c: c["parity"].update(scope="synthetic"), "cannot stand in for reserved"),
        (lambda c: c["parity"].update(comparison_code={}), "comparison code changed"),
        (lambda c: c["parity"]["selection"]["scenes"].pop(), "planned scenes"),
        (lambda c: c["parity"]["selection"]["candidate_keys"].append("k"), "predeclared sample"),
        (lambda c: c["parity"].update(result={"passed": False}), "did not pass"),
        (lambda c: c.update(unlisted_sources=["runner.py"]), "added after the lock"),
    ],
)
def test_each_missing_or_stale_requirement_blocks_launch(complete, change, message) -> None:
    change(complete)
    problems = transfer_launch_problems(**complete)
    assert len(problems) == 1 and message in problems[0]


def test_preceding_version_cannot_be_launched(complete) -> None:
    complete["specification"] = packaged_reference_renderer_specification()
    with pytest.raises(ValueError):
        transfer_launch_problems(**complete)

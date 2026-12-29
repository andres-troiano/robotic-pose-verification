from __future__ import annotations

import copy
import inspect
import json

import pytest

from pose_verification.evaluation import run_guard
from pose_verification.evaluation.isolated_features import (
    iter_view_candidates,
    reconstruct_view_features,
)
from pose_verification.protocol import specification as active
from pose_verification.protocol.certification import synthetic_certification
from pose_verification.protocol.preflight import validate_preflight_request
from pose_verification.protocol.renderer_amendment import (
    PERMITTED_CHANGES,
    AmendmentError,
    require_amendment_scope,
    semantic_diff,
)
from pose_verification.rendering.depth import render_depth
from pose_verification.rendering.qualification import DEPTH_SHA256


@pytest.fixture
def base():
    return active.packaged_reference_renderer_specification()


@pytest.fixture
def proposed():
    return active.packaged_specification()


def _set(payload, dotted: str, value) -> None:
    *parents, last = dotted.split(".")
    for part in parents:
        payload = payload[part]
    payload[last] = value


def test_active_version_changes_only_the_permitted_fields(base, proposed) -> None:
    diff = require_amendment_scope(proposed)
    assert {item["field"]: item["change"] for item in diff} == PERMITTED_CHANGES
    restored = copy.deepcopy(proposed)
    restored["version"] = base["version"]
    restored["geometry"]["renderer"] = base["geometry"]["renderer"]
    restored["execution"]["integrity_checks"] = base["execution"]["integrity_checks"]
    del restored["execution"]["structural_evidence"]
    assert restored == base
    for name in ("isolation", "near_z_mm"):
        assert proposed["geometry"]["renderer"][name] == base["geometry"]["renderer"][name]


def test_joint_alignment_and_default_calls_stay_on_the_reference_renderer(proposed) -> None:
    for function in (iter_view_candidates, reconstruct_view_features):
        assert inspect.signature(function).parameters["render_fn"].default is render_depth
    assert proposed["geometry"]["renderer"]["reference"]["sha256"] == DEPTH_SHA256


@pytest.mark.parametrize(
    "field, value",
    [
        ("models.spatial.fitting.epochs", 13),
        ("models.spatial.fitting.epochs", 12.0),
        ("models.spatial.fitting.seeds", [17, 29, 44]),
        ("models.spatial.execution.device", "mps"),
        ("evaluation.operational.coverage_target", 0.9),
        ("evaluation.decisions.tie_break.seed", 18),
        ("execution.post_freeze_corrections", "none"),
        ("execution.prohibited", []),
        ("execution.sealing", "seal each fold separately"),
        ("execution.target_label_isolation", "none"),
        ("folds.plan", []),
        ("geometry.alignment_check", "skipped"),
        ("geometry.evidence.agreement_band_mm", 2.5),
        ("geometry.renderer.near_z_mm", 1e-5),
        ("geometry.renderer.isolation", "joint"),
        ("symmetry.conventions.axial_shaft_local_z.refinement_factor", 5),
        ("symmetry.shaft_measurement.headed_terminal_resolution.coaxiality_flag_mm", 0.5),
        ("preflight_conditions", []),
    ],
)
def test_changed_scientific_setting_is_rejected(proposed, field, value) -> None:
    _set(proposed, field, value)
    with pytest.raises(AmendmentError, match=f"unrelated change: modified {field}"):
        require_amendment_scope(proposed)


def test_integrity_exception_keeps_the_rule_and_is_bounded(base, proposed) -> None:
    checks = proposed["execution"]["integrity_checks"]
    assert checks["rule"] == base["execution"]["integrity_checks"]
    exception = checks["exception"]
    assert exception["max_checks"] == 135 and exception["max_checks_per_scene"] == 3
    assert exception["decided_by"] == ["equality", "coverage"]
    assert "labels" in exception["excludes"] and "timing" in exception["excludes"]


@pytest.mark.parametrize(
    "field, value",
    [
        ("execution.integrity_checks", "any comparison"),
        ("execution.integrity_checks.rule", "keys only"),
        ("execution.integrity_checks.exception.max_checks", 136),
        ("execution.integrity_checks.exception.max_checks_per_scene", 4),
        ("execution.integrity_checks.exception.excludes", ["labels"]),
        ("execution.integrity_checks.exception.decided_by", ["equality", "coverage", "speed"]),
        ("execution.integrity_checks.exception.applies_to", "every reserved check"),
        ("execution.integrity_checks.second_exception", {}),
        ("geometry.renderer.qualification.library_sha256", "0" * 64),
        ("geometry.renderer.qualification.host.chip", "Apple M5"),
        ("geometry.renderer.reserved_parity.positions", ["0"]),
        ("geometry.renderer.execution_guard.fallback", "python"),
        ("execution.structural_evidence", {}),
    ],
)
def test_broader_value_in_a_permitted_field_is_rejected(proposed, field, value) -> None:
    _set(proposed, field, value)
    with pytest.raises(AmendmentError, match=f"proposed value differs on {field}"):
        require_amendment_scope(proposed)


def test_removed_added_and_absent_fields_are_rejected(proposed) -> None:
    removed = copy.deepcopy(proposed)
    del removed["ledger"]["off_image"]
    with pytest.raises(AmendmentError, match="removed ledger.off_image"):
        require_amendment_scope(removed)
    added = copy.deepcopy(proposed)
    added["geometry"]["renderer"]["fallback"] = "python"
    with pytest.raises(AmendmentError, match="added geometry.renderer.fallback"):
        require_amendment_scope(added)
    absent = copy.deepcopy(proposed)
    del absent["geometry"]["renderer"]["execution_guard"]
    with pytest.raises(AmendmentError, match="absent: geometry.renderer.execution_guard"):
        require_amendment_scope(absent)


def _unissued_draft(proposed) -> dict:
    """The earlier draft had no evidence policy and still listed its open choice."""

    draft = copy.deepcopy(proposed)
    del draft["execution"]["structural_evidence"]
    draft["status"] = "draft"
    draft["unresolved_choices"] = [{"choice": "preflight reuse", "detail": "undecided"}]
    return draft


def test_relabeled_draft_or_base_cannot_become_the_active_version(base, proposed, tmp_path) -> None:
    draft = _unissued_draft(proposed)
    relabeled = {**draft, "status": "frozen", "unresolved_choices": []}
    for number, payload in enumerate(
        [draft, relabeled, {**relabeled, "version": 3}, base, {**base, "version": 4}]
    ):
        for check in (active.validate_specification, active.require_frozen, active.bind_settings):
            with pytest.raises(ValueError):
                check(payload)
        with pytest.raises(AmendmentError):
            require_amendment_scope(payload)
        with pytest.raises(ValueError):
            synthetic_certification(payload)
        with pytest.raises(ValueError):
            validate_preflight_request(
                specification=payload,
                scope="synthetic",
                evidence_kind="synthetic",
                root=tmp_path,
                output_dir=tmp_path / "preflight",
            )
        stored = tmp_path / f"payload_{number}.json"
        stored.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            run_guard.verify_locked_identities(
                workspace=tmp_path,
                specification_path=stored,
                lock_path=tmp_path / "absent_lock.json",
                design_path=tmp_path / "absent_design.md",
            )
    assert not (tmp_path / "preflight").exists()


def test_semantic_diff_separates_number_types_and_reports_both_values() -> None:
    assert semantic_diff({"a": 1}, {"a": 1}) == []
    assert semantic_diff({"a": 1}, {"a": 1.0}) == [
        {"field": "a", "change": "modified", "current": 1, "proposed": 1.0}
    ]
    assert semantic_diff({"a": {"b": True}}, {"a": {}})[0]["change"] == "removed"

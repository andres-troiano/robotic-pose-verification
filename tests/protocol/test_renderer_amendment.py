from __future__ import annotations

import copy
import inspect
import json

import pytest

from pose_verification.datasets.archives import sha256_file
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
    build_draft,
    check_draft,
    draft_digest,
    require_amendment_scope,
    semantic_diff,
)
from pose_verification.rendering.depth import render_depth


@pytest.fixture
def current():
    return active.packaged_specification()


@pytest.fixture
def draft(current):
    return build_draft(current)


def _set(payload, dotted: str, value) -> None:
    *parents, last = dotted.split(".")
    for part in parents:
        payload = payload[part]
    payload[last] = value


def test_draft_changes_only_the_permitted_fields(current, draft) -> None:
    assert {item["field"]: item["change"] for item in draft["diff"]} == PERMITTED_CHANGES
    restored = copy.deepcopy(draft["proposed"])
    for name in ("version", "status", "unresolved_choices"):
        restored[name] = current[name]
    restored["geometry"]["renderer"] = current["geometry"]["renderer"]
    restored["execution"]["integrity_checks"] = current["execution"]["integrity_checks"]
    assert restored == current
    for name in ("isolation", "near_z_mm"):
        assert draft["proposed"]["geometry"]["renderer"][name] == current["geometry"]["renderer"][name]


def test_drafting_leaves_the_active_specification_and_renderer_unchanged(current, draft) -> None:
    assert active.fingerprint(current) == run_guard.SPEC_FINGERPRINT
    assert active.packaged_specification() == active.build_specification()
    active.require_frozen(active.packaged_specification())
    for function in (iter_view_candidates, reconstruct_view_features):
        assert inspect.signature(function).parameters["render_fn"].default is render_depth
    assert draft["proposed"]["geometry"]["renderer"]["reference"]["sha256"] == run_guard.DEPTH_SHA256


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
def test_changed_scientific_setting_is_rejected(current, draft, field, value) -> None:
    _set(draft["proposed"], field, value)
    with pytest.raises(AmendmentError, match=f"unrelated change: modified {field}"):
        require_amendment_scope(current, draft["proposed"])


def test_integrity_exception_keeps_the_rule_and_is_bounded(current, draft) -> None:
    proposed = draft["proposed"]["execution"]["integrity_checks"]
    assert proposed["rule"] == current["execution"]["integrity_checks"]
    exception = proposed["exception"]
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
        ("unresolved_choices", [{"choice": "none", "detail": "nothing is open"}]),
    ],
)
def test_broader_value_in_a_permitted_field_is_rejected(current, draft, field, value) -> None:
    _set(draft["proposed"], field, value)
    with pytest.raises(AmendmentError, match=f"proposed value differs on {field}"):
        require_amendment_scope(current, draft["proposed"])


def test_removed_added_and_absent_fields_are_rejected(current, draft) -> None:
    removed = copy.deepcopy(draft["proposed"])
    del removed["ledger"]["off_image"]
    with pytest.raises(AmendmentError, match="removed ledger.off_image"):
        require_amendment_scope(current, removed)
    added = copy.deepcopy(draft["proposed"])
    added["geometry"]["renderer"]["fallback"] = "python"
    with pytest.raises(AmendmentError, match="added geometry.renderer.fallback"):
        require_amendment_scope(current, added)
    absent = copy.deepcopy(draft["proposed"])
    del absent["geometry"]["renderer"]["execution_guard"]
    with pytest.raises(AmendmentError, match="absent: geometry.renderer.execution_guard"):
        require_amendment_scope(current, absent)


def test_stored_draft_must_equal_a_fresh_derivation(current, draft) -> None:
    check_draft(json.loads(json.dumps(draft)), current)
    for field, value in (
        ("schema", "renderer_specification"),
        ("runnable", True),
        ("evidence.development_comparison.mismatches", 1),
    ):
        altered = copy.deepcopy(draft)
        _set(altered, field, value)
        assert draft_digest(altered) != draft["draft_digest"]
        with pytest.raises(AmendmentError, match=f"differs on {field}"):
            check_draft(altered, current)


def test_draft_digest_is_not_a_specification_fingerprint(draft) -> None:
    body = {name: value for name, value in draft.items() if name != "draft_digest"}
    assert draft["draft_digest"] == draft_digest(draft)
    assert draft["draft_digest"] not in {
        active.fingerprint(draft["proposed"]),
        active.fingerprint(body),
        draft["current"]["fingerprint"],
    }


def _issued(draft, version: int):
    proposed = copy.deepcopy(draft["proposed"])
    proposed.update({"version": version, "status": "frozen", "unresolved_choices": []})
    return proposed


def test_draft_cannot_satisfy_the_active_freeze_and_launch_checks(
    draft, tmp_path, monkeypatch
) -> None:
    variants = [draft, draft["proposed"], _issued(draft, 3), _issued(draft, 4)]
    for number, payload in enumerate(variants):
        for check in (active.validate_specification, active.require_frozen, active.bind_settings):
            with pytest.raises(ValueError):
                check(payload)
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
        design = tmp_path / "design.md"
        design.write_text("synthetic design\n", encoding="utf-8")
        monkeypatch.setattr(run_guard, "DESIGN_SHA256", sha256_file(design))
        with pytest.raises(ValueError, match="specification"):
            run_guard.verify_locked_identities(
                workspace=tmp_path,
                specification_path=stored,
                lock_path=tmp_path / "absent_lock.json",
                design_path=design,
            )
    assert not (tmp_path / "preflight").exists()
    # Raising the installed version alone would still leave the draft unfrozen and different.
    monkeypatch.setattr(active, "VERSION", 4)
    with pytest.raises(ValueError, match="geometry.renderer"):
        active.require_frozen(draft["proposed"])


def test_semantic_diff_separates_number_types_and_reports_both_values() -> None:
    assert semantic_diff({"a": 1}, {"a": 1}) == []
    assert semantic_diff({"a": 1}, {"a": 1.0}) == [
        {"field": "a", "change": "modified", "current": 1, "proposed": 1.0}
    ]
    assert semantic_diff({"a": {"b": True}}, {"a": {}})[0]["change"] == "removed"

from __future__ import annotations

import copy

import pytest

from pose_verification.evaluation import alignment
from pose_verification.protocol import structural_evidence as reuse
from pose_verification.protocol.certification import rebind_geometry_certification
from pose_verification.protocol.specification import (
    REUSABLE_STRUCTURAL_CHECKS,
    packaged_specification,
)
from pose_verification.rendering import compiled, depth

from evidence_fixtures import Case, digest, geometry_source


def _statuses(case: Case) -> dict[str, str]:
    record, _lock = case.build()
    return {item["condition"]: item["status"] for item in record["checks"]}


def _unverified(case: Case) -> set[str]:
    return {name for name, status in _statuses(case).items() if status == reuse.UNVERIFIED}


def _problems(case: Case, condition: str) -> str:
    record, _lock = case.build()
    return "; ".join(
        problem
        for item in record["checks"]
        if item["condition"] == condition
        for problem in item["problems"]
    )


def test_version_change_reuses_all_seven_checks_without_rendering(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("evidence reuse must not render")

    monkeypatch.setattr(depth, "render_depth", refuse)
    monkeypatch.setattr(compiled, "render_depth_compiled", refuse)
    for name in [name for name in vars(alignment) if callable(getattr(alignment, name))]:
        if getattr(getattr(alignment, name), "__module__", "") == alignment.__name__:
            monkeypatch.setattr(alignment, name, refuse)
    record, _lock = Case().build()
    statuses = {item["condition"]: item["status"] for item in record["checks"]}
    assert tuple(statuses) == tuple(REUSABLE_STRUCTURAL_CHECKS) and len(statuses) == 7
    direct = {name for name, status in statuses.items() if status == reuse.REUSABLE}
    assert direct == {"axis_measurement", "screw_sampling"}
    assert set(statuses.values()) == {reuse.REUSABLE, reuse.REUSABLE_AFTER_INPUT_CHECK}
    assert record["certifies_gates"] is record["authorizes_outer_run"] is False
    assert record["origin"]["specification_version"] == 3


def test_isolated_rendering_is_not_a_dependency_of_any_check() -> None:
    names = {name for needs in reuse.DEPENDENCIES.values() for name in needs.code}
    assert not {name for name in names if "compiled" in name or "triangle_depth" in name}
    assert not {name for name in names if name.startswith("evaluation/isolated")}
    assert _unverified(Case(code={"rendering/triangle_depth.cpp": "0" * 64})) == set()


@pytest.mark.parametrize(
    "name, affected",
    [
        ("rendering/depth.py", {"frame_alignment"}),
        ("evaluation/alignment.py", {"frame_alignment"}),
        ("datasets/visibility.py", {"visibility_encoding"}),
        ("geometry/headed_shaft.py", {"axis_measurement", "screw_sampling"}),
        (
            "protocol/preflight.py",
            set(REUSABLE_STRUCTURAL_CHECKS) - {"axis_measurement", "screw_sampling"},
        ),
    ],
)
def test_changed_code_invalidates_only_the_checks_that_used_it(name, affected) -> None:
    assert _unverified(Case(code={name: "0" * 64})) == affected


def test_changed_joint_setting_invalidates_alignment(monkeypatch) -> None:
    base = reuse.packaged_reference_renderer_specification()
    base["geometry"]["renderer"]["near_z_mm"] = 0.5
    monkeypatch.setattr(reuse, "packaged_reference_renderer_specification", lambda: base)
    assert "setting changed since the measurement: geometry.renderer.near_z_mm" in _problems(
        Case(), "frame_alignment"
    )
    assert _unverified(Case()) == {"frame_alignment"}


@pytest.mark.parametrize("name", [*reuse.PREFLIGHT_FILES, reuse.RUN_MANIFEST, reuse.ORIGINAL_LOCK])
def test_absent_evidence_leaves_every_check_unverified(name) -> None:
    assert _unverified(Case(absent=(name,))) == set(REUSABLE_STRUCTURAL_CHECKS)


def test_evidence_edited_after_the_lock_is_refused() -> None:
    case = Case()
    edited = copy.deepcopy(case.payloads["visibility_encoding.json"])
    edited["records_checked"] = 6
    case.tampered["visibility_encoding.json"] = edited
    assert "differs from the locked digest" in _problems(case, "visibility_encoding")
    assert _unverified(case) == {"visibility_encoding"}


def test_missing_scene_coverage_is_refused() -> None:
    case = Case()
    alignment_payload = case.payloads["frame_alignment.json"]
    alignment_payload["scenes"].pop()
    alignment_payload["n_scenes"] -= 1
    assert "does not cover every planned scene" in _problems(case, "frame_alignment")
    case = Case()
    case.payloads["shared_arrangements.json"]["matching_scene_numbers"].pop()
    assert "does not cover every development and reserved scene" in _problems(
        case, "shared_arrangements"
    )


@pytest.mark.parametrize(
    "field, value", [("inverted_control_worse", False), ("status", "failed")]
)
def test_alignment_scene_without_its_controls_is_refused(field, value) -> None:
    case = Case()
    case.payloads["frame_alignment.json"]["scenes"][3][field] = value
    assert "frame_alignment" in _unverified(case)


def test_pass_flag_alone_or_another_run_is_refused() -> None:
    case = Case()
    report = case.evidence()["preflight.json"].payload
    case.payloads["frame_alignment.json"] = {"status": "passed"}
    case.payloads["preflight.json"] = report
    assert "frame_alignment" in _unverified(case)
    case = Case()
    report = case.evidence()["preflight.json"].payload
    case.payloads["preflight.json"] = {**report, "scope": "development"}
    assert _unverified(case) == set(REUSABLE_STRUCTURAL_CHECKS)


def test_wrong_certificate_lineage_is_refused() -> None:
    other = geometry_source()
    other["axis_transforms"]["chrome_screw_point_mm"] = [0.3, 0.2, 0.0]
    rebound = rebind_geometry_certification(other, digest(other), packaged_specification())
    assert _unverified(Case(geometry=rebound)) == {"axis_measurement", "screw_sampling"}


def test_digests_of_incomplete_evidence_cannot_be_locked() -> None:
    evidence = Case().evidence()
    assert set(reuse.evidence_digests(evidence)) == set(evidence)
    evidence["resources.json"] = reuse.StoredRecord(None, None)
    with pytest.raises(ValueError, match="missing or unreadable: resources.json"):
        reuse.evidence_digests(evidence)


def test_certificate_must_describe_the_cad_seen_by_the_original_run() -> None:
    case = Case()
    case.payloads["source_identity.json"]["geometry_record"]["cad"]["gear"]["sha256"] = "0" * 64
    assert "another CAD identity for gear" in _problems(case, "axis_measurement")

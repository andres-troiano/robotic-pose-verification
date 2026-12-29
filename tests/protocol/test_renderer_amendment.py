from __future__ import annotations

import copy
import hashlib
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
    QUALIFICATION,
    AmendmentError,
    build_draft,
    build_problems,
    check_draft,
    draft_digest,
    require_amendment_scope,
    require_qualified_build,
    semantic_diff,
)
from pose_verification.rendering import compiled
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
        ("execution.integrity_checks", "none"),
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
        ("proposed.geometry.renderer.qualification.library_sha256", "0" * 64),
        ("proposed.geometry.renderer.reserved_parity.positions", ["0"]),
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


@pytest.fixture
def build(tmp_path):
    """A stand-in library with a complete record and a matching qualification."""

    library = tmp_path / "library.bin"
    library.write_bytes(b"not a loadable library")
    qualification = copy.deepcopy(QUALIFICATION)
    qualification["library_sha256"] = sha256_file(library)
    record = {
        "architecture": "arm64",
        "candidate": {
            name: qualification["build"][name] for name in ("compiler", "compiler_version", "flags")
        },
        "candidate_library_sha256": qualification["library_sha256"],
    }
    path = tmp_path / "build.json"

    def write(payload) -> None:
        path.write_text(json.dumps(payload), encoding="utf-8")
        qualification["build_record_sha256"] = sha256_file(path)

    write(record)
    return {
        "qualification": qualification,
        "library": library,
        "record": record,
        "path": path,
        "write": write,
    }


def _problems(build, **changes) -> list[str]:
    arguments = {
        "library": build["library"],
        "build_record": build["path"],
        "architecture": "arm64",
        **changes,
    }
    return build_problems(build["qualification"], **arguments)


def test_matching_build_is_accepted_without_loading_the_library(build, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("the guard must not load or compile a library")

    monkeypatch.setattr(compiled, "CDLL", refuse)
    monkeypatch.setattr(compiled.subprocess, "run", refuse)
    before = sorted(build["library"].parent.iterdir())
    assert _problems(build) == []
    require_qualified_build(
        build["qualification"],
        library=build["library"],
        build_record=build["path"],
        architecture="arm64",
    )
    assert sorted(build["library"].parent.iterdir()) == before


def test_missing_or_changed_identities_block_the_proposed_path(build, tmp_path) -> None:
    assert _problems(build, library=None) == ["compiled library is missing"]
    assert _problems(build, build_record=tmp_path / "absent.json") == ["build record is missing"]
    assert _problems(build, architecture="x86_64") == [
        "machine architecture differs from the qualified build"
    ]
    other = tmp_path / "other.bin"
    other.write_bytes(b"another library")
    assert _problems(build, library=other) == [
        "compiled library differs from the qualified library"
    ]
    for part in ("binding", "source"):
        altered = {**build, "qualification": copy.deepcopy(build["qualification"])}
        altered["qualification"][part]["sha256"] = hashlib.sha256(b"edited").hexdigest()
        assert len(_problems(altered)) == 1
        with pytest.raises(AmendmentError, match=part):
            require_qualified_build(
                altered["qualification"],
                library=build["library"],
                build_record=build["path"],
                architecture="arm64",
            )


def test_incomplete_or_different_build_evidence_blocks_the_proposed_path(build) -> None:
    record = build["record"]
    for name in ("compiler", "compiler_version", "flags"):
        partial = copy.deepcopy(record)
        del partial["candidate"][name]
        build["write"](partial)
        assert _problems(build) == [f"build record is incomplete: {name}"]
    for name, reported in (
        ("architecture", "architecture"),
        ("candidate_library_sha256", "library_sha256"),
        ("candidate", "candidate"),
    ):
        build["write"]({key: value for key, value in record.items() if key != name})
        assert _problems(build) == [f"build record is incomplete: {reported}"]
    fast = copy.deepcopy(record)
    fast["candidate"]["flags"] = [*fast["candidate"]["flags"], "-ffast-math"]
    build["write"](fast)
    assert _problems(build) == ["build record differs on flags"]
    # A complete record that is not the reviewed one is refused as well.
    build["write"](record)
    build["path"].write_text(json.dumps(record, indent=2), encoding="utf-8")
    assert _problems(build) == ["build record differs from the qualified record"]


def test_semantic_diff_separates_number_types_and_reports_both_values() -> None:
    assert semantic_diff({"a": 1}, {"a": 1}) == []
    assert semantic_diff({"a": 1}, {"a": 1.0}) == [
        {"field": "a", "change": "modified", "current": 1, "proposed": 1.0}
    ]
    assert semantic_diff({"a": {"b": True}}, {"a": {}})[0]["change"] == "removed"

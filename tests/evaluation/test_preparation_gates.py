"""Gates derived from generated prepared outputs, and every reason to refuse them."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields, replace
import json
from pathlib import Path

import numpy as np
import pytest

from pose_verification.datasets.category_plan import DEVELOPMENT_CATEGORIES, ScopeError
from pose_verification.datasets.synthetic_scenes import synthetic_views
from pose_verification.evaluation import preparation_gates
from pose_verification.evaluation.isolated_features import CandidateFeatures
from pose_verification.evaluation.prepared_ledger import LEDGER_FIELDS, check_ledger_row
from pose_verification.evaluation.preparation_gates import read_gate_records, write_gate_records
from pose_verification.preprocessing.storage import IntegrityError, fingerprint
from pose_verification.protocol.launch import OUTSTANDING_GATES

from feature_fixtures import recorded_opens
from seven_category_fixtures import PLAN, identities
from transfer_run_fixtures import TransferCase, build_transfer_case, edit_json
from verified_input_fixtures import TRANSFER_PLAN


@pytest.fixture(scope="module")
def case(tmp_path_factory) -> TransferCase:
    with pytest.MonkeyPatch.context() as patch:
        yield build_transfer_case(tmp_path_factory.mktemp("gates").resolve(), patch)


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _changed(path: Path, change):
    """Damage one stored file and put its bytes back afterwards."""

    original = path.read_bytes()
    try:
        change(path)
        yield
    finally:
        path.write_bytes(original)


def test_gates_bind_every_identity_without_opening_a_label(case, tmp_path) -> None:
    with recorded_opens() as opened:
        prepared = case.derive()
    assert not [path for path in opened if str(case.labels) in path or "GT_world2obj" in path]
    assert set(prepared.gates) == set(OUTSTANDING_GATES)
    summary = _json(case.features / "summary.json")
    for gate in prepared.gates.values():
        assert gate["scope"] == "transfer" and gate["authorizes_outer_run"] is False
        assert gate["lock_sha256"] == identities()["lock_sha256"]
        assert gate["inputs"]["receipt_sha256"] == case.common["evidence"].inputs.sha256
        assert gate["reserved"]["cohort_fingerprint"] == summary["cohort_fingerprint"]
        assert gate["preparation_sha256"] == fingerprint(
            _json(case.features / "feature_preparation.json")
        )
        assert gate["parity_sha256"] == _json(case.features / "renderer_parity.json")["evidence_sha256"]
    assert case.derive().gates == prepared.gates
    write_gate_records(tmp_path / "gates", prepared.gates)
    assert (tmp_path / "gates").stat().st_mode & 0o777 == 0o700
    assert read_gate_records(tmp_path / "gates") == json.loads(json.dumps(prepared.gates))
    with pytest.raises(FileExistsError):
        write_gate_records(tmp_path / "gates", prepared.gates)


def test_cache_gate_reads_both_stores_as_one_in_bounded_batches(case, monkeypatch) -> None:
    sizes = []
    read = preparation_gates._read_batch

    def counted(tensors, keys, recorded):
        sizes.append(len(keys))
        return read(tensors, keys, recorded)

    monkeypatch.setattr(preparation_gates, "_read_batch", counted)
    before = sorted(case.folder.rglob("*.npy"))
    prepared = case.derive()
    observed = prepared.gates["bounded_memory_cache"]["observed"]
    stores = [
        _json(folder / "signed_cache/index.json")["keys"]
        for folder in (case.development, case.features)
    ]
    assert list(prepared.tensors) == stores[0] + stores[1]
    assert {key.split("|")[0] for key in stores[0]} == set(DEVELOPMENT_CATEGORIES)
    assert max(sizes) == 128 and observed["largest_batch_bytes"] == 128 * 4 * 64 * 64 * 4
    assert list(observed["folds"]) == list(TRANSFER_PLAN.reserved)
    for target, counts in observed["folds"].items():
        held = [key for key in prepared.tensors if key.startswith(f"{target}|")]
        assert counts == {"fitting_keys": observed["n_keys"] - len(held), "target_keys": len(held)}
    assert "not measured" in prepared.gates["bounded_memory_cache"]["memory"]
    assert sorted(case.folder.rglob("*.npy")) == before


def test_label_free_cohort_keeps_every_kind_of_view(case) -> None:
    cohort = case.derive().cohort
    excluded = {"tube_fitting|2|Ensenso|PPF|11", "d_sub_connector|2|Ensenso|PPF|11"}
    listed = [view.view_key for view in synthetic_views(PLAN) if view.view_key not in excluded]
    assert cohort.view_keys == listed
    filled = {item.view_key for item in cohort.candidates}
    assert {"zigzag|1|Ensenso|PPF|11", "din_connector|4|Ensenso|PPF|10"} <= set(listed) - filled
    assert any(item.off_image for item in cohort.candidates)
    assert any(not item.valid_transform for item in cohort.candidates)
    zero = [item for item in cohort.eligible_candidates() if item.features.valid_returns == 0]
    assert {item.view_key for item in zero} == {"eye_bolt|3|Ensenso|PPF|11"}


def _set(**changes):
    return lambda path: edit_json(path, **changes)


def _signed(change):
    """Edit parity evidence and hash it again, so its own hash does not reveal the edit."""

    def apply(path: Path) -> None:
        payload = _json(path)
        change(payload)
        body = {name: value for name, value in payload.items() if name != "evidence_sha256"}
        path.write_text(json.dumps({**body, "evidence_sha256": fingerprint(body)}), encoding="utf-8")

    return apply


def _drop_comparison(payload) -> None:
    payload["comparisons"].pop()
    payload["native_calls"] -= 1


def _shift_selection(payload) -> None:
    selection = payload["selection"]
    selection["valid_inventory_sha256"] = "0" * 64
    body = {name: value for name, value in selection.items() if name != "selection_sha256"}
    selection["selection_sha256"] = fingerprint(body)
    payload["result"]["selection_sha256"] = selection["selection_sha256"]


def _swap_rows(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[1], lines[2] = lines[2], lines[1]
    path.write_text("".join(lines), encoding="utf-8")


def _drop_row(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-1]), encoding="utf-8")


def _swap_keys(path: Path) -> None:
    keys = _json(path)["keys"]
    edit_json(path, keys=[keys[1], keys[0], *keys[2:]])


def _flip_last_byte(path: Path) -> None:
    payload = path.read_bytes()
    path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))


BOUNDED = "bounded rehearsal; never a full cohort"


@pytest.mark.parametrize(
    "file, change, message",
    [
        ("features/run_manifest.json", _set(bounded_views_per_category=2), "bounded_views"),
        ("features/run_manifest.json", _set(smoke_only=True), "smoke_only"),
        ("features/run_manifest.json", _set(lock_sha256="0" * 64), "lock_sha256"),
        ("features/run_manifest.json", _set(specification_fingerprint="0" * 64), "specification"),
        ("features/run_manifest.json", _set(scope="synthetic_transfer"), "differs on scope"),
        ("features/run_manifest.json", _set(evidence_kind="synthetic"), "evidence_kind"),
        ("features/run_manifest.json", _set(rendered_categories=["gear"]), "rendered_categories"),
        ("features/run_manifest.json", _set(ordered_view_keys=[]), "ordered_view_keys"),
        ("features/feature_preparation.json", _set(compatibility_sha256="0"), "other evidence"),
        ("features/summary.json", _set(status="partial"), "not a complete run"),
        ("features/summary.json", _set(prevalence=0.5), "without outcome summaries"),
        ("features/summary.json", _set(cohort_fingerprint="0"), "summary differs"),
        ("features/summary.json", _set(cache_content_fingerprint="0"), "validated preprocessing"),
        ("features/cohort/cohort_manifest.json", _set(coverage=BOUNDED), "bounded"),
        ("features/cohort/cohort_manifest.json", _set(labels_present=True), "free of labels"),
        ("features/cohort/cohort_manifest.json", _set(fingerprint="0"), "fingerprint"),
        ("features/cohort/cohort_manifest.json", _set(scope="synthetic_transfer"), "scope"),
        ("features/cohort/candidates.csv", _swap_rows, "ledger differs"),
        ("features/cohort/candidates.csv", _drop_row, "ledger differs"),
        ("features/cohort/views.csv", _drop_row, "view table differs"),
        ("features/cohort/fitting_eligible_index.json", _swap_keys, "other eligible"),
        ("features/shards/{shard}/candidates.csv", _drop_row, "differs from its shard"),
        ("features/signed_cache/index.json", _swap_keys, "missing fitting keys"),
        ("features/signed_cache/index.json", _set(cohort_fingerprint="0"), "stale"),
        ("features/signed_cache/signed_tensors.npy", _flip_last_byte, "identity mismatch"),
        ("features/renderer_parity.json", _set(native_calls=1), "changed after"),
        ("features/renderer_parity.json", _signed(_drop_comparison), "did not pass"),
        ("features/renderer_parity.json", _signed(lambda p: p.update(scope="synthetic")), "stand in"),
        ("features/renderer_parity.json", _signed(lambda p: p.update(comparison_code={})), "code"),
        ("features/renderer_parity.json", _signed(lambda p: p.update(renderer_identity={})), "another"),
        ("features/renderer_parity.json", _signed(_shift_selection), "prepared ledger"),
        ("development/run_manifest.json", _set(lock_sha256="0" * 64), "lock_sha256"),
        ("development/run_manifest.json", _set(evidence_kind="synthetic"), "evidence_kind"),
        ("development/cohort/candidates.csv", _swap_rows, "ledger differs"),
        ("development/signed_cache/signed_tensors.npy", _flip_last_byte, "other evidence"),
    ],
)
def test_damaged_or_foreign_outputs_support_no_gate(case, file, change, message) -> None:
    if "{shard}" in file:
        folder = case.features / "shards"
        found = next(path for path in sorted(folder.rglob("candidates.csv")) if path.stat().st_size)
        file = file.format(shard=found.parent.relative_to(folder))
    with _changed(case.folder / file, change), recorded_opens() as opened:
        with pytest.raises(ValueError, match=message):
            case.derive()
    assert not [path for path in opened if str(case.labels) in path]


@pytest.mark.parametrize(
    "file",
    ["renderer_parity.json", "summary.json", "signed_cache/index.json", "cohort/view_sources.json"],
)
def test_missing_outputs_support_no_gate(case, tmp_path, file) -> None:
    path = case.features / file
    path.rename(tmp_path / "kept")
    try:
        with pytest.raises((ValueError, FileNotFoundError)):
            case.derive()
    finally:
        (tmp_path / "kept").rename(path)


def test_stale_evidence_and_other_scopes_support_no_gate(case) -> None:
    evidence = case.common["evidence"]
    for message, changes in (
        ("belong to the issued lock", {"identities": {**identities(), "lock_sha256": "0" * 64}}),
        ("added after the lock", {"identities": {**identities(), "unlisted_sources": ["new.py"]}}),
        ("not verified against", {"identities": {**identities(), "locked_sources_match": False}}),
        ("synthetic or untyped", {"evidence": replace(evidence, inputs=evidence.inputs.payload)}),
        ("renderer was selected for", {"scope": PLAN.scope}),
    ):
        with pytest.raises(ValueError, match=message):
            case.derive(**changes)
    with pytest.raises(ScopeError, match="no transfer gates"):
        case.derive(scope="development")


def test_inventory_must_match_the_specification(case, monkeypatch) -> None:
    counts = preparation_gates.specification_counts(None)
    for name, field, change in (
        ("gear", "proposals", 1),
        ("gear", "views", 1),
        ("din_connector", "empty_lists", -1),
        # Both categories have an excluded view, whose proposals count as listed.
        ("d_sub_connector", "proposals", 1),
        ("d_sub_connector", "proposals", -1),
        ("tube_fitting", "proposals", 1),
    ):
        changed = {**counts, name: {**counts[name], field: counts[name][field] + change}}
        monkeypatch.setattr(preparation_gates, "specification_counts", lambda _s, c=changed: c)
        with pytest.raises(IntegrityError, match=f"inventory of {name}"):
            case.derive()


def _row(**changes) -> dict[str, str]:
    row = dict.fromkeys(LEDGER_FIELDS, "")
    view = synthetic_views(PLAN)[-1]
    row.update(
        view_key=view.view_key, category=view.category, scene=str(view.scene),
        candidate_index0="0", candidate_key=f"{view.view_key}|0",
        valid_transform="True", score_defined="True", off_image="False",
        zero_valid_returns="False", silhouette_pixels="10", agreement="4", nearer="3",
        farther="2", missing="1", valid_returns="9", support="0.4", eligible="True",
        fitting_eligible="True", cache_status="scored",
    )
    return {**row, **changes}


def test_ledger_fields_are_those_of_the_feature_step() -> None:
    names = [item.name for item in fields(CandidateFeatures)]
    assert set(LEDGER_FIELDS) == set(names) - {"evidence", "rendered", "object_to_camera_matrix"}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"candidate_index0": "1"}, "out of order"),
        ({"agreement": "5"}, "do not partition"),
        ({"valid_returns": "10"}, "do not partition"),
        ({"missing": ""}, "missing for"),
        ({"eligible": "False"}, "contradict"),
        ({"off_image": "True"}, "contradict"),
        ({"cache_status": "off_image"}, "contradict"),
        ({"fitting_eligible": ""}, "undefined flag"),
        ({"valid_transform": "False"}, "carries evidence"),
        ({"label_10pct": "True"}, "unexpected fields"),
    ],
)
def test_contradictory_ledger_rows_are_refused(changes, message) -> None:
    view = synthetic_views(PLAN)[-1]
    check_ledger_row(_row(), view, 0)
    with pytest.raises(IntegrityError, match=message):
        check_ledger_row(_row(**changes), view, 0)


def test_joined_tensors_cannot_be_written(case) -> None:
    tensors = case.derive().tensors
    value = tensors[next(iter(tensors))]
    assert isinstance(value, np.ndarray) and not value.flags.writeable

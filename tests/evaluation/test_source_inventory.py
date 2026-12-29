"""Missing material must be noticed even when every later output agrees that it never existed."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, TRANSFER
from pose_verification.evaluation import feature_worker, renderer_rehearsal
from pose_verification.evaluation.prepared_ledger import PreparedLedger, read_prepared_ledger
from pose_verification.evaluation.reserved_features import (
    prepare_reserved_features,
    prepared_inputs,
)
from pose_verification.evaluation.source_inventory import require_source_inventory
from pose_verification.geometry.transforms import CAMERA_POLICY_GRAM, check_camera_transform
from pose_verification.protocol.input_verification import VerifiedInputs

from feature_fixtures import recorded_opens
from transfer_run_fixtures import WORKSPACE, TransferCase, build_transfer_case
from verified_input_fixtures import TRANSFER_PLAN, expected_counts

EMPTY = "din_connector|4|Ensenso|PPF|10"
FILLED = "d_sub_connector|5|Ensenso|PPF|11"


@pytest.fixture(scope="module")
def case(tmp_path_factory) -> TransferCase:
    with pytest.MonkeyPatch.context() as patch:
        yield build_transfer_case(tmp_path_factory.mktemp("inventory").resolve(), patch)


def _without_first_proposal(scene):
    """Drop one valid proposal and number the others again, so the ledger stays contiguous."""

    first, *others = scene.predictions_world
    assert first.check.valid
    kept = [replace(item, index0=index) for index, item in enumerate(others)]
    return replace(scene, predictions_world=kept)


def _with_refused_camera(scene):
    pose = np.diag([-1.0, 1.0, 1.0, 1.0])
    check = check_camera_transform(pose, CAMERA_POLICY_GRAM)
    assert scene.camera_check.valid and not check.valid
    return replace(scene, camera_pose_world=pose, camera_check=check)


@pytest.mark.parametrize(
    "view_key, change, message",
    [
        (FILLED, _without_first_proposal, "other proposals than its source"),
        (FILLED, _with_refused_camera, "camera does not justify"),
        (EMPTY, _with_refused_camera, "camera does not justify"),
    ],
    ids=["valid proposal", "filled view", "empty view"],
)
def test_consistent_deficit_supports_no_gate(case, tmp_path, monkeypatch, view_key, change, message) -> None:
    """The real pipeline runs on altered reads, so all hashes, counts and samples agree."""

    for module in (feature_worker, renderer_rehearsal):
        read = module.load_view_inference

        def altered(root, view, _read=read, **options):
            scene = _read(root, view, **options)
            return change(scene) if view.view_key == view_key else scene

        monkeypatch.setattr(module, "load_view_inference", altered)
    features = tmp_path / "features"
    result = prepare_reserved_features(
        **case.common, output_dir=features, workspace=WORKSPACE, expected_counts=expected_counts()
    )
    monkeypatch.undo()
    assert result["status"] == "complete"
    before, after = (
        json.loads((folder / "cohort/cohort_manifest.json").read_text(encoding="utf-8"))
        for folder in (case.features, features)
    )
    # The category really has an exclusion, and the deficit is in every published count.
    assert any(key.startswith(view_key.split("|")[0]) for key in after["excluded_view_keys"])
    assert (after["n_candidates"], after["n_admitted_views"]) != (
        before["n_candidates"], before["n_admitted_views"]
    )
    if change is _without_first_proposal:
        sampled = json.loads((case.features / "renderer_parity.json").read_text(encoding="utf-8"))
        assert f"{view_key}|0" not in sampled["selection"]["candidate_keys"]
        assert after["n_fitting_keys"] == before["n_fitting_keys"] - 1
    with pytest.raises(ValueError, match=message):
        case.derive(features_dir=features)


@pytest.fixture(scope="module")
def ledgers(case) -> tuple[PreparedLedger, PreparedLedger]:
    receipt, renderer = case.common["evidence"].inputs, case.common["selection"].identity
    return tuple(
        read_prepared_ledger(folder, receipt.inventory(plan_categories), renderer, plan)
        for folder, plan_categories, plan in (
            (case.development, DEVELOPMENT_PLAN.categories, DEVELOPMENT_PLAN),
            (case.features, TRANSFER_PLAN.reserved, TRANSFER_PLAN),
        )
    )


def _check(case: TransferCase, ledgers) -> dict[str, dict[str, int]]:
    preparation = json.loads((case.features / "feature_preparation.json").read_text(encoding="utf-8"))
    inputs = VerifiedInputs(
        prepared_inputs(case.common["evidence"].inputs, case.features, preparation), scope=TRANSFER
    )
    return require_source_inventory(case.common["root"], TRANSFER_PLAN, ledgers, inputs)


def test_listed_counts_include_excluded_views_and_open_no_annotation(case, ledgers) -> None:
    with recorded_opens() as opened:
        counts = _check(case, ledgers)
    assert counts == expected_counts()
    used = [Path(path).name for path in opened if str(case.common["root"]) in path]
    assert used and not [name for name in used if "GT_" in name or name.endswith((".png", ".stl"))]
    assert not [path for path in opened if str(case.labels) in path]
    # The seven proposals of an excluded view are listed and never admitted.
    for ledger, name in zip(ledgers, ("tube_fitting", "d_sub_connector"), strict=True):
        found = ledger.census(name)
        assert found["excluded_views"] == 1 and counts[name]["proposals"] == found["proposals"] + 7


def _drop_view(ledger: PreparedLedger, key: str) -> PreparedLedger:
    return replace(
        ledger,
        views=tuple(view for view in ledger.views if view.view_key != key),
        rows=tuple(row for row in ledger.rows if row["view_key"] != key),
    )


def _drop_last_row(ledger: PreparedLedger, key: str) -> PreparedLedger:
    last = [row for row in ledger.rows if row["view_key"] == key][-1]
    return replace(ledger, rows=tuple(row for row in ledger.rows if row is not last))


def _edit_rows(**changes):
    def change(ledger: PreparedLedger, key: str) -> PreparedLedger:
        rows = tuple({**row, **changes} if row["view_key"] == key else row for row in ledger.rows)
        return replace(ledger, rows=rows)

    return change


def _exclude(ledger: PreparedLedger, key: str) -> PreparedLedger:
    return replace(_drop_view(ledger, key), excluded=(*ledger.excluded, key))


@pytest.mark.parametrize(
    "change, message",
    [
        (_drop_view, "do not cover the verified inventory"),
        (_drop_last_row, "other proposals than its source"),
        (_exclude, "camera does not justify"),
        (_edit_rows(valid_transform="False"), "other proposals than its source"),
        (_edit_rows(transform_reasons="invented"), "other proposals than its source"),
        (_edit_rows(candidate_index0="0"), "other proposals than its source"),
    ],
)
@pytest.mark.parametrize("position, category", [(0, "tube_fitting"), (1, "d_sub_connector")])
def test_every_category_is_compared_with_its_sources(case, ledgers, position, category, change, message) -> None:
    changed = list(ledgers)
    changed[position] = change(ledgers[position], f"{category}|5|Ensenso|PPF|10")
    with pytest.raises(ValueError, match=message):
        _check(case, changed)


@pytest.mark.parametrize("position, category", [(0, "tube_fitting"), (1, "d_sub_connector")])
def test_proposals_of_an_excluded_view_cannot_be_admitted(case, ledgers, position, category) -> None:
    ledger, key = ledgers[position], f"{category}|2|Ensenso|PPF|11"
    assert key in ledger.excluded
    view = next(
        item
        for item in case.common["evidence"].inputs.inventory((category,))
        if item.view_key == key
    )
    changed = list(ledgers)
    changed[position] = replace(ledger, excluded=(), views=(*ledger.views, view))
    with pytest.raises(ValueError, match="camera does not justify"):
        _check(case, changed)

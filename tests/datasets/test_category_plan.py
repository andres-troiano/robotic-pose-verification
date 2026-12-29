from __future__ import annotations

from pathlib import Path

import pytest

from pose_verification.datasets.category_plan import (
    DEVELOPMENT_CATEGORIES,
    DEVELOPMENT_PLAN,
    RESERVED_CATEGORIES,
    SYNTHETIC_TRANSFER,
    CategoryPlan,
    ScopeError,
    category_plan,
)
from pose_verification.datasets.inference_view import (
    inference_paths,
    listed_feature_inventory,
    load_view_inference,
)
from pose_verification.datasets.robi_inventory import ViewSpec
from pose_verification.datasets.robi_layout import baseline_folder, layout_view_paths
from pose_verification.protocol.specification import ALL_CATEGORIES, packaged_specification

from feature_fixtures import recorded_opens

SEVEN = category_plan(SYNTHETIC_TRANSFER)


def test_seven_category_plan_uses_the_frozen_identifiers_and_fold_order() -> None:
    folds = [item["target"] for item in packaged_specification()["folds"]["plan"]]
    assert set(SEVEN.categories) == set(ALL_CATEGORIES)
    assert SEVEN.categories == (*DEVELOPMENT_CATEGORIES, *RESERVED_CATEGORIES)
    assert list(SEVEN.reserved) == folds
    assert len(SEVEN.reserved_scenes) == 45


def test_naming_the_transfer_scope_opens_nothing(tmp_path) -> None:
    plan = category_plan("transfer")
    assert plan.categories == SEVEN.categories and plan.reserved == SEVEN.reserved
    view = ViewSpec("gear", 1, "Ensenso", "PPF", 10)
    with recorded_opens() as opened:
        with pytest.raises(ScopeError, match="rejected before scene access"):
            listed_feature_inventory(tmp_path, scope="transfer")
        with pytest.raises(ScopeError):
            load_view_inference(tmp_path, view, plan=plan)
    assert opened == []


@pytest.mark.parametrize("scope", ["", "measured", "reserved", "Development", "synthetic-transfer"])
def test_unknown_scopes_are_refused(scope) -> None:
    with pytest.raises(ScopeError, match="unsupported reconstruction scope"):
        category_plan(scope)


@pytest.mark.parametrize(
    "scope, categories",
    [
        ("development", ("tube_fitting",)),
        ("development", ("tube_fitting", "zigzag", "gear")),
        ("synthetic", SEVEN.categories),
        (SYNTHETIC_TRANSFER, SEVEN.categories[:-1]),
        (SYNTHETIC_TRANSFER, RESERVED_CATEGORIES),
        (SYNTHETIC_TRANSFER, tuple(reversed(SEVEN.categories))),
        ("transfer", SEVEN.categories[2:]),
        ("transfer", DEVELOPMENT_CATEGORIES),
        ("transfer", tuple(reversed(SEVEN.categories))),
    ],
)
def test_mixed_incomplete_or_reordered_plans_cannot_be_built(scope, categories) -> None:
    with pytest.raises(ScopeError, match="requires exactly these categories in order"):
        CategoryPlan(scope, categories)


@pytest.mark.parametrize("category", RESERVED_CATEGORIES)
def test_reserved_category_as_development_opens_nothing(tmp_path, category) -> None:
    view = ViewSpec(category, 1, "Ensenso", "PPF", 10)
    with recorded_opens() as opened:
        for call in (inference_paths, load_view_inference):
            with pytest.raises(ScopeError, match="reserved category"):
                call(tmp_path, view)
        with pytest.raises(ScopeError, match="reserved category"):
            DEVELOPMENT_PLAN.parse_view_key(view.view_key)
    assert opened == []


def test_unknown_scope_opens_no_inventory(tmp_path) -> None:
    for scope in ("transfer", "other"):
        with recorded_opens() as opened, pytest.raises(ScopeError):
            listed_feature_inventory(tmp_path, scope=scope)
        assert opened == []


@pytest.mark.parametrize("key", ["gear|10|Ensenso|PPF|1", "gear|1|Other|PPF|1", "gear|01|Ensenso|PPF|1"])
def test_unplanned_reserved_view_keys_are_refused(key) -> None:
    with pytest.raises(ValueError, match="not a planned view key"):
        SEVEN.parse_view_key(key)


def test_archive_and_folder_spellings_stay_distinct() -> None:
    folders = {
        category: layout_view_paths(Path("r"), ViewSpec(category, 1, "Ensenso", "PPF", 2)).view_list
        for category in ("din_connector", "d_sub_connector")
    }
    assert folders["din_connector"].parts[1] == "DIN_connector"
    assert folders["d_sub_connector"].parts[1] == "DSub_connector"
    assert baseline_folder("din_connector") == "DIN_Connector"
    assert baseline_folder("d_sub_connector") == "DSub_connector"


def test_scope_record_keeps_two_category_formats_and_refuses_another_scope() -> None:
    assert DEVELOPMENT_PLAN.record == category_plan("synthetic").record == {}
    assert SEVEN.record == {"scope": SYNTHETIC_TRANSFER}
    with pytest.raises(ScopeError, match="stored output has scope"):
        DEVELOPMENT_PLAN.require_record(SEVEN.record)
    with pytest.raises(ScopeError, match="stored output has scope"):
        SEVEN.require_record({})

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pose_verification.datasets.robi_inventory import development_view_inventory, parse_view_key
from pose_verification.evaluation.label_store import LABEL_FIELDS, compare_label_rows
from pose_verification.evaluation.reconcile_features import (
    compare_feature_ledger,
    compare_signed_caches,
    key_coverage,
    reconcile_census,
)
from pose_verification.models.spatial_cache import CACHE_SCHEMA, cache_paths

VIEW = "zigzag|1|Ensenso|PPF|10"


def _row(index: int, *, valid: bool = True, **changes: str) -> dict[str, str]:
    return {
        **dict.fromkeys(LABEL_FIELDS, "False"),
        "candidate_key": f"{VIEW}|{index}",
        "valid_transform": str(valid),
        "diagnostic_label": str(not valid),
        "max_displacement_no_sym_mm": "70.5",
        "max_displacement_sym_mm": "64.25",
        **changes,
    }


ROWS = [_row(0), _row(1, valid=False), _row(2)]


def test_complete_labels_match_and_keep_diagnostic_distances() -> None:
    result = compare_label_rows(ROWS, ROWS)
    assert result["exact"] is True
    assert result["n_invalid_fresh"] == result["n_invalid_historical"] == 1
    moved = [ROWS[0], {**ROWS[1], "max_displacement_sym_mm": "64.5"}, ROWS[2]]
    assert compare_label_rows(moved, ROWS)["exact"] is False


@pytest.mark.parametrize(
    ("fresh", "historical", "field"),
    [
        (ROWS[:2], ROWS, "n_missing"),
        (ROWS, ROWS[:2], "n_extra"),
        (ROWS + ROWS[:1], ROWS, "n_duplicate_actual"),
        (ROWS, ROWS + ROWS[:1], "n_duplicate_expected"),
    ],
)
@pytest.mark.parametrize("compare", [compare_label_rows, compare_feature_ledger])
def test_incomplete_or_duplicate_keys_fail_even_when_shared_rows_agree(
    compare, fresh, historical, field
) -> None:
    result = compare(fresh, historical)
    assert result["n_mismatches"] == 0
    assert result["keys"][field] == 1
    assert result["exact"] is False


def test_matching_duplicates_and_changed_order_fail() -> None:
    doubled = ROWS + ROWS[:1]
    assert compare_label_rows(doubled, doubled)["exact"] is False
    assert compare_label_rows(ROWS[::-1], ROWS)["exact"] is False
    assert key_coverage(["a", "b"], ["b", "a"])["order_match"] is False


def test_agreeing_rows_with_a_contradictory_diagnostic_flag_fail() -> None:
    wrong = [_row(0, diagnostic_label="True")]
    result = compare_label_rows(wrong, wrong)
    assert result["n_mismatches"] == 0 and result["n_diagnostic_flag_errors"] == 2
    assert result["exact"] is False


def _cache(folder: Path, keys: list[str], offset: float = 0.0) -> Path:
    folder.mkdir()
    paths = cache_paths(folder)
    paths["index"].write_text(json.dumps({"schema": CACHE_SCHEMA, "keys": keys}), encoding="utf-8")
    tensors = np.arange(len(keys) * 4, dtype=np.float32).reshape(len(keys), 4, 1, 1)
    np.save(paths["tensors"], tensors + np.float32(offset))
    return folder


def test_signed_cache_comparison_requires_the_same_keys_and_bytes(tmp_path: Path) -> None:
    full = _cache(tmp_path / "full", ["a", "b"])
    short = _cache(tmp_path / "short", ["a"])
    moved = _cache(tmp_path / "moved", ["a", "b"], offset=0.5)
    assert compare_signed_caches(full, full)["exact"] is True
    for fresh, historical in ((short, full), (full, short)):
        result = compare_signed_caches(fresh, historical)
        assert result["n_mismatches"] == 0 and result["exact"] is False
    assert compare_signed_caches(moved, full)["n_mismatches"] == 2


def _census(inventory, **changes) -> dict[str, object]:
    counts = {
        "admitted_views": 18,
        "excluded_views": 0,
        "empty_lists": 1,
        "source_entries": 40,
        "admitted_entries": 40,
        "invalid_admitted": 0,
        "valid_keys": 40,
    }
    expected = {"scenes": 18, "listed_views": 18, **counts}
    return reconcile_census(inventory=inventory, expected=expected, **{**counts, **changes})


def test_scene_count_uses_category_and_scene_identity() -> None:
    inventory = development_view_inventory()
    result = _census(inventory)
    assert {view.scene for view in inventory} == set(range(1, 10))
    assert result["observed"]["scenes"] == 18
    assert result["matched"] is True


def test_empty_proposal_list_keeps_its_scene_but_changes_the_counts() -> None:
    result = _census(development_view_inventory(), empty_lists=2)
    assert result["observed"]["scenes"] == 18
    assert [item["field"] for item in result["mismatches"]] == ["empty_lists"]


def test_missing_scene_is_observed_even_when_view_counts_agree() -> None:
    inventory = development_view_inventory()
    inventory[-1] = parse_view_key("zigzag|8|Ensenso|PPF|11")
    result = _census(inventory)
    assert result["observed"]["scenes"] == 17 and result["observed"]["listed_views"] == 18
    assert result["missing_scenes"] == [("zigzag", 9)]
    assert result["matched"] is False


def test_substituted_scene_fails_with_the_expected_scene_count() -> None:
    inventory = development_view_inventory()
    inventory[-1] = parse_view_key("zigzag|10|Ensenso|PPF|10")
    result = _census(inventory)
    assert result["mismatches"] == []
    assert result["missing_scenes"] == [("zigzag", 9)]
    assert result["unexpected_scenes"] == [("zigzag", 10)]
    assert result["matched"] is False

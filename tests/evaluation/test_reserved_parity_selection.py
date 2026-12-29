"""Selection over all 45 planned reserved scenes, without rendering."""

from __future__ import annotations

import pytest

from pose_verification.evaluation.renderer_parity import (
    REQUIRED_CHECKS,
    planned_target_scenes,
    select_parity_sample,
    summarize_parity,
)
from pose_verification.protocol.specification import packaged_specification

from seven_category_fixtures import PLAN

SCENES = PLAN.reserved_scenes
# Valid proposals per scene, repeated over the plan. Small counts exercise repeated positions.
COUNTS = (1, 2, 3, 4, 7, 10)


def _inventory(skip=(), empty=(), unlisted=()):
    views, proposals, expected = [], [], []
    for position, (category, scene) in enumerate(SCENES):
        if (category, scene) in unlisted:
            continue
        valid = []
        total = 0 if (category, scene) in empty else COUNTS[position % len(COUNTS)]
        # View numbers fall, so listed order and numeric order differ in every scene.
        for number, share in ((90, total // 2), (7, total - total // 2)):
            key = f"{category}|{scene}|Ensenso|PPF|{number}"
            admitted = (category, scene) not in skip
            # An invalid proposal comes first in each view and is never a position.
            count = share + 1 if admitted else None
            views.append(
                {
                    "view_key": key,
                    "view_status": "admitted" if admitted else "excluded",
                    "n_proposals": count,
                }
            )
            for index in range(count or 0):
                proposals.append(
                    {
                        "candidate_key": f"{key}|{index}",
                        "view_key": key,
                        "candidate_index0": index,
                        "valid_transform": index > 0,
                        "transform_reasons": [] if index else ["improper"],
                    }
                )
                valid += [f"{key}|{index}"] if index else []
        if valid:
            chosen = (0, (len(valid) - 1) // 2, len(valid) - 1)
            expected += list(dict.fromkeys(valid[place] for place in chosen))
    return views, proposals, expected


def _comparison(key: str) -> dict:
    return {
        "candidate_key": key,
        "matched": True,
        "checks": dict.fromkeys(REQUIRED_CHECKS, True),
        "tensor_defined": True,
        "first_divergence": None,
    }


def test_plan_and_specification_name_the_same_45_scenes() -> None:
    assert SCENES == planned_target_scenes(packaged_specification()) and len(SCENES) == 45


def test_first_lower_middle_and_last_are_taken_in_listed_order() -> None:
    views, proposals, expected = _inventory()
    sample = select_parity_sample(views, proposals, planned_scenes=SCENES)
    assert sample["candidate_keys"] == expected
    assert len(expected) == len(set(expected)) <= 135
    assert [(item["category"], item["scene"]) for item in sample["scenes"]] == SCENES
    sizes = [len(item["candidate_keys"]) for item in sample["scenes"]]
    assert sizes == [min(COUNTS[place % len(COUNTS)], 3) for place in range(45)]
    # Proposal rows may arrive in any order; the listed views may not.
    shuffled = select_parity_sample(views, proposals[::-1], planned_scenes=SCENES)
    assert shuffled == sample
    reordered = select_parity_sample(views[::-1], proposals, planned_scenes=SCENES)
    assert reordered["candidate_keys"] != sample["candidate_keys"]


def test_three_distinct_positions_everywhere_reach_the_limit(monkeypatch) -> None:
    monkeypatch.setattr("test_reserved_parity_selection.COUNTS", (5,))
    views, proposals, expected = _inventory()
    sample = select_parity_sample(views, proposals, planned_scenes=SCENES)
    assert len(sample["candidate_keys"]) == len(expected) == 135
    limit = packaged_specification()["execution"]["integrity_checks"]["exception"]["max_checks"]
    assert limit == 135


def test_empty_scene_is_recorded_and_an_empty_category_blocks() -> None:
    views, proposals, expected = _inventory(empty={("gear", 4)})
    sample = select_parity_sample(views, proposals, planned_scenes=SCENES)
    assert sample["empty_scenes"] == ["gear|4"] and sample["candidate_keys"] == expected
    assert sample["blocked_categories"] == []
    views, proposals, _ = _inventory(empty={("gear", scene) for scene in range(1, 10)})
    sample = select_parity_sample(views, proposals, planned_scenes=SCENES)
    result = summarize_parity(sample, [_comparison(key) for key in sample["candidate_keys"]])
    assert sample["blocked_categories"] == ["gear"] and result["passed"] is False


def test_missing_or_fully_excluded_scenes_stop_the_run() -> None:
    views, proposals, _ = _inventory(unlisted={("eye_bolt", 9)})
    with pytest.raises(ValueError, match="missing from the inventory: eye_bolt|9"):
        select_parity_sample(views, proposals, planned_scenes=SCENES)
    views, proposals, _ = _inventory(skip={("eye_bolt", 9)})
    with pytest.raises(ValueError, match="no admitted view: eye_bolt|9"):
        select_parity_sample(views, proposals, planned_scenes=SCENES)


def test_only_complete_equality_passes() -> None:
    views, proposals, expected = _inventory()
    sample = select_parity_sample(views, proposals, planned_scenes=SCENES)
    complete = [_comparison(key) for key in expected]
    assert summarize_parity(sample, complete)["passed"] is True
    assert summarize_parity(sample, complete[:-1])["passed"] is False
    assert summarize_parity(sample, complete[::-1])["passed"] is False
    unchecked = [*complete[:-1], {**complete[-1], "checks": {"depth": True}}]
    assert summarize_parity(sample, unchecked)["passed"] is False
    differing = [*complete[:-1], {**complete[-1], "matched": False}]
    assert summarize_parity(sample, differing)["passed"] is False

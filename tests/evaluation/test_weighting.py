from pose_verification.evaluation.weighting import (
    hierarchical_candidate_mean,
    hierarchical_view_mean,
)


def test_hierarchical_view_mean_weights_scenes_and_categories_equally() -> None:
    values = {
        "tube_fitting|1|a": 1.0,
        "tube_fitting|1|b": 0.0,
        "tube_fitting|2|a": 1.0,
        "zigzag|1|a": 0.0,
    }
    category = {
        "tube_fitting|1|a": "tube_fitting",
        "tube_fitting|1|b": "tube_fitting",
        "tube_fitting|2|a": "tube_fitting",
        "zigzag|1|a": "zigzag",
    }
    scene = {
        "tube_fitting|1|a": 1,
        "tube_fitting|1|b": 1,
        "tube_fitting|2|a": 2,
        "zigzag|1|a": 1,
    }
    summary = hierarchical_view_mean(values, category, scene)
    assert summary["by_scene"]["tube_fitting"]["1"] == 0.5
    assert summary["by_category"]["tube_fitting"] == 0.75
    assert summary["by_category"]["zigzag"] == 0.0
    assert summary["overall"] == 0.375


def test_candidate_mean_weights_valid_proposals_within_view() -> None:
    values = [
        ("v1", 1.0),
        ("v1", 0.0),
        ("v2", 1.0),
    ]
    category = {"v1": "tube_fitting", "v2": "tube_fitting", "empty": "tube_fitting"}
    scene = {"v1": 1, "v2": 1, "empty": 1}
    summary = hierarchical_candidate_mean(values, category, scene)
    assert summary["overall"] == 0.75
    assert summary["views_without_valid_proposals"] == ["empty"]

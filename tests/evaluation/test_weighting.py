from pose_verification.evaluation.weighting import (
    hierarchical_candidate_mean,
    hierarchical_candidate_weights,
    hierarchical_view_mean,
    hierarchical_view_weights,
    rescale_weights_to_mean_one,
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


def test_hierarchical_weights_handle_unequal_group_sizes() -> None:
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
    view_weights = hierarchical_view_weights(list(category), category, scene)
    assert abs(sum(view_weights.values()) - 1.0) < 1e-12
    assert view_weights["tube_fitting|1|a"] == 0.125
    assert view_weights["tube_fitting|2|a"] == 0.25
    assert view_weights["zigzag|1|a"] == 0.5
    candidate_weights = hierarchical_candidate_weights(
        [
            ("c1", "tube_fitting|1|a"),
            ("c2", "tube_fitting|1|a"),
            ("c3", "tube_fitting|2|a"),
        ],
        category,
        scene,
    )
    assert candidate_weights["c1"] == candidate_weights["c2"]
    assert abs(candidate_weights["c1"] + candidate_weights["c2"] - 0.5) < 1e-12
    assert abs(candidate_weights["c3"] - 0.5) < 1e-12
    scaled = rescale_weights_to_mean_one(candidate_weights)
    assert abs(sum(scaled.values()) / len(scaled) - 1.0) < 1e-12

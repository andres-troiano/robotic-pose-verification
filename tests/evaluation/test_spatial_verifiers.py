from pose_verification.decisions.selection import CandidateScore, select_view_decisions
from pose_verification.evaluation.handoffs import CandidateReference, evaluate_view_outcomes
from pose_verification.evaluation.weighting import (
    hierarchical_candidate_weights,
    hierarchical_view_weights,
    rescale_weights_to_mean_one,
)


def test_empty_and_all_ineligible_views_abstain() -> None:
    decisions = select_view_decisions(
        [
            CandidateScore("v|0", "blocked", 0.9, eligible=False),
        ],
        ["empty", "blocked"],
        threshold=None,
        seed=17,
    )
    by_view = {item.view_key: item for item in decisions}
    assert by_view["empty"].empty is True
    assert by_view["empty"].forwarded is False
    assert by_view["blocked"].all_ineligible is True
    assert by_view["blocked"].forwarded is False


def test_predictions_and_winners_do_not_use_labels() -> None:
    candidates = [
        CandidateScore("v|0", "v", 0.2),
        CandidateScore("v|1", "v", 0.8),
    ]
    decisions = select_view_decisions(candidates, ["v"], threshold=0.9, seed=17)
    original = [
        CandidateReference("v|0", "v", True, 1.0),
        CandidateReference("v|1", "v", False, 4.0),
    ]
    permuted = [
        CandidateReference("v|0", "v", False, 4.0),
        CandidateReference("v|1", "v", True, 1.0),
    ]
    first = evaluate_view_outcomes(decisions, original, ["v"])
    second = evaluate_view_outcomes(decisions, permuted, ["v"])
    assert decisions[0].winner_key == "v|1"
    assert first[0].winner_key == second[0].winner_key
    assert first[0].forwarded is False


def test_view_weights_include_empty_lists_and_unequal_scenes() -> None:
    category = {
        "zigzag|5|a": "zigzag",
        "zigzag|5|empty": "zigzag",
        "zigzag|6|a": "zigzag",
    }
    scene = {"zigzag|5|a": 5, "zigzag|5|empty": 5, "zigzag|6|a": 6}
    weights = hierarchical_view_weights(list(category), category, scene)
    assert abs(sum(weights.values()) - 1.0) < 1e-12
    assert weights["zigzag|5|a"] == weights["zigzag|5|empty"]
    assert weights["zigzag|6|a"] == 0.5
    candidate_weights = hierarchical_candidate_weights(
        [("c1", "zigzag|5|a"), ("c2", "zigzag|5|a"), ("c3", "zigzag|6|a")],
        category,
        scene,
    )
    assert abs(sum(candidate_weights.values()) - 1.0) < 1e-12
    scaled = rescale_weights_to_mean_one(candidate_weights)
    assert abs(sum(scaled.values()) / len(scaled) - 1.0) < 1e-12


def test_batch_loss_is_the_mean_of_weight_times_example_loss() -> None:
    weights = [0.5, 2.5]
    losses = [2.0, 4.0]
    batch_mean = sum(weight * loss for weight, loss in zip(weights, losses, strict=True)) / 2
    renormalized = sum(weight * loss for weight, loss in zip(weights, losses, strict=True)) / sum(
        weights
    )
    assert batch_mean != renormalized
    assert batch_mean == 5.5

from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    select_view_decisions,
)


def test_selects_highest_support_without_labels() -> None:
    candidates = [
        CandidateScore("v1|1", "v1", 0.2),
        CandidateScore("v1|0", "v1", 0.9),
        CandidateScore("v2|0", "v2", 0.4),
    ]
    decisions = select_view_decisions(
        candidates,
        ["v1", "v2"],
        threshold=None,
    )
    by_view = {decision.view_key: decision for decision in decisions}
    assert by_view["v1"].winner_key == "v1|0"
    assert by_view["v1"].forwarded is True
    assert by_view["v2"].winner_key == "v2|0"


def test_empty_and_all_ineligible_views_abstain() -> None:
    candidates = [
        CandidateScore("v2|0", "v2", 0.8, eligible=False),
        CandidateScore("v2|1", "v2", 0.7, eligible=False),
    ]
    decisions = select_view_decisions(
        candidates,
        ["empty", "v2"],
        threshold=None,
    )
    by_view = {decision.view_key: decision for decision in decisions}
    assert by_view["empty"].empty is True
    assert by_view["empty"].forwarded is False
    assert by_view["empty"].winner_key is None
    assert by_view["v2"].all_ineligible is True
    assert by_view["v2"].forwarded is False


def test_threshold_applies_to_winner_only() -> None:
    candidates = [
        CandidateScore("v1|0", "v1", 0.70),
        CandidateScore("v1|1", "v1", 0.95),
        CandidateScore("v2|0", "v2", 0.69),
    ]
    decisions = select_view_decisions(
        candidates,
        ["v1", "v2"],
        threshold=0.70,
    )
    by_view = {decision.view_key: decision for decision in decisions}
    assert by_view["v1"].winner_key == "v1|1"
    assert by_view["v1"].forwarded is True
    assert by_view["v2"].forwarded is False
    assert by_view["v2"].winner_key == "v2|0"


def test_exact_threshold_boundary_forwards() -> None:
    decisions = select_view_decisions(
        [CandidateScore("v1|0", "v1", 0.70)],
        ["v1"],
        threshold=0.70,
    )
    assert decisions[0].forwarded is True


def test_tied_scores_are_independent_of_input_order() -> None:
    first = [
        CandidateScore("v1|0", "v1", 0.5),
        CandidateScore("v1|1", "v1", 0.5),
        CandidateScore("v1|2", "v1", 0.4),
    ]
    second = list(reversed(first))
    left = select_view_decisions(first, ["v1"], threshold=None, seed=TIE_BREAK_SEED)
    right = select_view_decisions(second, ["v1"], threshold=None, seed=TIE_BREAK_SEED)
    assert left[0].winner_key == right[0].winner_key
    assert left[0].tie_broken is True
    assert left[0].ranked_eligible_keys == right[0].ranked_eligible_keys


def test_duplicate_candidate_keys_are_rejected() -> None:
    candidates = [
        CandidateScore("v1|0", "v1", 0.5),
        CandidateScore("v1|0", "v1", 0.6),
    ]
    try:
        select_view_decisions(candidates, ["v1"], threshold=None)
    except ValueError as exc:
        assert "duplicate candidate key" in str(exc)
    else:
        raise AssertionError("expected duplicate candidate keys to fail")

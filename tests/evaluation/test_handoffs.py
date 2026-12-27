from pose_verification.decisions.selection import CandidateScore, select_view_decisions
from pose_verification.evaluation.handoffs import (
    ABSTENTION_WITHOUT_VALID_OPTION,
    AVOIDABLE_ABSTENTION,
    CORRECT_HANDOFF,
    INCORRECT_HANDOFF_NO_VALID_OPTION,
    INCORRECT_HANDOFF_VALID_ALTERNATIVE,
    CandidateReference,
    evaluate_view_outcomes,
    operational_references,
    summarize_outcomes,
)


def _decide(candidates, inventory, threshold=None):
    return select_view_decisions(candidates, inventory, threshold=threshold)


def test_wrong_winner_with_valid_alternative() -> None:
    inventory = ["v1"]
    candidates = [
        CandidateScore("v1|0", "v1", 0.9),
        CandidateScore("v1|1", "v1", 0.8),
    ]
    decisions = _decide(candidates, inventory)
    references = [
        CandidateReference("v1|0", "v1", False, 4.0),
        CandidateReference("v1|1", "v1", True, 1.0),
    ]
    outcomes = evaluate_view_outcomes(decisions, references, inventory)
    assert outcomes[0].outcome == INCORRECT_HANDOFF_VALID_ALTERNATIVE
    assert outcomes[0].first_valid_rank == 2
    assert outcomes[0].available is True


def test_wrong_winner_without_valid_option() -> None:
    inventory = ["v1"]
    decisions = _decide([CandidateScore("v1|0", "v1", 0.9)], inventory)
    references = [CandidateReference("v1|0", "v1", False, 9.0)]
    outcomes = evaluate_view_outcomes(decisions, references, inventory)
    assert outcomes[0].outcome == INCORRECT_HANDOFF_NO_VALID_OPTION
    assert outcomes[0].available is False


def test_both_abstention_cases_and_empty_view() -> None:
    inventory = ["available", "none", "empty"]
    candidates = [
        CandidateScore("available|0", "available", 0.4),
        CandidateScore("none|0", "none", 0.3),
    ]
    decisions = _decide(candidates, inventory, threshold=0.70)
    references = [
        CandidateReference("available|0", "available", True, 1.0),
        CandidateReference("none|0", "none", False, 8.0),
    ]
    outcomes = {
        outcome.view_key: outcome
        for outcome in evaluate_view_outcomes(decisions, references, inventory)
    }
    assert outcomes["available"].outcome == AVOIDABLE_ABSTENTION
    assert outcomes["none"].outcome == ABSTENTION_WITHOUT_VALID_OPTION
    assert outcomes["empty"].outcome == ABSTENTION_WITHOUT_VALID_OPTION
    assert outcomes["empty"].empty is True


def test_changing_labels_cannot_change_a_decision() -> None:
    inventory = ["v1"]
    candidates = [
        CandidateScore("v1|0", "v1", 0.9),
        CandidateScore("v1|1", "v1", 0.2),
    ]
    decisions = _decide(candidates, inventory)
    original = [
        CandidateReference("v1|0", "v1", False, 5.0),
        CandidateReference("v1|1", "v1", True, 1.0),
    ]
    flipped = [
        CandidateReference("v1|0", "v1", True, 1.0),
        CandidateReference("v1|1", "v1", False, 5.0),
    ]
    first = evaluate_view_outcomes(decisions, original, inventory)
    second = evaluate_view_outcomes(decisions, flipped, inventory)
    assert decisions[0].winner_key == "v1|0"
    assert first[0].winner_key == second[0].winner_key == "v1|0"
    assert first[0].forwarded is second[0].forwarded is True
    assert first[0].outcome == INCORRECT_HANDOFF_VALID_ALTERNATIVE
    assert second[0].outcome == CORRECT_HANDOFF


def test_four_primary_counts_partition_inventory_and_zero_coverage() -> None:
    inventory = ["correct", "wrong", "abstain", "empty"]
    candidates = [
        CandidateScore("correct|0", "correct", 0.9),
        CandidateScore("wrong|0", "wrong", 0.8),
        CandidateScore("abstain|0", "abstain", 0.2),
    ]
    decisions = _decide(candidates, inventory, threshold=0.70)
    references = [
        CandidateReference("correct|0", "correct", True, 1.0),
        CandidateReference("wrong|0", "wrong", False, 6.0),
        CandidateReference("abstain|0", "abstain", True, 1.0),
    ]
    outcomes = evaluate_view_outcomes(decisions, references, inventory)
    summary = summarize_outcomes(outcomes)
    assert summary.correct_handoffs == 1
    assert summary.incorrect_handoff_no_valid_option == 1
    assert summary.avoidable_abstentions == 1
    assert summary.abstentions_without_valid_option == 1
    assert summary.partitioned_total() == len(inventory)
    assert summary.coverage == 0.5
    assert summary.selective_risk == 0.5

    silent = _decide(candidates, inventory, threshold=0.99)
    silent_outcomes = evaluate_view_outcomes(silent, references, inventory)
    silent_summary = summarize_outcomes(silent_outcomes)
    assert silent_summary.handoffs == 0
    assert silent_summary.coverage == 0.0
    assert silent_summary.selective_risk is None
    assert silent_summary.partitioned_total() == len(inventory)


def test_invalid_reference_positive_row_is_excluded_from_availability() -> None:
    inventory = ["v1"]
    candidates = [
        CandidateScore("v1|0", "v1", 0.4, eligible=True),
        CandidateScore("v1|1", "v1", 0.0, eligible=False),
    ]
    decisions = _decide(candidates, inventory)
    references = [
        CandidateReference("v1|0", "v1", False, 6.0),
        CandidateReference("v1|1", "v1", True, 1.0),
    ]
    leaked = evaluate_view_outcomes(decisions, references, inventory)
    assert leaked[0].available is True
    operational = operational_references(references, {"v1|0"})
    outcomes = evaluate_view_outcomes(decisions, operational, inventory)
    assert outcomes[0].available is False
    assert outcomes[0].outcome == INCORRECT_HANDOFF_NO_VALID_OPTION
    assert outcomes[0].eligible_available is False


def test_valid_off_image_proposal_remains_in_availability_oracle() -> None:
    inventory = ["v1"]
    candidates = [
        CandidateScore("v1|0", "v1", 0.4, eligible=True),
        CandidateScore("v1|1", "v1", 0.0, eligible=False),
    ]
    decisions = _decide(candidates, inventory)
    references = [
        CandidateReference("v1|0", "v1", False, 6.0),
        CandidateReference("v1|1", "v1", True, 1.0),
    ]
    operational = operational_references(references, {"v1|0", "v1|1"})
    outcomes = evaluate_view_outcomes(decisions, operational, inventory)
    assert outcomes[0].available is True
    assert outcomes[0].eligible_available is False
    assert outcomes[0].outcome == INCORRECT_HANDOFF_VALID_ALTERNATIVE
    assert outcomes[0].winner_key == "v1|0"

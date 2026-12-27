from pose_verification.decisions.selection import CandidateScore, select_view_decisions
from pose_verification.evaluation.handoffs import CandidateReference, evaluate_view_outcomes


def test_selection_does_not_depend_on_reference_labels() -> None:
    candidates = [
        CandidateScore("v|0", "v", 0.9),
        CandidateScore("v|1", "v", 0.4),
    ]
    decisions = select_view_decisions(candidates, ["v"], threshold=None)
    first = evaluate_view_outcomes(
        decisions,
        [
            CandidateReference("v|0", "v", False, 9.0),
            CandidateReference("v|1", "v", True, 1.0),
        ],
        ["v"],
    )
    second = evaluate_view_outcomes(
        decisions,
        [
            CandidateReference("v|0", "v", True, 1.0),
            CandidateReference("v|1", "v", False, 9.0),
        ],
        ["v"],
    )
    assert decisions[0].winner_key == "v|0"
    assert first[0].winner_key == second[0].winner_key

from pose_verification.decisions.selection import CandidateScore, select_view_decisions
from pose_verification.evaluation.development_baselines import _assert_split_isolation
from pose_verification.evaluation.handoffs import CandidateReference, evaluate_view_outcomes
from pose_verification.models.baselines import fit_isotonic_support


def test_split_isolation_rejects_shared_scenes() -> None:
    views = [
        {"view_key": "tube_fitting|1|Ensenso|PPF|0", "category": "tube_fitting", "scene": "1"},
        {"view_key": "zigzag|1|Ensenso|PPF|0", "category": "zigzag", "scene": "1"},
    ]
    split = {
        "train_view_keys": ["tube_fitting|1|Ensenso|PPF|0"],
        "target_view_keys": ["zigzag|1|Ensenso|PPF|0"],
        "train_candidate_keys": ["tube_fitting|1|Ensenso|PPF|0|0"],
        "target_candidate_keys": ["zigzag|1|Ensenso|PPF|0|0"],
    }
    _assert_split_isolation(split, views)
    leaked = dict(split)
    leaked["target_view_keys"] = ["tube_fitting|1|Ensenso|PPF|0"]
    try:
        _assert_split_isolation(leaked, views)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("expected overlapping views to fail")


def test_changing_target_labels_cannot_change_frozen_decisions() -> None:
    fitted = fit_isotonic_support([0.2, 0.8], [0.0, 1.0], [1.0, 1.0])
    scores = [
        CandidateScore("v|0", "v", 0.8),
        CandidateScore("v|1", "v", 0.2),
    ]
    decisions = select_view_decisions(scores, ["v"], threshold=None)
    original = [
        CandidateReference("v|0", "v", False, 4.0),
        CandidateReference("v|1", "v", True, 1.0),
    ]
    flipped = [
        CandidateReference("v|0", "v", True, 1.0),
        CandidateReference("v|1", "v", False, 4.0),
    ]
    first = evaluate_view_outcomes(decisions, original, ["v"])
    second = evaluate_view_outcomes(decisions, flipped, ["v"])
    assert decisions[0].winner_key == "v|0"
    assert first[0].winner_key == second[0].winner_key
    assert fitted.predict([0.8])[0] >= fitted.predict([0.2])[0]


def test_tie_handling_stays_independent_of_labels() -> None:
    candidates = [
        CandidateScore("v|1", "v", 0.4),
        CandidateScore("v|0", "v", 0.4),
    ]
    first = select_view_decisions(candidates, ["v"], threshold=None, seed=17)
    second = select_view_decisions(list(reversed(candidates)), ["v"], threshold=None, seed=17)
    assert first[0].winner_key == second[0].winner_key
    assert first[0].tie_broken is True

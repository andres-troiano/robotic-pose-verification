import pytest

from pose_verification.evaluation.handoffs import (
    CandidateReference,
    evaluate_view_outcomes,
    summarize_outcomes,
)
from pose_verification.evaluation.selective import risk_at_weighted_coverage
from pose_verification.decisions.selection import CandidateScore, select_view_decisions


def test_fractional_ties_apply_only_at_the_coverage_boundary() -> None:
    result = risk_at_weighted_coverage(
        view_keys=["a", "b", "c", "empty"],
        scores={"a": 0.9, "b": 0.5, "c": 0.5, "empty": None},
        incorrect={"a": False, "b": True, "c": False, "empty": False},
        weights={"a": 0.25, "b": 0.25, "c": 0.25, "empty": 0.25},
        target_coverage=0.5,
    )
    assert result["attainable"] is True
    assert result["attained_coverage"] == 0.5
    assert result["risk"] == pytest.approx(0.25)


def test_zero_coverage_leaves_risk_undefined() -> None:
    decisions = select_view_decisions(
        [CandidateScore("v|0", "v", 0.2)],
        ["v", "empty"],
        threshold=0.9,
    )
    outcomes = evaluate_view_outcomes(
        decisions,
        [CandidateReference("v|0", "v", True, 1.0)],
        ["v", "empty"],
    )
    summary = summarize_outcomes(outcomes)
    assert summary.coverage == 0.0
    assert summary.selective_risk is None
    silent = risk_at_weighted_coverage(
        view_keys=["v", "empty"],
        scores={"v": 0.2, "empty": None},
        incorrect={"v": False, "empty": False},
        weights={"v": 0.5, "empty": 0.5},
        target_coverage=0.0,
    )
    assert silent["risk"] is None


def test_empty_views_remain_in_the_coverage_denominator() -> None:
    result = risk_at_weighted_coverage(
        view_keys=["full", "empty"],
        scores={"full": 0.8, "empty": None},
        incorrect={"full": False, "empty": False},
        weights={"full": 0.5, "empty": 0.5},
        target_coverage=0.8,
    )
    assert result["attainable"] is False
    assert result["max_coverage"] == 0.5

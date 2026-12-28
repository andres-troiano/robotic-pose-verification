import pytest

from pose_verification.evaluation.selective import risk_at_weighted_coverage


def test_fractional_singleton_boundary_is_included_proportionally() -> None:
    result = risk_at_weighted_coverage(
        view_keys=["a", "b", "c"],
        scores={"a": 0.9, "b": 0.4, "c": 0.1},
        incorrect={"a": False, "b": True, "c": False},
        weights={"a": 0.5, "b": 0.3, "c": 0.2},
        target_coverage=0.8,
    )
    assert result["attainable"] is True
    assert result["attained_coverage"] == 0.8
    # Remaining 0.3 coverage is the singleton b, taken at fraction 1.0.
    assert result["risk"] == pytest.approx(0.3 / 0.8)
    partial = risk_at_weighted_coverage(
        view_keys=["a", "b", "c"],
        scores={"a": 0.9, "b": 0.4, "c": 0.1},
        incorrect={"a": False, "b": True, "c": False},
        weights={"a": 0.5, "b": 0.3, "c": 0.2},
        target_coverage=0.65,
    )
    assert partial["risk"] == pytest.approx((0.5 * 0.3) / 0.65)

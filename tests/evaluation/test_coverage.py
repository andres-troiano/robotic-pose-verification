from pose_verification.decisions.selection import CandidateScore, select_view_decisions
from pose_verification.evaluation.support import score_rendered_support
from pose_verification.geometry.camera import DepthMap
from pose_verification.rendering.depth import RenderResult
import numpy as np


def _score(measured, rendered, missing=None):
    measured = np.asarray(measured, dtype=np.float64)
    rendered = np.asarray(rendered, dtype=np.float64)
    silhouette = rendered > 0
    missing_mask = measured == 0 if missing is None else np.asarray(missing, dtype=bool)
    return score_rendered_support(
        DepthMap(depth_mm=measured, missing_mask=missing_mask),
        RenderResult(depth_mm=rendered, silhouette=silhouette),
    )


def test_zero_valid_returns_leave_conditional_agreement_undefined() -> None:
    score = _score([[0.0, 0.0]], [[10.0, 10.0]])
    assert score.valid_returns == 0
    assert score.agreement_given_valid is None
    assert score.score == 0.0
    decisions = select_view_decisions(
        [
            CandidateScore("v|0", "v", 0.0, eligible=False),
        ],
        ["v"],
        threshold=None,
    )
    assert decisions[0].forwarded is False
    assert decisions[0].all_ineligible is True


def test_small_valid_support_can_dominate_conditional_agreement() -> None:
    sparse = _score([[10.0, 0.0, 0.0, 0.0]], [[10.0, 10.0, 10.0, 10.0]])
    dense = _score([[10.0, 10.0, 20.0, 20.0]], [[10.0, 10.0, 10.0, 10.0]])
    assert sparse.valid_returns == 1
    assert sparse.agreement_given_valid == 1.0
    assert sparse.score == 0.25
    assert dense.agreement_given_valid == 0.5
    assert dense.score == 0.5


def test_denominator_reversal_between_support_and_conditional_agreement() -> None:
    first = _score(
        [[10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 20.0]],
        [[10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]],
    )
    second = _score(
        [[10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        [[10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]],
    )
    assert first.score > second.score
    assert first.agreement_given_valid < second.agreement_given_valid
    primary = select_view_decisions(
        [
            CandidateScore("v|0", "v", first.score),
            CandidateScore("v|1", "v", second.score),
        ],
        ["v"],
        threshold=None,
    )
    conditional = select_view_decisions(
        [
            CandidateScore("v|0", "v", first.agreement_given_valid),
            CandidateScore("v|1", "v", second.agreement_given_valid),
        ],
        ["v"],
        threshold=None,
    )
    assert primary[0].winner_key == "v|0"
    assert conditional[0].winner_key == "v|1"


def test_empty_view_abstains() -> None:
    decisions = select_view_decisions([], ["scene|1", "scene|2"], threshold=None)
    assert all(decision.empty for decision in decisions)
    assert all(decision.forwarded is False for decision in decisions)

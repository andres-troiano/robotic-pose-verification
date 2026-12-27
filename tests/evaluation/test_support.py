import numpy as np

from pose_verification.evaluation.support import score_rendered_support
from pose_verification.geometry.camera import DepthMap
from pose_verification.rendering.depth import RenderResult


def _maps(measured, rendered, missing=None):
    measured = np.asarray(measured, dtype=np.float64)
    rendered = np.asarray(rendered, dtype=np.float64)
    silhouette = rendered > 0
    if missing is None:
        missing_mask = measured == 0
    else:
        missing_mask = np.asarray(missing, dtype=bool)
    return (
        DepthMap(depth_mm=measured, missing_mask=missing_mask),
        RenderResult(depth_mm=rendered, silhouette=silhouette),
    )


def test_missing_depth_counts_against_support() -> None:
    measured, rendered = _maps([[10.0, 0.0]], [[10.0, 10.0]])
    score = score_rendered_support(measured, rendered)
    assert score.agreement == 1
    assert score.missing == 1
    assert score.score == 0.5
    assert score.partitions()


def test_signed_residual_boundaries() -> None:
    measured, rendered = _maps([[12.0, 8.0, 12.1, 7.9]], [[10.0, 10.0, 10.0, 10.0]])
    score = score_rendered_support(measured, rendered, band_mm=2.0)
    assert score.agreement == 2
    assert score.farther == 1
    assert score.nearer == 1
    assert score.partitions()


def test_empty_projection_is_ineligible() -> None:
    measured, rendered = _maps([[10.0]], [[0.0]])
    score = score_rendered_support(measured, rendered)
    assert score.eligible is False
    assert score.score == 0.0

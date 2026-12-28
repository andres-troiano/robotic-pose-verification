import numpy as np
import pytest

from pose_verification.evaluation.bootstrap import (
    TargetSample,
    leave_one_target_out,
    paired_scene_bootstrap,
    replicate_contrasts,
    scene_draw_weights,
)
from pose_verification.evaluation.selective import (
    GroupedCoverage,
    precision_recall_curve,
    risk_at_weighted_coverage,
)


def _sample(scores, incorrect, scene, loss_a, loss_b):
    return TargetSample(
        scene=np.asarray(scene),
        candidate_loss={"a": np.asarray(loss_a, float), "b": np.asarray(loss_b, float)},
        coverage={"a": GroupedCoverage(scores, incorrect), "b": GroupedCoverage(scores, incorrect)},
    )


def test_duplicated_scenes_keep_their_multiplicity() -> None:
    scene = np.asarray([0, 0, 1, 2, 2, 2])
    weights = scene_draw_weights(scene, np.asarray([0, 0, 2]))
    assert weights[:2].sum() == pytest.approx(2 / 3)
    assert weights[2] == 0.0
    assert weights[3:].sum() == pytest.approx(1 / 3)
    assert np.allclose(weights[3:], 1 / 9)


def test_replicate_matches_explicit_duplication() -> None:
    scene = [0, 0, 0, 1, 1, 2]
    scores = [0.9, 0.5, 0.5, 0.7, None, 0.2]
    incorrect = [False, True, False, True, False, True]
    sample = _sample(scores, incorrect, scene, [0.1, 0.2, 0.3, 0.4, np.nan, 0.5], [0.0] * 4 + [np.nan, 0.0])
    draws = np.asarray([0, 0, 1])
    result = replicate_contrasts(sample, draws, ["a"], "b", 0.8)
    keys, s, inc, w = [], {}, {}, {}
    for d, sc in enumerate(draws):
        members = [i for i, x in enumerate(scene) if x == sc]
        for i in members:
            k = f"{d}-{i}"
            keys.append(k)
            s[k], inc[k], w[k] = scores[i], incorrect[i], 1 / 3 / len(members)
    expected = risk_at_weighted_coverage(view_keys=keys, scores=s, incorrect=inc, weights=w, target_coverage=0.8)
    assert expected["attainable"]
    assert result["risk_pp/a_minus_b"] == pytest.approx(0.0)
    assert sample.coverage["a"].risk(scene_draw_weights(np.asarray(scene), draws), 0.8) == pytest.approx(expected["risk"])
    assert result["brier/a_minus_b"] == pytest.approx((2 * 0.2 + 0.4) / 3)


def test_bootstrap_is_reproducible_and_counts_unsupported_replicates() -> None:
    sample = _sample([0.9, 0.8, None, 0.1], [False, True, False, True], [0, 0, 1, 1], [0.2] * 4, [0.1] * 4)
    kwargs = dict(comparators=["a"], reference="b", coverage_target=0.8, replicates=200, seed=20261228, level=0.95)
    first = paired_scene_bootstrap({"x": sample}, **kwargs)
    assert first == paired_scene_bootstrap({"x": sample}, **kwargs)
    risk = first["by_target"]["x"]["risk_pp/a_minus_b"]
    assert risk["unsupported"] > 0
    assert risk["supported"] + risk["unsupported"] == 200
    brier = first["mean"]["brier/a_minus_b"]
    assert brier["low"] == pytest.approx(0.1) and brier["unsupported"] == 0


def test_leave_one_target_out_range() -> None:
    result = leave_one_target_out({"a": 1.0, "b": 2.0, "c": 3.0})
    assert (result["low"], result["high"]) == (1.5, 2.5)
    assert leave_one_target_out({"a": 1.0, "b": None})["low"] is None


def test_precision_recall_groups_ties() -> None:
    curve = precision_recall_curve(
        {"a": 0.9, "b": 0.9, "c": 0.1}, {"a": 1.0, "b": 0.0, "c": 1.0}, {"a": 0.25, "b": 0.25, "c": 0.5}
    )
    assert curve[0] == {"score": 0.9, "precision": 0.5, "recall": pytest.approx(1 / 3)}
    assert curve[-1]["recall"] == pytest.approx(1.0)

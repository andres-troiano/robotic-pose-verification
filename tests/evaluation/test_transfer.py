import pytest

from pose_verification.evaluation import transfer
from pose_verification.evaluation.bootstrap import paired_scene_bootstrap
from pose_verification.protocol.folds import Candidate, Cohort, View, folds_from_specification, split_fold
from pose_verification.protocol.sealing import build_fold_predictions, open_run, seal_fold
from pose_verification.protocol.specification import packaged_specification


def _view(category, scene, index):
    return View(f"{category}|{scene}|Ensenso|PPF|{index}", category, scene)


def _on(synthetic, view, index, support):
    key = f"{view.view_key}|{index}"
    return Candidate(key, view.view_key, True, False, synthetic.features(key, view.view_key, support))


def _evaluate(synthetic, target, labels=None):
    spec = packaged_specification()
    fold = next(f for f in folds_from_specification(spec) if f.target == target.views[0].category)
    bundle = build_fold_predictions(spec, fold, target, *synthetic.scores(target))
    result, _sample = transfer.evaluate_fold(spec, bundle, labels or synthetic.labels(target))
    return result


def test_empty_and_all_ineligible_views_stay_in_the_denominator(synthetic) -> None:
    c = "eye_bolt"
    a, b, d = _view(c, 1, 0), _view(c, 1, 1), _view(c, 1, 2)
    off = Candidate(f"{d.view_key}|0", d.view_key, True, True)
    target = Cohort((a, b, d), (_on(synthetic, a, 0, 0.9), off))
    labels = synthetic.labels(target)
    for values in labels.values():
        values[off.candidate_key] = True
    result = _evaluate(synthetic, target, labels)
    policy = result["policies"]["signed/always_forward"]
    assert policy["raw"]["empty_views"] == 1
    assert policy["raw"]["all_ineligible_views"] == 1
    assert policy["weighted"]["coverage"] == pytest.approx(1 / 3)
    assert result["availability"]["valid_raw"] == 2
    assert result["availability"]["eligible_raw"] == 1
    assert result["n_valid_candidates"] == 2
    assert result["coverage"]["signed"]["attainable"] is False
    assert result["risk_contrasts"]["geometric_support_minus_signed_pp"] is None


def test_no_coverage_leaves_risk_undefined(synthetic) -> None:
    c = "din_connector"
    a, b = _view(c, 1, 0), _view(c, 2, 0)
    target = Cohort((a, b), (Candidate(f"{a.view_key}|0", a.view_key, False),))
    result = _evaluate(synthetic, target)
    policy = result["policies"]["geometric_support/always_forward"]
    assert policy["weighted"]["coverage"] == 0.0
    assert policy["weighted"]["risk"] is None
    assert result["contrasts"]["geometric_support_minus_signed"] is None
    assert result["coverage"]["geometric_support"]["risk"] is None


def test_boundary_ties_are_included_proportionally(synthetic) -> None:
    c = "d_sub_connector"
    views = tuple(_view(c, 1, i) for i in range(10))
    candidates = tuple(_on(synthetic, v, 0, 0.95 if i < 6 else 0.5) for i, v in enumerate(views))
    target = Cohort(views, candidates)
    labels = synthetic.labels(target)
    for values in labels.values():
        for i, cand in enumerate(candidates):
            values[cand.candidate_key] = i < 6 or i % 2 == 0
    result = _evaluate(synthetic, target, labels)
    coverage = result["coverage"]["geometric_support"]
    assert coverage["attainable"] is True
    assert coverage["risk"] == pytest.approx(0.1 / 0.8)


def test_sealed_transfer_aggregates_five_targets(tmp_path, synthetic, monkeypatch) -> None:
    spec = packaged_specification()
    cohort = synthetic.cohort()
    manifest = open_run(tmp_path, spec, input_fingerprint="inputs")
    for fold in folds_from_specification(spec):
        _t, target = split_fold(cohort, fold)
        seal_fold(tmp_path, manifest, build_fold_predictions(spec, fold, target, *synthetic.scores(target)))
    monkeypatch.setattr(
        transfer, "paired_scene_bootstrap",
        lambda samples, **kw: paired_scene_bootstrap(samples, **{**kw, "replicates": 20}),
    )
    labels = synthetic.labels(cohort)
    result = transfer.evaluate_sealed_transfer(tmp_path, spec, lambda _t: labels)
    primary = result["aggregate"]["contrasts/geometric_support_minus_signed"]
    values = [r["contrasts"]["geometric_support_minus_signed"] for r in result["targets"].values()]
    assert primary["mean"] == pytest.approx(sum(values) / 5)
    assert primary["leave_one_target_out"]["low"] <= primary["leave_one_target_out"]["high"]
    assert "gear_twelvefold_10pct" in result["targets"]["gear"]["sensitivity"]
    assert "gear_twelvefold_10pct" not in result["targets"]["eye_bolt"]["sensitivity"]
    assert result["bootstrap"]["seed"] == 20261228


def test_aggregate_requires_every_target() -> None:
    assert transfer._mean_if_supported({"a": 1.0, "b": None}) is None

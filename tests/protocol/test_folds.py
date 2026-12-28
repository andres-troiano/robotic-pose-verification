from collections import defaultdict

import pytest

from pose_verification.models.fold_fitting import fit_fold_baselines
from pose_verification.protocol.folds import (
    Candidate,
    Cohort,
    Fold,
    folds_from_specification,
    reconcile_cohort,
    split_fold,
    training_set,
)
from pose_verification.protocol.sealing import build_fold_predictions
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    DEVELOPMENT_CATEGORIES,
    TRANSFER_TARGETS,
    packaged_specification,
)


def test_five_folds_train_on_the_other_six_categories() -> None:
    folds = folds_from_specification(packaged_specification())
    assert [f.target for f in folds] == list(TRANSFER_TARGETS)
    for fold in folds:
        assert len(fold.training) == 6
        assert fold.target not in fold.training
        assert set(DEVELOPMENT_CATEGORIES) <= set(fold.training)
    with pytest.raises(ValueError):
        Fold("gear", DEVELOPMENT_CATEGORIES)


def test_split_rejects_missing_categories_and_shared_scenes(synthetic) -> None:
    cohort = synthetic.cohort()
    fold = folds_from_specification(packaged_specification())[0]
    training, target = split_fold(cohort, fold)
    assert {v.category for v in target.views} == {fold.target}
    assert fold.target not in {v.category for v in training.views}
    with pytest.raises(ValueError, match="missing categories"):
        split_fold(cohort.subset(ALL_CATEGORIES[:-1]), fold)
    with pytest.raises(ValueError, match="physical scenes"):
        split_fold(cohort, fold, shared_groups={(fold.target, 1): "bin", ("zigzag", 1): "bin"})


def test_source_weights_balance_unequal_categories(synthetic) -> None:
    sizes = dict(zip(ALL_CATEGORIES, (1, 2, 4, 8, 16, 32, 64), strict=True))
    cohort = synthetic.cohort(sizes)
    fold = folds_from_specification(packaged_specification())[-1]
    labels = synthetic.labels(cohort)["10pct"]
    training = training_set(cohort, fold, lambda _c: labels)
    category, scene = cohort.view_category, cohort.view_scene
    by_category, by_scene = defaultdict(float), defaultdict(float)
    for f in training.features:
        by_category[category[f.view_key]] += training.weights[f.candidate_key]
        by_scene[(category[f.view_key], scene[f.view_key])] += training.weights[f.candidate_key]
    assert set(by_category) == set(fold.training)
    assert all(m == pytest.approx(1 / 6) for m in by_category.values())
    assert all(m == pytest.approx(1 / 18) for m in by_scene.values())
    scaled = list(training.mean_one_weights.values())
    assert sum(scaled) / len(scaled) == pytest.approx(1.0)


def test_predictions_are_independent_of_target_labels(synthetic) -> None:
    spec = packaged_specification()
    cohort = synthetic.cohort()
    fold = folds_from_specification(spec)[1]
    _training, target = split_fold(cohort, fold)
    labels = synthetic.labels(cohort)["10pct"]
    target_keys = {c.candidate_key for c in target.candidates}
    flipped = {k: (not v if k in target_keys else v) for k, v in labels.items()}
    requested = []

    def run(source):
        def load(category):
            requested.append(category)
            return source

        training = training_set(cohort, fold, load)
        assert not target_keys & set(training.labels)
        baselines = fit_fold_baselines(spec, training, [c.features for c in target.eligible_candidates()])
        _unused, seeds = synthetic.scores(target)
        return build_fold_predictions(spec, fold, target, baselines, seeds)

    assert run(labels) == run(flipped)
    assert fold.target not in requested


def test_fitting_refuses_contradictory_overrides(synthetic) -> None:
    spec = packaged_specification()
    cohort = synthetic.cohort()
    fold = folds_from_specification(spec)[0]
    training = training_set(cohort, fold, lambda _c: synthetic.labels(cohort)["10pct"])
    with pytest.raises(ValueError, match="contradicts"):
        fit_fold_baselines(spec, training, [], overrides={"models.baselines.fraction_logistic.C": 2.0})


def test_candidate_rows_require_consistent_evidence() -> None:
    with pytest.raises(ValueError, match="missing evidence"):
        Candidate("v|0", "v", True)
    with pytest.raises(ValueError):
        Cohort((), (Candidate("v|0", "v", False),))


def test_reconciliation_rejects_silent_losses() -> None:
    spec = packaged_specification()
    census = {k: dict(v["inventory"]) for k, v in spec["data"]["categories"].items()}
    ok = reconcile_cohort(
        listed_views=["a", "b"], admitted_views=["a"], exclusions={"b": "invalid_camera"},
        observed_census=census, specification=spec,
    )
    assert ok == {"listed": 2, "admitted": 1, "excluded": 1}
    with pytest.raises(ValueError, match="partition"):
        reconcile_cohort(listed_views=["a", "b"], admitted_views=["a"], exclusions={},
                         observed_census=census, specification=spec)
    with pytest.raises(ValueError, match="unexpected exclusion"):
        reconcile_cohort(listed_views=["a"], admitted_views=[], exclusions={"a": "corrupt"},
                         observed_census=census, specification=spec)
    with pytest.raises(ValueError, match="unexpected data failures"):
        reconcile_cohort(listed_views=["a"], admitted_views=["a"], exclusions={},
                         observed_census=census, specification=spec, failures=["bad annotation"])
    census["gear"]["views"] -= 1
    with pytest.raises(ValueError, match="census mismatch"):
        reconcile_cohort(listed_views=["a"], admitted_views=["a"], exclusions={},
                         observed_census=census, specification=spec)

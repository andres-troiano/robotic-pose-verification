from pose_verification.decisions.selection import CandidateScore, select_view_decisions
from pose_verification.models.baselines import (
    fit_constant,
    fit_fraction_logistic,
    fit_isotonic_support,
)
from pose_verification.models.features import FractionFeatures, agreement_given_valid


def _feature(key: str, view: str, agreement: int, nearer: int, farther: int, missing: int) -> FractionFeatures:
    silhouette = agreement + nearer + farther + missing
    return FractionFeatures(
        candidate_key=key,
        view_key=view,
        agreement_fraction=agreement / silhouette,
        nearer_fraction=nearer / silhouette,
        farther_fraction=farther / silhouette,
        missing_fraction=missing / silhouette,
        support=agreement / silhouette,
        valid_returns=agreement + nearer + farther,
        silhouette_pixels=silhouette,
    )


def test_constant_uses_weighted_prevalence() -> None:
    fitted = fit_constant([1.0, 0.0, 0.0], [0.5, 0.25, 0.25])
    assert fitted.prevalence == 0.5


def test_isotonic_plateaus_do_not_change_raw_support_ranking() -> None:
    fitted = fit_isotonic_support(
        [0.1, 0.2, 0.21, 0.9],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    )
    probabilities = fitted.predict([0.2, 0.21])
    assert probabilities[0] == probabilities[1]
    ranked = select_view_decisions(
        [
            CandidateScore("v|0", "v", 0.2),
            CandidateScore("v|1", "v", 0.21),
        ],
        ["v"],
        threshold=None,
    )
    assert ranked[0].winner_key == "v|1"


def test_isotonic_clips_outside_the_training_support() -> None:
    fitted = fit_isotonic_support([0.2, 0.8], [0.0, 1.0], [1.0, 1.0])
    low = fitted.predict([0.0])[0]
    high = fitted.predict([1.0])[0]
    assert low == fitted.predict([0.2])[0]
    assert high == fitted.predict([0.8])[0]


def test_logistic_fits_and_converges() -> None:
    features = [
        _feature("a", "v1", 8, 1, 0, 1),
        _feature("b", "v1", 1, 1, 6, 2),
        _feature("c", "v2", 7, 0, 1, 2),
        _feature("d", "v2", 2, 2, 5, 1),
    ]
    fitted = fit_fraction_logistic(features, [1, 0, 1, 0], [1.0, 1.0, 1.0, 1.0])
    probabilities = fitted.predict(features)
    assert probabilities[0] > probabilities[1]
    assert set(fitted.coefficients) == {
        "agreement_fraction",
        "nearer_fraction",
        "farther_fraction",
    }


def test_zero_valid_returns_leave_agreement_given_valid_undefined() -> None:
    features = _feature("v|0", "v", 0, 0, 0, 4)
    assert agreement_given_valid(features) is None
    decisions = select_view_decisions(
        [CandidateScore("v|0", "v", 0.0, eligible=False)],
        ["v"],
        threshold=None,
    )
    assert decisions[0].forwarded is False
    assert decisions[0].all_ineligible is True

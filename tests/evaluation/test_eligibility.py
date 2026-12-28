from pose_verification.evaluation.eligibility import (
    candidate_is_evaluation_weighted,
    candidate_is_fitting_eligible,
    fitting_eligible_keys,
)
from pose_verification.evaluation.weighting import hierarchical_candidate_mean


def test_invalid_and_unscored_rows_are_masked_from_fitting() -> None:
    admitted = {
        "candidate_key": "view|0",
        "valid_transform": "True",
        "eligible": "True",
        "off_image": "False",
        "unit_determinant_flag": "True",
    }
    invalid = {
        "candidate_key": "view|1",
        "valid_transform": "False",
        "eligible": "False",
        "off_image": "False",
        "unit_determinant_flag": "True",
    }
    off_image = {
        "candidate_key": "view|2",
        "valid_transform": "True",
        "eligible": "False",
        "off_image": "True",
        "unit_determinant_flag": "False",
    }
    assert candidate_is_fitting_eligible(admitted, "scored") is True
    assert candidate_is_fitting_eligible(invalid, "invalid_transform") is False
    assert candidate_is_evaluation_weighted(invalid) is False
    assert candidate_is_evaluation_weighted(off_image) is True
    assert candidate_is_fitting_eligible(off_image, "off_image") is False
    keys = fitting_eligible_keys(
        [admitted, invalid, off_image],
        {
            "view|0": "scored",
            "view|1": "invalid_transform",
            "view|2": "off_image",
        },
    )
    assert keys == ["view|0"]


def test_dropping_invalid_rows_renormalizes_candidate_weights() -> None:
    category = {"v1": "tube_fitting", "v2": "tube_fitting"}
    scene = {"v1": 1, "v2": 1}
    with_invalid = hierarchical_candidate_mean(
        [("v1", 1.0), ("v1", 0.0), ("v2", 1.0)],
        category,
        scene,
    )
    admitted_only = hierarchical_candidate_mean(
        [("v1", 1.0), ("v2", 1.0)],
        category,
        scene,
    )
    assert with_invalid["overall"] == 0.75
    assert admitted_only["overall"] == 1.0
    assert admitted_only["n_candidates"] == 2

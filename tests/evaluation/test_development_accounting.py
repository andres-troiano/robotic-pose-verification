import pytest

from pose_verification.evaluation.development import summarize_development_run


def test_development_summary_counts_four_outcomes_and_empty_views() -> None:
    views = [
        {
            "view_key": "tube_fitting|1|Ensenso|PPF|0",
            "category": "tube_fitting",
            "scene": "1",
            "view": "0",
            "always_forward_outcome_10pct": "correct_handoff",
            "always_forward_forwarded": "True",
            "always_forward_winner": "tube_fitting|1|Ensenso|PPF|0|0",
            "support_ge_0.70_outcome_10pct": "correct_handoff",
            "support_ge_0.70_forwarded": "True",
            "agreement_given_valid_outcome_10pct": "correct_handoff",
            "agreement_given_valid_forwarded": "True",
            "agreement_given_valid_winner": "tube_fitting|1|Ensenso|PPF|0|0",
            "empty": "False",
        },
        {
            "view_key": "zigzag|1|Ensenso|PPF|0",
            "category": "zigzag",
            "scene": "1",
            "view": "0",
            "always_forward_outcome_10pct": "abstention_without_valid_option",
            "always_forward_forwarded": "False",
            "always_forward_winner": "",
            "support_ge_0.70_outcome_10pct": "abstention_without_valid_option",
            "support_ge_0.70_forwarded": "False",
            "agreement_given_valid_outcome_10pct": "abstention_without_valid_option",
            "agreement_given_valid_forwarded": "False",
            "agreement_given_valid_winner": "",
            "empty": "True",
        },
    ]
    for row in views:
        for tolerance in ("2mm", "5pct", "15pct"):
            row[f"always_forward_outcome_{tolerance}"] = row["always_forward_outcome_10pct"]
            row[f"support_ge_0.70_outcome_{tolerance}"] = row["support_ge_0.70_outcome_10pct"]
            row[f"agreement_given_valid_outcome_{tolerance}"] = row[
                "agreement_given_valid_outcome_10pct"
            ]
    candidates = [
        {
            "candidate_key": "tube_fitting|1|Ensenso|PPF|0|0",
            "view_key": "tube_fitting|1|Ensenso|PPF|0",
            "category": "tube_fitting",
            "valid_transform": "True",
            "eligible": "True",
            "off_image": "False",
            "zero_valid_returns": "False",
            "unit_determinant_flag": "True",
            "valid_returns": "10",
            "coverage": "0.5",
        },
        {
            "candidate_key": "tube_fitting|1|Ensenso|PPF|0|1",
            "view_key": "tube_fitting|1|Ensenso|PPF|0",
            "category": "tube_fitting",
            "valid_transform": "False",
            "eligible": "False",
            "off_image": "False",
            "zero_valid_returns": "False",
            "unit_determinant_flag": "True",
            "valid_returns": "",
            "coverage": "",
            "transform_reasons": "orthogonality",
        },
    ]
    references = [
        {
            "candidate_key": "tube_fitting|1|Ensenso|PPF|0|0",
            "label_2mm": "False",
            "label_5pct": "False",
            "label_10pct": "True",
            "label_15pct": "True",
        },
        {
            "candidate_key": "tube_fitting|1|Ensenso|PPF|0|1",
            "label_2mm": "False",
            "label_5pct": "False",
            "label_10pct": "False",
            "label_15pct": "False",
        },
    ]
    summary = summarize_development_run(candidates, references, views)
    always = summary["decisions"]["10pct"]["always_forward"]["overall"]
    assert always["correct_handoffs"] == 1
    assert always["abstentions_without_valid_option"] == 1
    assert always["coverage"] == 0.5
    assert summary["availability"]["10pct"]["views_with_valid_option_raw"] == 1
    assert summary["empty_views"] == ["zigzag|1|Ensenso|PPF|0"]
    assert summary["counts"]["total"]["source"] == 2
    assert summary["counts"]["total"]["valid"] == 1
    assert summary["determinant_flag_admission"]["admitted"] == [
        "tube_fitting|1|Ensenso|PPF|0|0"
    ]
    assert summary["determinant_flag_admission"]["rejected"] == [
        "tube_fitting|1|Ensenso|PPF|0|1"
    ]


def test_invalid_candidate_cannot_be_a_handoff_winner() -> None:
    views = [
        {
            "view_key": "tube_fitting|1|Ensenso|PPF|0",
            "category": "tube_fitting",
            "scene": "1",
            "view": "0",
            "always_forward_outcome_10pct": "incorrect_handoff_no_valid_option",
            "always_forward_forwarded": "True",
            "always_forward_winner": "tube_fitting|1|Ensenso|PPF|0|1",
            "support_ge_0.70_outcome_10pct": "incorrect_handoff_no_valid_option",
            "support_ge_0.70_forwarded": "True",
            "agreement_given_valid_outcome_10pct": "incorrect_handoff_no_valid_option",
            "agreement_given_valid_forwarded": "True",
            "agreement_given_valid_winner": "tube_fitting|1|Ensenso|PPF|0|1",
            "empty": "False",
        }
    ]
    for row in views:
        for tolerance in ("2mm", "5pct", "15pct"):
            row[f"always_forward_outcome_{tolerance}"] = row["always_forward_outcome_10pct"]
            row[f"support_ge_0.70_outcome_{tolerance}"] = row["support_ge_0.70_outcome_10pct"]
            row[f"agreement_given_valid_outcome_{tolerance}"] = row[
                "agreement_given_valid_outcome_10pct"
            ]
    candidates = [
        {
            "candidate_key": "tube_fitting|1|Ensenso|PPF|0|1",
            "view_key": "tube_fitting|1|Ensenso|PPF|0",
            "category": "tube_fitting",
            "valid_transform": "False",
            "eligible": "False",
            "off_image": "False",
            "zero_valid_returns": "False",
            "unit_determinant_flag": "True",
            "valid_returns": "",
            "coverage": "",
            "transform_reasons": "orthogonality",
        }
    ]
    references = [
        {
            "candidate_key": "tube_fitting|1|Ensenso|PPF|0|1",
            "label_2mm": "False",
            "label_5pct": "False",
            "label_10pct": "False",
            "label_15pct": "False",
        }
    ]
    with pytest.raises(ValueError, match="invalid candidate"):
        summarize_development_run(candidates, references, views)

"""Candidate eligibility for ranking, evaluation weights and fitting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pose_verification.evaluation.evidence_cache import STATUS_SCORED


def candidate_is_rank_eligible(row: Mapping[str, str]) -> bool:
    return row.get("valid_transform") == "True" and row.get("eligible") == "True"


def candidate_is_evaluation_weighted(row: Mapping[str, str]) -> bool:
    """Valid transforms, including off-image proposals, enter candidate weights."""

    return row.get("valid_transform") == "True"


def candidate_is_fitting_eligible(
    row: Mapping[str, str],
    cache_status: str | None,
) -> bool:
    """Fitting requires a valid, rank-eligible proposal with a scored evidence map."""

    return (
        candidate_is_rank_eligible(row)
        and row.get("off_image") != "True"
        and cache_status == STATUS_SCORED
    )


def fitting_eligible_keys(
    candidates: Sequence[Mapping[str, str]],
    cache_status_by_key: Mapping[str, str],
) -> list[str]:
    keys = []
    for row in candidates:
        key = row["candidate_key"]
        if candidate_is_fitting_eligible(row, cache_status_by_key.get(key)):
            keys.append(key)
    return keys

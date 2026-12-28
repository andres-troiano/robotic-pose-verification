"""Label-free evidence fractions for development baselines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pose_verification.evaluation.eligibility import candidate_is_fitting_eligible

FEATURE_CONTRACT = {
    "names": ("agreement_fraction", "nearer_fraction", "farther_fraction"),
    "omitted_reference": "missing_fraction",
    "denominator": "silhouette_pixels",
    "forbidden": (
        "candidate_key",
        "view_key",
        "category",
        "scene",
        "cad",
        "transform",
        "filename",
        "label",
        "rank",
        "visibility",
        "other_views",
        "matched_annotation",
    ),
}


@dataclass(frozen=True)
class FractionFeatures:
    candidate_key: str
    view_key: str
    agreement_fraction: float
    nearer_fraction: float
    farther_fraction: float
    missing_fraction: float
    support: float
    valid_returns: int
    silhouette_pixels: int

    def logistic_vector(self) -> tuple[float, float, float]:
        return (
            self.agreement_fraction,
            self.nearer_fraction,
            self.farther_fraction,
        )


def fraction_features(row: Mapping[str, str]) -> FractionFeatures:
    silhouette = int(row["silhouette_pixels"])
    if silhouette <= 0:
        raise ValueError(f"candidate {row['candidate_key']} has no projected area")
    agreement = int(row["agreement"])
    nearer = int(row["nearer"])
    farther = int(row["farther"])
    missing = int(row["missing"])
    if agreement + nearer + farther + missing != silhouette:
        raise ValueError(
            f"evidence counts for {row['candidate_key']} do not partition the silhouette"
        )
    return FractionFeatures(
        candidate_key=row["candidate_key"],
        view_key=row["view_key"],
        agreement_fraction=agreement / silhouette,
        nearer_fraction=nearer / silhouette,
        farther_fraction=farther / silhouette,
        missing_fraction=missing / silhouette,
        support=agreement / silhouette,
        valid_returns=agreement + nearer + farther,
        silhouette_pixels=silhouette,
    )


def fitting_feature_rows(
    candidates: Sequence[Mapping[str, str]],
    cache_status_by_key: Mapping[str, str],
) -> list[FractionFeatures]:
    rows = []
    for row in candidates:
        if candidate_is_fitting_eligible(row, cache_status_by_key.get(row["candidate_key"])):
            rows.append(fraction_features(row))
    return rows


def agreement_given_valid(features: FractionFeatures) -> float | None:
    if features.valid_returns == 0:
        return None
    return features.agreement_fraction * features.silhouette_pixels / features.valid_returns

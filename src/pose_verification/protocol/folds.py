"""Fold membership, cohort reconciliation and fold-local training inputs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from pose_verification.evaluation.weighting import (
    hierarchical_candidate_weights,
    rescale_weights_to_mean_one,
)
from pose_verification.models.features import FractionFeatures
from pose_verification.protocol.specification import ALL_CATEGORIES, TRANSFER_TARGETS


@dataclass(frozen=True)
class Fold:
    target: str
    training: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.target not in TRANSFER_TARGETS:
            raise ValueError(f"{self.target} is not a transfer target")
        expected = tuple(c for c in ALL_CATEGORIES if c != self.target)
        if tuple(self.training) != expected:
            raise ValueError(f"fold {self.target} must train on the other six categories")


def folds_from_specification(specification: Mapping[str, object]) -> list[Fold]:
    plan = specification["folds"]["plan"]
    folds = [Fold(target=item["target"], training=tuple(item["training"])) for item in plan]
    if [fold.target for fold in folds] != list(TRANSFER_TARGETS):
        raise ValueError("the plan must contain each transfer target once")
    return folds


@dataclass(frozen=True)
class View:
    """Label-free admitted view."""

    view_key: str
    category: str
    scene: int

    @property
    def physical_scene(self) -> tuple[str, int]:
        return (self.category, self.scene)


@dataclass(frozen=True)
class Candidate:
    """Label-free ledger row for one proposal."""

    candidate_key: str
    view_key: str
    valid_transform: bool
    off_image: bool = False
    features: FractionFeatures | None = None

    def __post_init__(self) -> None:
        if not self.valid_transform:
            if self.features is not None or self.off_image:
                raise ValueError(f"invalid proposal {self.candidate_key} cannot carry evidence")
        elif self.off_image:
            if self.features is not None:
                raise ValueError(f"off-image proposal {self.candidate_key} cannot carry evidence")
        elif self.features is None:
            raise ValueError(f"valid proposal {self.candidate_key} is missing evidence")
        elif (self.features.candidate_key, self.features.view_key) != (
            self.candidate_key,
            self.view_key,
        ):
            raise ValueError(f"evidence keys do not match {self.candidate_key}")

    @property
    def eligible(self) -> bool:
        return self.valid_transform and not self.off_image


@dataclass(frozen=True)
class Cohort:
    views: tuple[View, ...]
    candidates: tuple[Candidate, ...]

    def __post_init__(self) -> None:
        view_keys = [view.view_key for view in self.views]
        if len(set(view_keys)) != len(view_keys):
            raise ValueError("duplicate view keys")
        known = set(view_keys)
        seen: set[str] = set()
        for candidate in self.candidates:
            if candidate.candidate_key in seen:
                raise ValueError(f"duplicate candidate key {candidate.candidate_key}")
            seen.add(candidate.candidate_key)
            if candidate.view_key not in known:
                raise ValueError(f"candidate {candidate.candidate_key} has no admitted view")
        for view in self.views:
            if view.category not in ALL_CATEGORIES:
                raise ValueError(f"unknown category {view.category}")

    def subset(self, categories: Sequence[str]) -> "Cohort":
        wanted = set(categories)
        views = tuple(view for view in self.views if view.category in wanted)
        keys = {view.view_key for view in views}
        return Cohort(views, tuple(c for c in self.candidates if c.view_key in keys))

    @property
    def view_keys(self) -> list[str]:
        return [view.view_key for view in self.views]

    @property
    def view_category(self) -> dict[str, str]:
        return {view.view_key: view.category for view in self.views}

    @property
    def view_scene(self) -> dict[str, int]:
        return {view.view_key: view.scene for view in self.views}

    def eligible_candidates(self) -> list[Candidate]:
        return [c for c in self.candidates if c.eligible]

    def valid_candidates(self) -> list[Candidate]:
        return [c for c in self.candidates if c.valid_transform]

    def candidate_weights(self, candidates: Sequence[Candidate]) -> dict[str, float]:
        return hierarchical_candidate_weights(
            [(c.candidate_key, c.view_key) for c in candidates],
            self.view_category,
            self.view_scene,
        )


def reconcile_cohort(
    *,
    listed_views: Sequence[str],
    admitted_views: Sequence[str],
    exclusions: Mapping[str, str],
    observed_census: Mapping[str, Mapping[str, int]],
    specification: Mapping[str, object],
    failures: Sequence[str] = (),
) -> dict[str, object]:
    """Require every listed view to be admitted or excluded for an expected reason."""

    if failures:
        raise ValueError("unexpected data failures: " + "; ".join(failures[:10]))
    listed = list(listed_views)
    if len(set(listed)) != len(listed) or len(set(admitted_views)) != len(admitted_views):
        raise ValueError("duplicate view keys in the cohort ledger")
    admitted = set(admitted_views)
    excluded = set(exclusions)
    if admitted & excluded:
        raise ValueError("a view is both admitted and excluded")
    if admitted | excluded != set(listed):
        raise ValueError("admitted and excluded views do not partition the listed inventory")
    unexpected = sorted(k for k, reason in exclusions.items() if reason != "invalid_camera")
    if unexpected:
        raise ValueError(f"unexpected exclusion reason for {unexpected[0]}")
    categories = specification["data"]["categories"]
    if set(observed_census) != set(categories):
        raise ValueError("census must cover every category")
    mismatches = []
    for category, spec in categories.items():
        for field, expected in spec["inventory"].items():
            if observed_census[category].get(field) != expected:
                mismatches.append(f"{category}.{field}")
    if mismatches:
        raise ValueError("census mismatch: " + ", ".join(mismatches))
    return {"listed": len(listed), "admitted": len(admitted), "excluded": len(excluded)}


def split_fold(
    cohort: Cohort,
    fold: Fold,
    *,
    shared_groups: Mapping[tuple[str, int], str] | None = None,
) -> tuple[Cohort, Cohort]:
    """Split a cohort into training and target parts and verify disjointness."""

    present = {view.category for view in cohort.views}
    missing = [c for c in (*fold.training, fold.target) if c not in present]
    if missing:
        raise ValueError(f"fold {fold.target} is missing categories: {', '.join(missing)}")
    training = cohort.subset(fold.training)
    target = cohort.subset((fold.target,))
    groups = shared_groups or {}

    def group(view: View) -> object:
        return groups.get(view.physical_scene, view.physical_scene)

    if {v.category for v in training.views} & {v.category for v in target.views}:
        raise ValueError("training and target categories overlap")
    if {group(v) for v in training.views} & {group(v) for v in target.views}:
        raise ValueError("training and target physical scenes overlap")
    return training, target


@dataclass(frozen=True)
class TrainingSet:
    fold: Fold
    features: tuple[FractionFeatures, ...]
    labels: dict[str, bool]
    weights: dict[str, float]
    mean_one_weights: dict[str, float]


def training_set(
    cohort: Cohort,
    fold: Fold,
    load_labels: Callable[[str], Mapping[str, bool]],
) -> TrainingSet:
    """Build fold-local training inputs, requesting labels only for training categories."""

    training, _target = split_fold(cohort, fold)
    category = training.view_category
    eligible = training.eligible_candidates()
    by_category: dict[str, list[str]] = defaultdict(list)
    for candidate in eligible:
        by_category[category[candidate.view_key]].append(candidate.candidate_key)
    labels: dict[str, bool] = {}
    for name in fold.training:
        keys = by_category.get(name)
        if not keys:
            raise ValueError(f"training category {name} has no fitting-eligible candidates")
        source = load_labels(name)
        for key in keys:
            if key not in source:
                raise ValueError(f"missing training label for {key}")
            labels[key] = bool(source[key])
    weights = training.candidate_weights(eligible)
    return TrainingSet(
        fold=fold,
        features=tuple(c.features for c in eligible),
        labels=labels,
        weights=weights,
        mean_one_weights=rescale_weights_to_mean_one(weights),
    )

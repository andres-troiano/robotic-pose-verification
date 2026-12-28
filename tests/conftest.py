"""Small synthetic cohorts for transfer-protocol tests."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from pose_verification.models.features import FractionFeatures
from pose_verification.protocol.folds import Candidate, Cohort, View
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    GEAR_SENSITIVITY_LABEL,
    PRIMARY_LABEL,
    SENSITIVITY_LABELS,
)


def features(key: str, view: str, support: float) -> FractionFeatures:
    rest = (1.0 - support) / 3.0
    return FractionFeatures(key, view, support, rest, rest, rest, support, 100, 100)


def synthetic_cohort(sizes: dict[str, int] | None = None, seed: int = 0) -> Cohort:
    rng = random.Random(seed)
    views, candidates = [], []
    for category in ALL_CATEGORIES:
        n = (sizes or {}).get(category, 3)
        for scene in (1, 2, 3):
            for v in range(2 + scene % 2):
                view = f"{category}|{scene}|Ensenso|PPF|{v}"
                views.append(View(view, category, scene))
                for i in range(n):
                    key = f"{view}|{i}"
                    candidates.append(Candidate(key, view, True, False, features(key, view, rng.random())))
    return Cohort(tuple(views), tuple(candidates))


def synthetic_labels(cohort: Cohort) -> dict[str, dict[str, bool]]:
    primary = {
        c.candidate_key: (c.features.support > 0.5 if c.features else False) for c in cohort.candidates
    }
    names = (PRIMARY_LABEL, *SENSITIVITY_LABELS, GEAR_SENSITIVITY_LABEL)
    return {name: dict(primary) for name in names}


def synthetic_scores(target: Cohort):
    keys = [c.candidate_key for c in target.eligible_candidates()]
    base = {c.candidate_key: c.features.support for c in target.eligible_candidates()}
    baselines = {
        "constant": {k: 0.4 for k in keys},
        "geometric_support": {k: base[k] for k in keys},
        "fraction_logistic": {k: 0.5 * base[k] + 0.2 for k in keys},
    }
    seeds = {
        m: {s: {k: min(1.0, base[k] * 0.9 + off + s / 1000) for k in keys} for s in (17, 29, 43)}
        for m, off in (("signed", 0.0), ("unsigned", 0.02))
    }
    return baselines, seeds




@pytest.fixture
def synthetic():
    return SimpleNamespace(
        features=features, cohort=synthetic_cohort, labels=synthetic_labels, scores=synthetic_scores
    )

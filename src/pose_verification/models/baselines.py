"""Constant, isotonic and fraction-logistic development baselines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from pose_verification.models.features import FractionFeatures

LOGISTIC_C = 1.0
LOGISTIC_ALPHA = 1.0 / LOGISTIC_C
LOGISTIC_MAX_ITER = 2000
LOGISTIC_TOL = 1e-8
PROBABILITY_THRESHOLD = 0.90

MODEL_SETTINGS = {
    "constant": {
        "kind": "weighted_training_prevalence",
    },
    "geometric_support": {
        "kind": "weighted_nondecreasing_isotonic",
        "increasing": True,
        "out_of_bounds": "clip",
        "ranking_score": "raw_support",
    },
    "fraction_logistic": {
        "kind": "l2_logistic_regression",
        "C": LOGISTIC_C,
        "alpha": LOGISTIC_ALPHA,
        "l1_ratio": 0.0,
        "fit_intercept": True,
        "solver": "lbfgs",
        "class_weight": None,
        "weight_normalization": "mean_one",
        "features": ["agreement_fraction", "nearer_fraction", "farther_fraction"],
        "omitted_reference": "missing_fraction",
        "max_iter": LOGISTIC_MAX_ITER,
        "tol": LOGISTIC_TOL,
    },
}


@dataclass(frozen=True)
class FittedConstant:
    prevalence: float

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.prevalence, dtype=np.float64)


@dataclass(frozen=True)
class FittedIsotonic:
    model: IsotonicRegression
    support_min: float
    support_max: float
    probability_min: float
    probability_max: float

    def predict(self, support: Sequence[float]) -> np.ndarray:
        values = np.asarray(support, dtype=np.float64)
        clipped = np.clip(values, self.support_min, self.support_max)
        return np.asarray(self.model.predict(clipped), dtype=np.float64)


@dataclass(frozen=True)
class FittedLogistic:
    model: LogisticRegression
    intercept: float
    coefficients: dict[str, float]
    n_iter: int

    def predict(self, features: Sequence[FractionFeatures]) -> np.ndarray:
        matrix = np.asarray([item.logistic_vector() for item in features], dtype=np.float64)
        return np.asarray(self.model.predict_proba(matrix)[:, 1], dtype=np.float64)


def fit_constant(labels: Sequence[float], weights: Sequence[float]) -> FittedConstant:
    y = np.asarray(labels, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if y.size == 0:
        raise ValueError("cannot fit a constant predictor on an empty training set")
    prevalence = float(np.sum(w * y) / np.sum(w))
    return FittedConstant(prevalence=prevalence)


def fit_isotonic_support(
    support: Sequence[float],
    labels: Sequence[float],
    weights: Sequence[float],
) -> FittedIsotonic:
    x = np.asarray(support, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    model = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0)
    model.fit(x, y, sample_weight=w)
    fitted = np.asarray(model.predict(x), dtype=np.float64)
    return FittedIsotonic(
        model=model,
        support_min=float(np.min(x)),
        support_max=float(np.max(x)),
        probability_min=float(np.min(fitted)),
        probability_max=float(np.max(fitted)),
    )


def fit_fraction_logistic(
    features: Sequence[FractionFeatures],
    labels: Sequence[float],
    weights: Sequence[float],
) -> FittedLogistic:
    matrix = np.asarray([item.logistic_vector() for item in features], dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    w = np.asarray(weights, dtype=np.float64)
    w = w * (len(w) / np.sum(w))
    model = LogisticRegression(
        alpha=LOGISTIC_ALPHA,
        l1_ratio=0.0,
        fit_intercept=True,
        solver="lbfgs",
        max_iter=LOGISTIC_MAX_ITER,
        tol=LOGISTIC_TOL,
        class_weight=None,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(matrix, y, sample_weight=w)
    if any(issubclass(item.category, Warning) and "converge" in str(item.message).lower() for item in caught):
        raise RuntimeError("fraction logistic regression did not converge")
    n_iter = int(np.max(np.atleast_1d(model.n_iter_)))
    if n_iter >= LOGISTIC_MAX_ITER:
        raise RuntimeError("fraction logistic regression reached the iteration limit")
    coefficients = {
        "agreement_fraction": float(model.coef_[0, 0]),
        "nearer_fraction": float(model.coef_[0, 1]),
        "farther_fraction": float(model.coef_[0, 2]),
    }
    return FittedLogistic(
        model=model,
        intercept=float(model.intercept_[0]),
        coefficients=coefficients,
        n_iter=n_iter,
    )


def probabilities_by_key(
    keys: Sequence[str],
    values: Sequence[float],
) -> dict[str, float]:
    if len(keys) != len(values):
        raise ValueError("probability keys and values must have the same length")
    return {key: float(value) for key, value in zip(keys, values, strict=True)}

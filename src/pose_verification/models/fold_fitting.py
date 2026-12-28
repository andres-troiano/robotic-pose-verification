"""Fit and apply the locked verifiers within one transfer fold."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from pose_verification.models.baselines import (
    fit_constant,
    fit_fraction_logistic,
    fit_isotonic_support,
    probabilities_by_key,
)
from pose_verification.models.features import FractionFeatures
from pose_verification.models.spatial_cnn import (
    clone_model,
    configure_deterministic_cpu,
    epoch_permutations,
    fit_spatial_cnn,
    initialize_model,
    permutation_sha256,
    predict_probabilities,
    state_dict_sha256,
)
from pose_verification.protocol.folds import TrainingSet
from pose_verification.protocol.specification import SPATIAL_METHODS, bind_settings


def fit_fold_baselines(
    specification: Mapping[str, object],
    training: TrainingSet,
    target: Sequence[FractionFeatures],
    *,
    overrides: Mapping[str, object] | None = None,
) -> dict[str, dict[str, float]]:
    """Fit constant, isotonic and logistic verifiers on the fold and score the target."""

    bind_settings(specification, overrides)
    features = list(training.features)
    labels = [1.0 if training.labels[f.candidate_key] else 0.0 for f in features]
    weights = [training.weights[f.candidate_key] for f in features]
    scaled = [training.mean_one_weights[f.candidate_key] for f in features]
    constant = fit_constant(labels, weights)
    isotonic = fit_isotonic_support([f.support for f in features], labels, weights)
    logistic = fit_fraction_logistic(features, labels, scaled)
    keys = [f.candidate_key for f in target]
    if not keys:
        return {"constant": {}, "geometric_support": {}, "fraction_logistic": {}}
    return {
        "constant": probabilities_by_key(keys, constant.predict(len(keys))),
        "geometric_support": probabilities_by_key(keys, isotonic.predict([f.support for f in target])),
        "fraction_logistic": probabilities_by_key(keys, logistic.predict(list(target))),
    }


def fit_fold_spatial_pair(
    specification: Mapping[str, object],
    training: TrainingSet,
    seed: int,
    training_tensors: Mapping[str, np.ndarray],
    target_tensors: Mapping[str, np.ndarray],
    *,
    overrides: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Train one matched signed and unsigned pair and score the target."""

    settings = bind_settings(specification, overrides)
    if seed not in settings["models"]["spatial"]["fitting"]["seeds"]:
        raise ValueError(f"seed {seed} is not part of the locked specification")
    execution = configure_deterministic_cpu()
    if not execution["deterministic_algorithms"]:
        raise RuntimeError("deterministic execution is unavailable")
    keys = sorted(training.labels)
    if set(training_tensors) != set(keys):
        raise ValueError("training tensors must match the fold's training keys")
    if set(target_tensors) & set(keys):
        raise ValueError("training and target tensors overlap")
    orders = epoch_permutations(keys, seed=seed)
    initial = initialize_model(seed)
    init_sha256 = state_dict_sha256(initial)
    order_hashes = [permutation_sha256(order) for order in orders]
    target_keys = sorted(target_tensors)
    predictions = {}
    models = {}
    for method in SPATIAL_METHODS:
        result = fit_spatial_cnn(
            signed_by_key=training_tensors,
            labels=training.labels,
            weights=training.mean_one_weights,
            method=method,
            seed=seed,
            initial_model=clone_model(initial),
            epoch_orders=orders,
        )
        if result.init_sha256 != init_sha256 or list(result.epoch_order_sha256) != order_hashes:
            raise RuntimeError("paired spatial fits diverged in initialization or order")
        predictions[method] = predict_probabilities(
            result.model, target_tensors, target_keys, method=method
        )
        models[method] = result
    return {
        "seed": seed,
        "init_sha256": init_sha256,
        "epoch_order_sha256": order_hashes,
        "predictions": predictions,
        "fits": models,
    }

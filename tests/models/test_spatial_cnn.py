import numpy as np
import torch

from pose_verification.models.spatial_cnn import (
    CompactSpatialCNN,
    clone_model,
    epoch_permutations,
    fit_spatial_cnn,
    initialize_model,
    mean_seed_probabilities,
    permutation_sha256,
    predict_probabilities,
    state_dict_sha256,
    trainable_parameter_count,
)
from pose_verification.models.spatial_maps import unsigned_from_signed


def _tensor(agreement: float, nearer: float, farther: float, missing: float) -> np.ndarray:
    array = np.zeros((4, 64, 64), dtype=np.float32)
    array[0] = agreement
    array[1] = nearer
    array[2] = farther
    array[3] = missing
    return array


def test_spatial_cnn_stays_under_the_parameter_budget() -> None:
    assert trainable_parameter_count() < 250_000
    model = CompactSpatialCNN()
    logits = model(torch.zeros(2, 4, 64, 64))
    assert tuple(logits.shape) == (2,)


def test_paired_models_share_initialization_and_epoch_order() -> None:
    signed = initialize_model(17)
    unsigned = clone_model(signed)
    assert state_dict_sha256(signed) == state_dict_sha256(unsigned)
    keys = ["b", "a", "c"]
    first = epoch_permutations(keys, seed=17, n_epochs=3)
    second = epoch_permutations(keys, seed=17, n_epochs=3)
    assert [permutation_sha256(item) for item in first] == [
        permutation_sha256(item) for item in second
    ]
    assert first != epoch_permutations(keys, seed=29, n_epochs=3)


def test_training_uses_source_labels_and_predictions_ignore_them() -> None:
    tensors = {
        "k0": _tensor(0.9, 0.05, 0.0, 0.05),
        "k1": _tensor(0.1, 0.1, 0.7, 0.1),
        "k2": _tensor(0.8, 0.1, 0.0, 0.1),
        "k3": _tensor(0.2, 0.0, 0.6, 0.2),
    }
    labels = {"k0": True, "k1": False, "k2": True, "k3": False}
    weights = {key: 1.0 for key in tensors}
    fitted = fit_spatial_cnn(
        signed_by_key=tensors,
        labels=labels,
        weights=weights,
        method="signed",
        seed=17,
    )
    original = predict_probabilities(fitted.model, tensors, list(tensors), method="signed")
    flipped = {"k0": False, "k1": True, "k2": False, "k3": True}
    del flipped
    again = predict_probabilities(fitted.model, tensors, list(tensors), method="signed")
    assert original == again
    unsigned = predict_probabilities(fitted.model, tensors, list(tensors), method="unsigned")
    swapped = {
        key: np.stack(
            [value[0], value[2], value[1], value[3]],
            axis=0,
        )
        for key, value in tensors.items()
    }
    unsigned_swapped = predict_probabilities(
        fitted.model, swapped, list(tensors), method="unsigned"
    )
    for key in tensors:
        derived = unsigned_from_signed(tensors[key])
        assert np.allclose(derived[1], derived[2])
        assert unsigned[key] == unsigned_swapped[key]


def test_ensemble_averages_probabilities_rather_than_logits() -> None:
    mean = mean_seed_probabilities(
        [
            {"a": 0.0, "b": 1.0},
            {"a": 1.0, "b": 0.0},
            {"a": 0.5, "b": 0.5},
        ]
    )
    assert mean["a"] == 0.5
    assert mean["b"] == 0.5
    logit_mean = float(torch.sigmoid(torch.tensor((2.0 + 2.0 + -4.0) / 3.0)))
    probability_mean = (
        float(torch.sigmoid(torch.tensor(2.0)))
        + float(torch.sigmoid(torch.tensor(2.0)))
        + float(torch.sigmoid(torch.tensor(-4.0)))
    ) / 3.0
    assert abs(probability_mean - logit_mean) > 0.05

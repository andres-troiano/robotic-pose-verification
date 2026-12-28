import numpy as np
import pytest
import torch

from pose_verification.evaluation.spatial_pair import (
    EXPECTED_BATCHES_PER_EPOCH,
    EXPECTED_EXAMPLES_PER_PAIR,
    EXPECTED_LAST_BATCH,
    EXPECTED_TRAIN_KEYS,
    NUMERICAL_GATES,
    compare_arrays,
    compare_mappings,
    expected_batches,
    reconcile_workload,
    within_tolerance,
)
from pose_verification.models.spatial_cnn import (
    configure_training_device,
    fit_spatial_cnn,
    mps_fallback_enabled,
    predict_probabilities,
    resolve_training_device,
    state_dict_sha256,
)


def _tensor(agreement: float, nearer: float, farther: float, missing: float) -> np.ndarray:
    array = np.zeros((4, 64, 64), dtype=np.float32)
    array[0] = agreement
    array[1] = nearer
    array[2] = farther
    array[3] = missing
    return array


def test_declared_workload_matches_the_locked_pair_shape() -> None:
    assert expected_batches(EXPECTED_TRAIN_KEYS) == (EXPECTED_BATCHES_PER_EPOCH, EXPECTED_LAST_BATCH)
    assert reconcile_workload(EXPECTED_TRAIN_KEYS)["examples_per_pair"] == EXPECTED_EXAMPLES_PER_PAIR
    with pytest.raises(ValueError, match="declared pair"):
        reconcile_workload(EXPECTED_TRAIN_KEYS - 1)


def test_cpu_device_argument_preserves_the_default_fit() -> None:
    tensors = {
        "k0": _tensor(0.9, 0.05, 0.0, 0.05),
        "k1": _tensor(0.1, 0.1, 0.7, 0.1),
        "k2": _tensor(0.8, 0.1, 0.0, 0.1),
        "k3": _tensor(0.2, 0.0, 0.6, 0.2),
    }
    labels = {"k0": True, "k1": False, "k2": True, "k3": False}
    weights = {key: 1.0 for key in tensors}
    default = fit_spatial_cnn(
        signed_by_key=tensors, labels=labels, weights=weights, method="signed", seed=29
    )
    explicit = fit_spatial_cnn(
        signed_by_key=tensors,
        labels=labels,
        weights=weights,
        method="signed",
        seed=29,
        device="cpu",
    )
    assert state_dict_sha256(default.model) == state_dict_sha256(explicit.model)
    assert default.history == explicit.history
    left = predict_probabilities(default.model, tensors, list(tensors), method="signed")
    right = predict_probabilities(explicit.model, tensors, list(tensors), method="signed", device="cpu")
    assert left == right


def test_numerical_gates_are_declared_and_applied_without_fitting() -> None:
    assert NUMERICAL_GATES["cpu_replay"] == "exact"
    assert NUMERICAL_GATES["one_step"]["logits"]["atol"] == 1e-5
    assert NUMERICAL_GATES["final_probabilities"]["atol"] == 1e-4
    close = compare_arrays(
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0 + 5e-6]),
        atol=1e-5,
        rtol=1e-4,
    )
    far = compare_mappings(
        {"a": 0.2, "b": 0.8},
        {"a": 0.2, "b": 0.7},
        atol=1e-4,
        rtol=1e-3,
    )
    assert close["within"] is True
    assert far["within"] is False
    assert within_tolerance(1.0000004, 1.0, atol=1e-6, rtol=1e-5)


def test_unsupported_or_fallback_devices_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="unsupported training device"):
        resolve_training_device("cuda")
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    assert mps_fallback_enabled() is True
    with pytest.raises(RuntimeError, match="fallback"):
        resolve_training_device("mps")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    cpu = configure_training_device("cpu")
    assert cpu["device"] == "cpu"
    assert cpu["torch_threads"] == 1
    assert torch.get_num_threads() == 1

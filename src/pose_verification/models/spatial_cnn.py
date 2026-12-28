"""Compact convolutional verifier over pooled signed or unsigned maps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pose_verification.models.spatial_maps import SIGNED_CHANNELS, unsigned_from_signed

SEEDS = (17, 29, 43)
BATCH_SIZE = 128
N_EPOCHS = 12
LEARNING_RATE = 0.001
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
WEIGHT_DECAY = 0.01
MAX_TRAINABLE_PARAMETERS = 250_000

MODEL_CONTRACT = {
    "blocks": [
        {"in_channels": 4, "out_channels": 16, "kernel": 5, "stride": 1, "padding": 2},
        {"in_channels": 16, "out_channels": 32, "kernel": 3, "stride": 1, "padding": 1},
        {"in_channels": 32, "out_channels": 64, "kernel": 3, "stride": 1, "padding": 1},
    ],
    "activation": "relu",
    "pooling": "AvgPool2d(2, stride=2)",
    "head": "global spatial average, then one linear logit",
    "normalization": None,
    "dropout": None,
    "augmentation": None,
    "pretraining": None,
    "loss": "BCEWithLogitsLoss(reduction='none')",
    "probability": "sigmoid of the logit",
    "ensemble": "arithmetic mean of per-seed sigmoid probabilities",
}


class CompactSpatialCNN(nn.Module):
    """Three convolutional blocks, global average pooling and one logit."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(SIGNED_CHANNELS, 16, kernel_size=5, stride=1, padding=2, bias=True)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=True)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.head = nn.Linear(64, 1, bias=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.pool(F.relu(self.conv1(inputs)))
        hidden = self.pool(F.relu(self.conv2(hidden)))
        hidden = self.pool(F.relu(self.conv3(hidden)))
        pooled = hidden.mean(dim=(2, 3))
        return self.head(pooled).squeeze(1)


def trainable_parameter_count(model: nn.Module | None = None) -> int:
    owned = CompactSpatialCNN() if model is None else model
    return int(sum(parameter.numel() for parameter in owned.parameters() if parameter.requires_grad))


def configure_deterministic_cpu() -> dict[str, object]:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    deterministic = True
    reason = None
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:  # pragma: no cover - depends on the installed build
        deterministic = False
        reason = str(exc)
    return {
        "device": "cpu",
        "precision": "float32",
        "torch_threads": 1,
        "deterministic_algorithms": deterministic,
        "deterministic_failure": reason,
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }


def mps_fallback_enabled() -> bool:
    return os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in {"", "0"}


def resolve_training_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device != "mps":
        raise ValueError(f"unsupported training device: {device}")
    if mps_fallback_enabled():
        raise RuntimeError("MPS CPU fallback must stay disabled")
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("MPS is not available")
    return torch.device("mps")


def configure_training_device(device: str = "cpu") -> dict[str, object]:
    """Configure one-thread float32 execution on the requested device."""

    if device == "cpu":
        return configure_deterministic_cpu()
    resolved = resolve_training_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:  # pragma: no cover - depends on the installed build
        raise RuntimeError(f"deterministic MPS execution is unavailable: {exc}") from exc
    return {
        "device": str(resolved),
        "precision": "float32",
        "torch_threads": 1,
        "deterministic_algorithms": True,
        "deterministic_failure": None,
        "mps_available": True,
        "mps_fallback_enabled": False,
        "cuda_available": bool(torch.cuda.is_available()),
    }


def synchronize_device(device: str | torch.device) -> None:
    resolved = torch.device(device)
    if resolved.type == "mps":
        torch.mps.synchronize()


def _place_batch(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if device.type == "cpu":
        return inputs, targets, weights
    return inputs.to(device), targets.to(device), weights.to(device)


def initialize_model(seed: int) -> CompactSpatialCNN:
    torch.manual_seed(seed)
    model = CompactSpatialCNN()
    model.to(dtype=torch.float32)
    count = trainable_parameter_count(model)
    if count >= MAX_TRAINABLE_PARAMETERS:
        raise RuntimeError(f"spatial CNN has {count} trainable parameters")
    return model


def clone_model(model: CompactSpatialCNN) -> CompactSpatialCNN:
    cloned = CompactSpatialCNN()
    cloned.load_state_dict(model.state_dict())
    cloned.to(dtype=torch.float32)
    return cloned


def state_dict_sha256(model: nn.Module) -> str:
    hasher = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        hasher.update(name.encode("utf-8"))
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def epoch_permutations(keys: Sequence[str], *, seed: int, n_epochs: int = N_EPOCHS) -> list[list[str]]:
    ordered = sorted(keys)
    if len(ordered) != len(set(ordered)):
        raise ValueError("training keys must be unique")
    rng = random.Random(seed)
    permutations = []
    for _ in range(n_epochs):
        epoch_keys = list(ordered)
        rng.shuffle(epoch_keys)
        permutations.append(epoch_keys)
    return permutations


def permutation_sha256(keys: Sequence[str]) -> str:
    encoded = json.dumps(list(keys), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensors_for_method(
    signed_by_key: Mapping[str, np.ndarray],
    keys: Sequence[str],
    *,
    method: str,
) -> np.ndarray:
    stacked = np.stack([np.asarray(signed_by_key[key], dtype=np.float32) for key in keys], axis=0)
    if method == "signed":
        return stacked
    if method == "unsigned":
        return np.stack([unsigned_from_signed(item) for item in stacked], axis=0)
    raise ValueError(f"unknown spatial method: {method}")


@dataclass(frozen=True)
class FitResult:
    model: CompactSpatialCNN
    history: list[dict[str, float | int | bool]]
    init_sha256: str
    epoch_order_sha256: tuple[str, ...]
    n_examples: int
    n_batches: int


def fit_spatial_cnn(
    *,
    signed_by_key: Mapping[str, np.ndarray],
    labels: Mapping[str, bool],
    weights: Mapping[str, float],
    method: str,
    seed: int,
    initial_model: CompactSpatialCNN | None = None,
    epoch_orders: Sequence[Sequence[str]] | None = None,
    device: str = "cpu",
) -> FitResult:
    keys = sorted(signed_by_key)
    if set(keys) != set(labels) or set(keys) != set(weights):
        raise ValueError("fitting tensors, labels and weights must share the same keys")
    if any(weight <= 0.0 or not math.isfinite(weight) for weight in weights.values()):
        raise ValueError("fitting weights must be positive and finite")
    resolved = resolve_training_device(device)
    model = initialize_model(seed) if initial_model is None else clone_model(initial_model)
    init_sha256 = state_dict_sha256(model)
    if resolved.type != "cpu":
        model.to(resolved)
    orders = (
        epoch_permutations(keys, seed=seed)
        if epoch_orders is None
        else [list(order) for order in epoch_orders]
    )
    if len(orders) != N_EPOCHS:
        raise ValueError("training requires one key permutation per epoch")
    for order in orders:
        if sorted(order) != keys:
            raise ValueError("each epoch must use every fitting key once")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    history: list[dict[str, float | int | bool]] = []
    n_batches = 0
    model.train()
    for epoch, order in enumerate(orders, start=1):
        epoch_loss = 0.0
        epoch_examples = 0
        finite_gradients = True
        for start in range(0, len(order), BATCH_SIZE):
            batch_keys = order[start : start + BATCH_SIZE]
            inputs = torch.from_numpy(
                tensors_for_method(signed_by_key, batch_keys, method=method)
            )
            targets = torch.tensor(
                [1.0 if labels[key] else 0.0 for key in batch_keys],
                dtype=torch.float32,
            )
            batch_weights = torch.tensor(
                [float(weights[key]) for key in batch_keys],
                dtype=torch.float32,
            )
            inputs, targets, batch_weights = _place_batch(inputs, targets, batch_weights, resolved)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            per_example = loss_fn(logits, targets)
            loss = torch.mean(batch_weights * per_example)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                    finite_gradients = False
                    raise RuntimeError("nonfinite training gradient")
            optimizer.step()
            detached = loss.detach()
            epoch_loss += float(detached.cpu() if detached.device.type != "cpu" else detached) * len(batch_keys)
            epoch_examples += len(batch_keys)
            n_batches += 1
        history.append(
            {
                "epoch": epoch,
                "mean_weighted_loss": epoch_loss / epoch_examples,
                "n_examples": epoch_examples,
                "finite_gradients": finite_gradients,
            }
        )
    if resolved.type != "cpu":
        model.to("cpu")
    model.eval()
    return FitResult(
        model=model,
        history=history,
        init_sha256=init_sha256,
        epoch_order_sha256=tuple(permutation_sha256(order) for order in orders),
        n_examples=len(keys),
        n_batches=n_batches,
    )


def predict_probabilities(
    model: CompactSpatialCNN,
    signed_by_key: Mapping[str, np.ndarray],
    keys: Sequence[str],
    *,
    method: str,
    batch_size: int = BATCH_SIZE,
    device: str = "cpu",
) -> dict[str, float]:
    resolved = resolve_training_device(device)
    model.eval()
    if resolved.type != "cpu":
        model.to(resolved)
    probabilities: dict[str, float] = {}
    try:
        with torch.no_grad():
            for start in range(0, len(keys), batch_size):
                batch_keys = list(keys[start : start + batch_size])
                inputs = torch.from_numpy(
                    tensors_for_method(signed_by_key, batch_keys, method=method)
                )
                if resolved.type != "cpu":
                    inputs = inputs.to(resolved)
                logits = model(inputs)
                values = torch.sigmoid(logits).cpu().numpy()
                for key, value in zip(batch_keys, values, strict=True):
                    probabilities[key] = float(value)
    finally:
        if resolved.type != "cpu":
            model.to("cpu")
    return probabilities


def mean_seed_probabilities(
    per_seed: Sequence[Mapping[str, float]],
) -> dict[str, float]:
    if not per_seed:
        raise ValueError("ensemble requires at least one seed")
    keys = list(per_seed[0])
    for mapping in per_seed[1:]:
        if set(mapping) != set(keys):
            raise ValueError("seed predictions must share the same keys")
    n = float(len(per_seed))
    return {key: sum(mapping[key] for mapping in per_seed) / n for key in keys}

"""Weighted Brier scores and reliability tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

PROBABILITY_BIN_EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def weighted_mean(values: Mapping[str, float], weights: Mapping[str, float]) -> float:
    total = sum(weights[key] for key in values)
    if total <= 0.0:
        raise ValueError("weights must have a positive sum")
    return sum(weights[key] * values[key] for key in values) / total


def weighted_brier(
    probabilities: Mapping[str, float],
    labels: Mapping[str, float],
    weights: Mapping[str, float],
) -> float:
    keys = list(probabilities)
    if set(keys) != set(labels) or set(keys) != set(weights):
        raise ValueError("Brier inputs must share the same candidate keys")
    errors = {key: (probabilities[key] - labels[key]) ** 2 for key in keys}
    return weighted_mean(errors, weights)


def reliability_table(
    probabilities: Mapping[str, float],
    labels: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    edges: Sequence[float] = PROBABILITY_BIN_EDGES,
) -> list[dict[str, float | int | None]]:
    rows = []
    keys = list(probabilities)
    for index in range(len(edges) - 1):
        low = edges[index]
        high = edges[index + 1]
        last = index == len(edges) - 2
        members = [
            key
            for key in keys
            if (low <= probabilities[key] < high) or (last and probabilities[key] == high)
        ]
        if not members:
            rows.append(
                {
                    "low": low,
                    "high": high,
                    "inclusive_high": last,
                    "n": 0,
                    "weight": 0.0,
                    "mean_probability": None,
                    "mean_label": None,
                }
            )
            continue
        bin_weights = {key: weights[key] for key in members}
        rows.append(
            {
                "low": low,
                "high": high,
                "inclusive_high": last,
                "n": len(members),
                "weight": sum(bin_weights.values()),
                "mean_probability": weighted_mean(
                    {key: probabilities[key] for key in members}, bin_weights
                ),
                "mean_label": weighted_mean(
                    {key: labels[key] for key in members}, bin_weights
                ),
            }
        )
    return rows

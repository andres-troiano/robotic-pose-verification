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


def reliability_with_counts(
    probabilities: Mapping[str, float],
    labels: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    edges: Sequence[float] = PROBABILITY_BIN_EDGES,
) -> list[dict[str, float | int | None]]:
    """Reliability table extended with raw positive counts and raw rates."""

    rows = reliability_table(probabilities, labels, weights, edges=edges)
    for row in rows:
        positives = sum(
            1
            for key, value in probabilities.items()
            if labels[key] > 0.0
            and (
                row["low"] <= value < row["high"]
                or (row["inclusive_high"] and value == row["high"])
            )
        )
        row["n_positive"] = positives
        row["raw_rate"] = positives / row["n"] if row["n"] else None
    return rows


def brier_decomposition(
    probabilities: Mapping[str, float],
    labels: Mapping[str, float],
    weights: Mapping[str, float],
) -> dict[str, float]:
    """Split the weighted Brier score into squared mean error and residual variance."""

    brier = weighted_brier(probabilities, labels, weights)
    mean_prediction = weighted_mean(probabilities, weights)
    prevalence = weighted_mean(labels, weights)
    mean_error = mean_prediction - prevalence
    residual = {
        key: (probabilities[key] - labels[key] - mean_error) ** 2 for key in probabilities
    }
    return {
        "brier": brier,
        "mean_prediction": mean_prediction,
        "prevalence": prevalence,
        "mean_error": mean_error,
        "squared_mean_error": mean_error**2,
        "residual_variance": weighted_mean(residual, weights),
    }

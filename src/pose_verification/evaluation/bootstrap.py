"""Paired physical-scene bootstrap with fixed predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from pose_verification.evaluation.selective import GroupedCoverage


@dataclass(frozen=True)
class TargetSample:
    """Fixed per-view quantities for one target category.

    ``scene`` indexes views. ``candidate_loss`` holds, per method, the mean
    squared error of each contributing view, or NaN for views without valid
    candidates. ``coverage`` holds each method's grouped view scores.
    """

    scene: np.ndarray
    candidate_loss: Mapping[str, np.ndarray]
    coverage: Mapping[str, GroupedCoverage]


def scene_draw_weights(scene: np.ndarray, draws: np.ndarray, include: np.ndarray | None = None) -> np.ndarray:
    """Equal mass per drawn scene, then equal mass per included view within that scene."""

    n_scenes = int(scene.max()) + 1
    multiplicity = np.bincount(draws, minlength=n_scenes).astype(np.float64)
    mask = np.ones(scene.shape, dtype=bool) if include is None else include
    counts = np.bincount(scene[mask], minlength=n_scenes).astype(np.float64)
    active = (counts > 0) & (multiplicity > 0)
    total = multiplicity[active].sum()
    if total == 0:
        return np.zeros(scene.shape)
    per_view = np.zeros(n_scenes)
    per_view[active] = multiplicity[active] / total / counts[active]
    return np.where(mask, per_view[scene], 0.0)


def replicate_contrasts(
    sample: TargetSample,
    draws: np.ndarray,
    comparators: Sequence[str],
    reference: str,
    coverage_target: float,
) -> dict[str, float | None]:
    any_loss = next(iter(sample.candidate_loss.values()))
    contributing = ~np.isnan(any_loss)
    cw = scene_draw_weights(sample.scene, draws, contributing)
    vw = scene_draw_weights(sample.scene, draws)
    result: dict[str, float | None] = {}
    methods = [reference, *comparators]
    brier = {
        m: float(np.dot(cw[contributing], sample.candidate_loss[m][contributing]))
        if cw.sum() > 0
        else None
        for m in methods
    }
    risk = {m: sample.coverage[m].risk(vw, coverage_target) for m in methods}
    for m in comparators:
        result[f"brier/{m}_minus_{reference}"] = (
            None if brier[m] is None or brier[reference] is None else brier[m] - brier[reference]
        )
        result[f"risk_pp/{m}_minus_{reference}"] = (
            None if risk[m] is None or risk[reference] is None else 100.0 * (risk[m] - risk[reference])
        )
    return result


def _interval(values: Sequence[float | None], level: float) -> dict[str, object]:
    supported = np.asarray([v for v in values if v is not None], dtype=np.float64)
    tail = (1.0 - level) / 2.0
    low = high = None
    if supported.size:
        low, high = (float(x) for x in np.quantile(supported, [tail, 1.0 - tail], method="linear"))
    return {
        "low": low,
        "high": high,
        "supported": int(supported.size),
        "unsupported": len(values) - int(supported.size),
    }


def paired_scene_bootstrap(
    samples: Mapping[str, TargetSample],
    *,
    comparators: Sequence[str],
    reference: str,
    coverage_target: float,
    replicates: int,
    seed: int,
    level: float,
) -> dict[str, object]:
    rng = np.random.Generator(np.random.PCG64(seed))
    targets = list(samples)
    n_scenes = {t: int(samples[t].scene.max()) + 1 for t in targets}
    collected: dict[str, dict[str, list[float | None]]] = {t: {} for t in targets}
    aggregate: dict[str, list[float | None]] = {}
    for _ in range(replicates):
        row = {}
        for target in targets:
            draws = rng.integers(0, n_scenes[target], size=n_scenes[target])
            row[target] = replicate_contrasts(
                samples[target], draws, comparators, reference, coverage_target
            )
            for name, value in row[target].items():
                collected[target].setdefault(name, []).append(value)
        for name in row[targets[0]]:
            values = [row[t][name] for t in targets]
            aggregate.setdefault(name, []).append(
                None if any(v is None for v in values) else float(np.mean(values))
            )
    return {
        "replicates": replicates,
        "seed": seed,
        "by_target": {
            t: {name: _interval(values, level) for name, values in collected[t].items()}
            for t in targets
        },
        "mean": {name: _interval(values, level) for name, values in aggregate.items()},
    }


def leave_one_target_out(values: Mapping[str, float | None]) -> dict[str, object]:
    """Range of the equal-weight mean after omitting each target."""

    if any(v is None for v in values.values()) or len(values) < 2:
        return {"means": {}, "low": None, "high": None}
    means = {
        omitted: float(np.mean([v for t, v in values.items() if t != omitted])) for omitted in values
    }
    return {"means": means, "low": min(means.values()), "high": max(means.values())}

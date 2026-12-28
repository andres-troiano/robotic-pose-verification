"""Retrospective risk at a weighted view-coverage target."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def risk_at_weighted_coverage(
    *,
    view_keys: Sequence[str],
    scores: Mapping[str, float | None],
    incorrect: Mapping[str, bool],
    weights: Mapping[str, float],
    target_coverage: float,
) -> dict[str, float | None | bool]:
    """Return selective risk at a weighted coverage, with fractional boundary ties.

    Views without a score cannot be forwarded. Empty views remain in the
    coverage denominator. Risk is undefined when nothing is forwarded.
    """

    if not 0.0 <= target_coverage <= 1.0:
        raise ValueError("target coverage must be between 0 and 1")
    total_weight = sum(weights[key] for key in view_keys)
    if total_weight <= 0.0:
        raise ValueError("view weights must have a positive sum")
    ranked = [
        key
        for key in view_keys
        if scores.get(key) is not None
    ]
    ranked.sort(key=lambda key: (-float(scores[key]), key))
    if target_coverage == 0.0:
        return {
            "target_coverage": target_coverage,
            "attained_coverage": 0.0,
            "risk": None,
            "attainable": True,
            "forwarded_weight": 0.0,
        }

    groups: list[list[str]] = []
    for key in ranked:
        if not groups or scores[groups[-1][0]] != scores[key]:
            groups.append([key])
        else:
            groups[-1].append(key)

    covered = 0.0
    incorrect_weight = 0.0
    forwarded_weight = 0.0
    attainable = True
    for group in groups:
        group_weight = sum(weights[key] for key in group)
        group_coverage = group_weight / total_weight
        if (covered + group_coverage) < target_coverage - 1e-15:
            covered += group_coverage
            forwarded_weight += group_weight
            incorrect_weight += sum(weights[key] for key in group if incorrect[key])
            continue
        remaining = target_coverage - covered
        fraction = 0.0 if group_coverage == 0.0 else remaining / group_coverage
        covered = target_coverage
        forwarded_weight += fraction * group_weight
        incorrect_weight += fraction * sum(weights[key] for key in group if incorrect[key])
        break
    else:
        attainable = covered + 1e-15 >= target_coverage
        if covered < target_coverage:
            attainable = False

    risk = None if forwarded_weight == 0.0 else incorrect_weight / forwarded_weight
    return {
        "target_coverage": target_coverage,
        "attained_coverage": covered if attainable else covered,
        "risk": risk if attainable else None,
        "attainable": attainable,
        "forwarded_weight": forwarded_weight,
        "max_coverage": sum(weights[key] for key in ranked) / total_weight,
    }


class GroupedCoverage:
    """Precomputed score groups for repeated weighted-coverage queries."""

    def __init__(self, scores: Sequence[float | None], incorrect: Sequence[bool]) -> None:
        ranked = [i for i, s in enumerate(scores) if s is not None]
        ranked.sort(key=lambda i: -float(scores[i]))
        self.index = np.asarray(ranked, dtype=np.int64)
        values = np.asarray([float(scores[i]) for i in ranked], dtype=np.float64)
        starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]]) if len(values) else np.zeros(0, int)
        self.starts = starts.astype(np.int64)
        self.incorrect = np.asarray([bool(incorrect[i]) for i in ranked], dtype=np.float64)

    def risk(self, weights, target_coverage: float) -> float | None:
        weights = np.asarray(weights, dtype=np.float64)
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("view weights must have a positive sum")
        if target_coverage == 0.0 or self.index.size == 0:
            return None
        w = weights[self.index]
        group = np.add.reduceat(w, self.starts)
        bad = np.add.reduceat(w * self.incorrect, self.starts)
        cumulative = np.cumsum(group) / total
        hit = np.flatnonzero(cumulative >= target_coverage - 1e-15)
        if hit.size == 0:
            return None
        g = int(hit[0])
        before = float(cumulative[g - 1]) if g else 0.0
        group_coverage = float(group[g]) / total
        fraction = 0.0 if group_coverage == 0.0 else (target_coverage - before) / group_coverage
        forwarded = float(group[:g].sum()) + fraction * float(group[g])
        wrong = float(bad[:g].sum()) + fraction * float(bad[g])
        return None if forwarded == 0.0 else wrong / forwarded


def precision_recall_curve(
    scores: Mapping[str, float],
    labels: Mapping[str, float],
    weights: Mapping[str, float],
) -> list[dict[str, float]]:
    """Weighted precision and recall at each distinct score, grouping ties."""

    keys = list(scores)
    if not keys:
        return []
    s = np.asarray([scores[k] for k in keys], dtype=np.float64)
    y = np.asarray([labels[k] for k in keys], dtype=np.float64)
    w = np.asarray([weights[k] for k in keys], dtype=np.float64)
    positive = float((w * y).sum())
    if positive <= 0.0:
        return []
    order = np.argsort(-s, kind="stable")
    s, y, w = s[order], y[order], w[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    mass = np.cumsum(w)[ends]
    tp = np.cumsum(w * y)[ends]
    return [
        {"score": float(s[e]), "precision": float(t / m), "recall": float(t / positive)}
        for e, t, m in zip(ends, tp, mass, strict=True)
    ]

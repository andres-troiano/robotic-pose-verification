"""Retrospective risk at a weighted view-coverage target."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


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

"""Hierarchical weights for development rates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence


def hierarchical_view_mean(
    values: Mapping[str, float],
    view_category: Mapping[str, str],
    view_scene: Mapping[str, int],
) -> dict[str, object]:
    """Weight views equally within scene, scenes equally, then categories equally."""

    grouped: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    empty_groups: list[str] = []
    for view_key, value in values.items():
        grouped[view_category[view_key]][view_scene[view_key]].append(float(value))
    category_means: dict[str, float | None] = {}
    scene_means: dict[str, dict[str, float]] = {}
    for category, scenes in grouped.items():
        scene_means[category] = {}
        means = []
        for scene, items in sorted(scenes.items()):
            if not items:
                empty_groups.append(f"{category}|{scene}")
                continue
            mean = sum(items) / len(items)
            scene_means[category][str(scene)] = mean
            means.append(mean)
        category_means[category] = (sum(means) / len(means)) if means else None
        if not means:
            empty_groups.append(category)
    present = [value for value in category_means.values() if value is not None]
    overall = (sum(present) / len(present)) if present else None
    return {
        "overall": overall,
        "by_category": category_means,
        "by_scene": scene_means,
        "empty_groups": empty_groups,
        "n_views": len(values),
    }


def hierarchical_candidate_mean(
    candidate_values: Sequence[tuple[str, float]],
    view_category: Mapping[str, str],
    view_scene: Mapping[str, int],
) -> dict[str, object]:
    """Average candidates equally within each contributing view, then apply view weights."""

    by_view: dict[str, list[float]] = defaultdict(list)
    for view_key, value in candidate_values:
        by_view[view_key].append(float(value))
    view_means = {view_key: sum(items) / len(items) for view_key, items in by_view.items()}
    contributing_category = {key: view_category[key] for key in view_means}
    contributing_scene = {key: view_scene[key] for key in view_means}
    summary = hierarchical_view_mean(view_means, contributing_category, contributing_scene)
    missing_views = sorted(set(view_category) - set(view_means))
    summary["views_without_valid_proposals"] = missing_views
    summary["n_candidates"] = len(candidate_values)
    return summary


def hierarchical_view_weights(
    view_keys: Sequence[str],
    view_category: Mapping[str, str],
    view_scene: Mapping[str, int],
) -> dict[str, float]:
    """Equal category, then scene, then view weights that sum to one."""

    grouped: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for view_key in view_keys:
        grouped[view_category[view_key]][view_scene[view_key]].append(view_key)
    if not grouped:
        return {}
    category_share = 1.0 / len(grouped)
    weights: dict[str, float] = {}
    for scenes in grouped.values():
        scene_share = category_share / len(scenes)
        for members in scenes.values():
            view_share = scene_share / len(members)
            for view_key in members:
                weights[view_key] = view_share
    return weights


def hierarchical_candidate_weights(
    candidate_views: Sequence[tuple[str, str]],
    view_category: Mapping[str, str],
    view_scene: Mapping[str, int],
) -> dict[str, float]:
    """Equal category, scene, nonempty view, then candidate weights that sum to one."""

    by_view: dict[str, list[str]] = defaultdict(list)
    for candidate_key, view_key in candidate_views:
        by_view[view_key].append(candidate_key)
    view_weights = hierarchical_view_weights(
        list(by_view),
        {view_key: view_category[view_key] for view_key in by_view},
        {view_key: view_scene[view_key] for view_key in by_view},
    )
    weights: dict[str, float] = {}
    for view_key, members in by_view.items():
        share = view_weights[view_key] / len(members)
        for candidate_key in members:
            weights[candidate_key] = share
    return weights


def rescale_weights_to_mean_one(weights: Mapping[str, float]) -> dict[str, float]:
    if not weights:
        return {}
    mean = sum(weights.values()) / len(weights)
    if mean <= 0.0:
        raise ValueError("weights must have a positive mean")
    return {key: value / mean for key, value in weights.items()}


def binary_rate(flags: Iterable[bool]) -> float | None:
    items = [1.0 if flag else 0.0 for flag in flags]
    if not items:
        return None
    return sum(items) / len(items)

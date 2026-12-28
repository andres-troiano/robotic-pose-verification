"""Evaluation of sealed transfer-fold predictions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from pose_verification.decisions.handoff import deserialize_decisions
from pose_verification.decisions.selection import ViewDecision
from pose_verification.evaluation.bootstrap import (
    TargetSample,
    leave_one_target_out,
    paired_scene_bootstrap,
)
from pose_verification.evaluation.handoffs import (
    CORRECT_HANDOFF,
    OUTCOME_NAMES,
    CandidateReference,
    ViewOutcome,
    evaluate_view_outcomes,
    summarize_outcomes,
)
from pose_verification.evaluation.probabilities import (
    brier_decomposition,
    reliability_with_counts,
    weighted_brier,
    weighted_mean,
)
from pose_verification.evaluation.selective import (
    GroupedCoverage,
    precision_recall_curve,
    risk_at_weighted_coverage,
)
from pose_verification.evaluation.weighting import (
    hierarchical_candidate_weights,
    hierarchical_view_weights,
)
from pose_verification.protocol.sealing import load_sealed_folds
from pose_verification.protocol.specification import (
    DECISION_METHODS,
    EXPLORATORY_METHOD,
    GEAR_SENSITIVITY_LABEL,
    PRIMARY_LABEL,
    PROBABILITY_METHODS,
    SENSITIVITY_LABELS,
    SPATIAL_METHODS,
    fingerprint,
    validate_specification,
)

REFERENCE = "signed"
COMPARATORS = ("geometric_support", "unsigned", "fraction_logistic")


def _outcomes(
    decisions: Sequence[ViewDecision],
    candidates: Sequence[tuple[str, str]],
    labels: Mapping[str, bool],
    views: Sequence[str],
) -> list[ViewOutcome]:
    wanted = set(views)
    references = [
        CandidateReference(key, view, bool(labels[key]), 0.0)
        for key, view in candidates
        if view in wanted
    ]
    return evaluate_view_outcomes(
        [d for d in decisions if d.view_key in wanted], references, list(views)
    )


def _policy_summary(outcomes: Sequence[ViewOutcome], weights: Mapping[str, float]) -> dict[str, object]:
    counts = summarize_outcomes(outcomes)
    total = sum(weights[o.view_key] for o in outcomes)
    mass = {name: 0.0 for name in OUTCOME_NAMES}
    for o in outcomes:
        mass[o.outcome] += weights[o.view_key] / total
    forwarded = sum(weights[o.view_key] for o in outcomes if o.forwarded) / total
    correct = mass[CORRECT_HANDOFF]
    return {
        "raw": dict(counts.__dict__),
        "raw_correct_per_1000_views": 1000.0 * counts.correct_handoffs / counts.views,
        "weighted": {
            **mass,
            "coverage": forwarded,
            "risk": None if forwarded == 0.0 else (forwarded - correct) / forwarded,
            "correct_per_1000_views": 1000.0 * correct,
        },
    }


def _paired(baseline: Sequence[ViewOutcome], challenger: Sequence[ViewOutcome], scene: Mapping[str, int]):
    by_scene: dict[str, dict[str, int]] = defaultdict(lambda: {"corrections": 0, "regressions": 0})
    totals = {"corrections": 0, "regressions": 0}
    for left, right in zip(baseline, challenger, strict=True):
        a, b = left.outcome == CORRECT_HANDOFF, right.outcome == CORRECT_HANDOFF
        kind = "corrections" if b and not a else "regressions" if a and not b else None
        if kind:
            totals[kind] += 1
            by_scene[str(scene[left.view_key])][kind] += 1
    return {**totals, "by_scene": dict(by_scene)}


def _bin_index(value: float, edges: Sequence[float]) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1] or (i == len(edges) - 2 and value == edges[-1]):
            return i
    raise ValueError(f"value {value} lies outside the diagnostic bins")


def _binned(values: Mapping[str, float], edges, probabilities, labels, weights) -> list[dict[str, object]]:
    groups: dict[int, list[str]] = defaultdict(list)
    for key, value in values.items():
        groups[_bin_index(value, edges)].append(key)
    rows = []
    for i in range(len(edges) - 1):
        keys = groups.get(i, [])
        row: dict[str, object] = {"low": edges[i], "high": edges[i + 1], "n": len(keys)}
        if keys:
            w = {k: weights[k] for k in keys}
            y = {k: labels[k] for k in keys}
            row["weight"] = sum(w.values())
            row["prevalence"] = weighted_mean(y, w)
            row["brier"] = {
                m: weighted_brier({k: probabilities[m][k] for k in keys}, y, w) for m in DECISION_METHODS
            }
        rows.append(row)
    return rows


def evaluate_fold(
    specification: Mapping[str, object],
    bundle: Mapping[str, object],
    labels_by_name: Mapping[str, Mapping[str, bool]],
    *,
    visibility: Mapping[str, float] | None = None,
) -> tuple[dict[str, object], TargetSample]:
    evaluation = specification["evaluation"]
    predictions = bundle["predictions"]
    target = predictions["fold"]
    views = [row[0] for row in predictions["views"]]
    category = {row[0]: row[1] for row in predictions["views"]}
    scene = {row[0]: int(row[2]) for row in predictions["views"]}
    valid = [(k, v) for k, v, ok, _off in predictions["candidates"] if ok]
    valid_keys = {k for k, _ in valid}
    required = [PRIMARY_LABEL, *SENSITIVITY_LABELS]
    if target == "gear":
        required.append(GEAR_SENSITIVITY_LABEL)
    for name in required:
        if name not in labels_by_name or not valid_keys <= set(labels_by_name[name]):
            raise ValueError(f"{target} is missing {name} labels")
    labels = labels_by_name[PRIMARY_LABEL]
    decisions = {name: deserialize_decisions(rows) for name, rows in bundle["decisions"].items()}
    probabilities = predictions["probabilities"]
    ranking = predictions["ranking"]

    view_weights = hierarchical_view_weights(views, category, scene)
    cand_weights = hierarchical_candidate_weights(valid, category, scene)
    y = {k: 1.0 if labels[k] else 0.0 for k, _ in valid}
    threshold = evaluation["decisions"]["probability_threshold"]
    q = evaluation["operational"]["coverage_target"]

    quality = {}
    for method in PROBABILITY_METHODS:
        if y:
            quality[method] = {
                **brier_decomposition(probabilities[method], y, cand_weights),
                "reliability": reliability_with_counts(probabilities[method], y, cand_weights),
            }
        else:
            quality[method] = {"brier": None, "reliability": []}
    contrasts = {
        f"{m}_minus_{REFERENCE}": (
            quality[m]["brier"] - quality[REFERENCE]["brier"] if y else None
        )
        for m in COMPARATORS
    }

    outcomes = {name: _outcomes(rows, valid, labels, views) for name, rows in decisions.items()}
    policies = {}
    for name, rows in outcomes.items():
        policies[name] = _policy_summary(rows, view_weights)
        policies[name]["ties"] = sum(d.tie_broken for d in decisions[name])

    coverage, curves, winner_rel, candidate_diag, grouped = {}, {}, {}, {}, {}
    points = evaluation["curves"]["risk_coverage_points"]
    top = evaluation["candidate_diagnostics"]["top_fraction"]
    for method in DECISION_METHODS:
        always = decisions[f"{method}/always_forward"]
        rows = outcomes[f"{method}/always_forward"]
        scores = {
            d.view_key: None if d.winner_key is None else ranking[method][d.winner_key] for d in always
        }
        incorrect = {o.view_key: o.forwarded and o.outcome != CORRECT_HANDOFF for o in rows}
        coverage[method] = risk_at_weighted_coverage(
            view_keys=views, scores=scores, incorrect=incorrect, weights=view_weights, target_coverage=q
        )
        curves[method] = [
            risk_at_weighted_coverage(
                view_keys=views, scores=scores, incorrect=incorrect,
                weights=view_weights, target_coverage=i / points,
            )
            for i in range(points + 1)
        ]
        grouped[method] = GroupedCoverage([scores[v] for v in views], [incorrect[v] for v in views])
        winners = [d for d in always if d.winner_key is not None]
        winner_rel[method] = reliability_with_counts(
            {d.view_key: probabilities[method][d.winner_key] for d in winners},
            {d.view_key: y[d.winner_key] for d in winners},
            {d.view_key: view_weights[d.view_key] for d in winners},
        )
        if y:
            keys = list(y)
            wrong = {k: not labels[k] for k in keys}
            accepted = [k for k in keys if probabilities[method][k] >= threshold]
            surviving = {v for k, v in valid if labels[k] and probabilities[method][k] >= threshold}
            curve = GroupedCoverage([ranking[method][k] for k in keys], [wrong[k] for k in keys])
            w = np.asarray([cand_weights[k] for k in keys])
            candidate_diag[method] = {
                "top_fraction_risk": curve.risk(w, top),
                "risk_coverage": [
                    {"coverage": i / points, "risk": curve.risk(w, i / points)}
                    for i in range(1, points + 1)
                ],
                "precision_recall": precision_recall_curve(ranking[method], y, cand_weights),
                "false_accepts_raw": sum(wrong[k] for k in accepted),
                "false_accepts_per_1000_proposals": 1000.0 * sum(cand_weights[k] for k in accepted if wrong[k]),
                "views_with_surviving_correct_raw": len(surviving),
                "views_with_surviving_correct_weighted": sum(view_weights[v] for v in surviving),
            }

    risk_contrasts = {}
    for m in COMPARATORS:
        a, b = coverage[m]["risk"], coverage[REFERENCE]["risk"]
        risk_contrasts[f"{m}_minus_{REFERENCE}_pp"] = None if a is None or b is None else 100.0 * (a - b)

    reference_rows = outcomes[f"{REFERENCE}/always_forward"]
    paired = {
        f"{REFERENCE}_versus_{m}": _paired(outcomes[f"{m}/always_forward"], reference_rows, scene)
        for m in (*COMPARATORS, EXPLORATORY_METHOD)
    }

    sensitivity = {}
    for name in required[1:]:
        sensitivity[name] = {
            m: _policy_summary(
                _outcomes(decisions[f"{m}/always_forward"], valid, labels_by_name[name], views),
                view_weights,
            )
            for m in (*DECISION_METHODS, EXPLORATORY_METHOD)
        }

    cutoff = evaluation["high_support_slice"]["cutoff"]
    slice_views = [
        d.view_key
        for d in decisions["geometric_support/always_forward"]
        if d.winner_key is not None and ranking["geometric_support"][d.winner_key] >= cutoff
    ]
    high_support: dict[str, object] = {"views": len(slice_views), "methods": {}}
    if slice_views:
        subset = {
            m: _outcomes(decisions[f"{m}/always_forward"], valid, labels, slice_views)
            for m in DECISION_METHODS
        }
        high_support["methods"] = {m: _policy_summary(r, view_weights) for m, r in subset.items()}
        high_support["paired"] = {
            f"{REFERENCE}_versus_{m}": _paired(subset[m], subset[REFERENCE], scene) for m in COMPARATORS
        }

    evidence = predictions["evidence"]
    bins = {
        attr: _binned({k: e[attr] for k, e in evidence.items()}, edges, probabilities, y, cand_weights)
        for attr, edges in evaluation["diagnostic_bins"]["edges"].items()
    }
    if visibility is not None:
        bins["annotation_visibility"] = _binned(
            {k: visibility[k] for k in y},
            evaluation["diagnostic_bins"]["annotation_visibility"]["edges"],
            probabilities, y, cand_weights,
        )

    seeds = {}
    for m in SPATIAL_METHODS:
        seeds[m] = {
            s: weighted_brier(values, y, cand_weights) if y else None
            for s, values in predictions["seed_probabilities"][m].items()
        }

    base = outcomes["geometric_support/always_forward"]
    result = {
        "target": target,
        "n_views": len(views),
        "n_valid_candidates": len(valid),
        "n_invalid_candidates": sum(1 for row in predictions["candidates"] if not row[2]),
        "n_off_image": sum(1 for row in predictions["candidates"] if row[3]),
        "availability": {
            "valid_raw": sum(o.available for o in base),
            "eligible_raw": sum(o.eligible_available for o in base),
            "valid_weighted": sum(view_weights[o.view_key] for o in base if o.available),
            "eligible_weighted": sum(view_weights[o.view_key] for o in base if o.eligible_available),
        },
        "probability_quality": quality,
        "contrasts": contrasts,
        "policies": policies,
        "coverage": coverage,
        "risk_contrasts": risk_contrasts,
        "risk_coverage_curves": curves,
        "winner_reliability": winner_rel,
        "candidate_diagnostics": candidate_diag,
        "paired": paired,
        "sensitivity": sensitivity,
        "high_support_slice": high_support,
        "diagnostic_bins": bins,
        "seed_brier": seeds,
    }

    position = {v: i for i, v in enumerate(views)}
    scene_ids = {s: i for i, s in enumerate(sorted(set(scene.values())))}
    members: dict[str, list[str]] = defaultdict(list)
    for k, v in valid:
        members[v].append(k)
    loss = {}
    for m in DECISION_METHODS:
        arr = np.full(len(views), np.nan)
        for v, keys in members.items():
            arr[position[v]] = np.mean([(probabilities[m][k] - y[k]) ** 2 for k in keys])
        loss[m] = arr
    sample = TargetSample(
        scene=np.asarray([scene_ids[scene[v]] for v in views]),
        candidate_loss=loss,
        coverage=grouped,
    )
    return result, sample


def _mean_if_supported(values: Mapping[str, float | None]) -> float | None:
    if any(v is None for v in values.values()):
        return None
    return float(np.mean(list(values.values())))


def evaluate_sealed_transfer(
    run_dir: Path,
    specification: Mapping[str, object],
    load_labels: Callable[[str], Mapping[str, Mapping[str, bool]]],
    *,
    load_visibility: Callable[[str], Mapping[str, float]] | None = None,
) -> dict[str, object]:
    """Evaluate all folds after verifying that every fold is sealed."""

    settings = validate_specification(specification)
    bundles = load_sealed_folds(run_dir, settings)
    results, samples = {}, {}
    for target, bundle in bundles.items():
        visibility = None if load_visibility is None else load_visibility(target)
        results[target], samples[target] = evaluate_fold(
            settings, bundle, load_labels(target), visibility=visibility
        )
    uncertainty = settings["uncertainty"]
    aggregate = {}
    for family in ("contrasts", "risk_contrasts"):
        for name in next(iter(results.values()))[family]:
            values = {t: r[family][name] for t, r in results.items()}
            aggregate[f"{family}/{name}"] = {
                "mean": _mean_if_supported(values),
                "supported_targets": sum(v is not None for v in values.values()),
                "leave_one_target_out": leave_one_target_out(values),
            }
    return {
        "specification_fingerprint": fingerprint(settings),
        "targets": results,
        "aggregate": aggregate,
        "bootstrap": paired_scene_bootstrap(
            samples,
            comparators=COMPARATORS,
            reference=REFERENCE,
            coverage_target=settings["evaluation"]["operational"]["coverage_target"],
            replicates=uncertainty["replicates"],
            seed=uncertainty["seed"],
            level=uncertainty["interval"]["level"],
        ),
    }

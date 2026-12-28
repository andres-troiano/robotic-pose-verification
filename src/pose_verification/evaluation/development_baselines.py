"""Fit and evaluate locked development transfer baselines."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import json
from pathlib import Path

from pose_verification.datasets.cohort import (
    load_cache_status,
    load_cohort_references,
    load_model_tables,
)
from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    ViewDecision,
    select_view_decisions,
)
from pose_verification.evaluation.eligibility import candidate_is_rank_eligible
from pose_verification.evaluation.handoffs import (
    CORRECT_HANDOFF,
    CandidateReference,
    evaluate_view_outcomes,
    operational_references,
    summarize_outcomes,
)
from pose_verification.evaluation.probabilities import (
    PROBABILITY_BIN_EDGES,
    reliability_table,
    weighted_brier,
    weighted_mean,
)
from pose_verification.evaluation.selective import risk_at_weighted_coverage
from pose_verification.evaluation.weighting import (
    hierarchical_candidate_weights,
    hierarchical_view_weights,
    rescale_weights_to_mean_one,
)
from pose_verification.models.baselines import (
    MODEL_SETTINGS,
    PROBABILITY_THRESHOLD,
    FittedConstant,
    FittedIsotonic,
    FittedLogistic,
    fit_constant,
    fit_fraction_logistic,
    fit_isotonic_support,
    probabilities_by_key,
)
from pose_verification.models.features import (
    FEATURE_CONTRACT,
    agreement_given_valid,
    fitting_feature_rows,
    fraction_features,
)

DIRECTIONS = (
    ("tube_fitting", "zigzag"),
    ("zigzag", "tube_fitting"),
)
SUPPORT_ILLUSTRATION = 0.70
COVERAGE_TARGET = 0.80
LABEL_FIELD = "label_10pct"


def lock_development_comparison(
    *,
    cohort_dir: Path,
    output_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    manifest, candidates, views = load_model_tables(
        cohort_dir, camera_policy=camera_policy
    )
    cache_status = load_cache_status(cohort_dir, candidates)
    features = fitting_feature_rows(candidates, cache_status)
    splits = {}
    for train_category, target_category in DIRECTIONS:
        splits[f"{train_category}_to_{target_category}"] = {
            "train_category": train_category,
            "target_category": target_category,
            "train_view_keys": [
                row["view_key"] for row in views if row["category"] == train_category
            ],
            "target_view_keys": [
                row["view_key"] for row in views if row["category"] == target_category
            ],
            "train_candidate_keys": [
                item.candidate_key
                for item in features
                if _category(item.view_key) == train_category
            ],
            "target_candidate_keys": [
                item.candidate_key
                for item in features
                if _category(item.view_key) == target_category
            ],
        }
        _assert_split_isolation(splits[f"{train_category}_to_{target_category}"], views)
    locked = {
        "schema": "development_comparison_v1",
        "camera_policy": camera_policy,
        "cohort_dir": str(cohort_dir),
        "cohort_fingerprint": manifest["fingerprint"],
        "feature_contract": {
            "names": list(FEATURE_CONTRACT["names"]),
            "omitted_reference": FEATURE_CONTRACT["omitted_reference"],
            "denominator": FEATURE_CONTRACT["denominator"],
            "forbidden": list(FEATURE_CONTRACT["forbidden"]),
        },
        "model_settings": MODEL_SETTINGS,
        "tie_break_seed": TIE_BREAK_SEED,
        "tie_implementation": (
            "exact within-view score ties use a seeded permutation of unique "
            "candidate keys, independent of labels and generator order"
        ),
        "weights": {
            "candidate": (
                "equal category, then scene, then nonempty contributing view, "
                "then candidate; renormalized after eligibility exclusions"
            ),
            "view": "equal category, then scene, then admitted view",
            "logistic": "candidate weights rescaled to mean one",
        },
        "evaluation": {
            "label": "inclusive 10% of diameter maximum symmetry-aware displacement",
            "probability_threshold": PROBABILITY_THRESHOLD,
            "coverage_target": COVERAGE_TARGET,
            "probability_bin_edges": list(PROBABILITY_BIN_EDGES),
            "raw_support_illustration": SUPPORT_ILLUSTRATION,
            "directions": [
                {"train": train, "target": target} for train, target in DIRECTIONS
            ],
        },
        "splits": splits,
        "n_fitting_keys": len(features),
        "n_admitted_views": len(views),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "locked_config.json").write_text(
        json.dumps(locked, indent=2) + "\n",
        encoding="utf-8",
    )
    return locked


def run_locked_development_baselines(
    *,
    cohort_dir: Path,
    output_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    locked_path = output_dir / "locked_config.json"
    if not locked_path.is_file():
        raise ValueError("lock the development comparison before fitting")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    manifest, candidates, views = load_model_tables(
        cohort_dir, camera_policy=camera_policy
    )
    if locked["cohort_fingerprint"] != manifest["fingerprint"]:
        raise ValueError("cohort fingerprint does not match the locked comparison")
    if locked["camera_policy"] != camera_policy:
        raise ValueError("locked camera policy does not match the requested policy")

    cache_status = load_cache_status(cohort_dir, candidates)
    features = fitting_feature_rows(candidates, cache_status)
    feature_by_key = {item.candidate_key: item for item in features}

    references = load_cohort_references(cohort_dir)
    labels = _operational_labels(candidates, references)

    fitted = {}
    frozen_directions = {}
    for train_category, target_category in DIRECTIONS:
        name = f"{train_category}_to_{target_category}"
        direction_dir = output_dir / name
        direction_dir.mkdir(parents=True, exist_ok=True)
        train_labels = {
            key: value
            for key, value in labels.items()
            if key in feature_by_key
            and _category(feature_by_key[key].view_key) == train_category
        }
        fitted[name], frozen_directions[name] = _fit_and_freeze_direction(
            train_category=train_category,
            target_category=target_category,
            candidates=candidates,
            views=views,
            feature_by_key=feature_by_key,
            train_labels=train_labels,
            output_dir=direction_dir,
        )

    always_forward = _always_forward_reconciliation(candidates, views, labels)
    (output_dir / "always_forward_reconciliation.json").write_text(
        json.dumps(always_forward, indent=2) + "\n",
        encoding="utf-8",
    )
    direction_results = {}
    for train_category, target_category in DIRECTIONS:
        name = f"{train_category}_to_{target_category}"
        direction_dir = output_dir / name
        direction_dir.mkdir(parents=True, exist_ok=True)
        direction_results[name] = _evaluate_direction(
            fitted=fitted[name],
            frozen=frozen_directions[name],
            train_category=train_category,
            target_category=target_category,
            candidates=candidates,
            views=views,
            feature_by_key=feature_by_key,
            labels=labels,
            output_dir=direction_dir,
        )
    summary = {
        "cohort_fingerprint": manifest["fingerprint"],
        "camera_policy": camera_policy,
        "always_forward_reconciliation": always_forward,
        "directions": direction_results,
        "equal_direction_mean": _equal_direction_mean(direction_results),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _fit_and_freeze_direction(
    *,
    train_category: str,
    target_category: str,
    candidates: Sequence[dict[str, str]],
    views: Sequence[dict[str, str]],
    feature_by_key: Mapping[str, object],
    train_labels: Mapping[str, bool],
    output_dir: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    train_views = [row for row in views if row["category"] == train_category]
    target_views = [row for row in views if row["category"] == target_category]
    train_features = [
        feature_by_key[key]
        for key in feature_by_key
        if _category(feature_by_key[key].view_key) == train_category
    ]
    target_features = [
        feature_by_key[key]
        for key in feature_by_key
        if _category(feature_by_key[key].view_key) == target_category
    ]
    train_weights = hierarchical_candidate_weights(
        [(item.candidate_key, item.view_key) for item in train_features],
        {row["view_key"]: row["category"] for row in train_views},
        {row["view_key"]: int(row["scene"]) for row in train_views},
    )
    labels = [1.0 if train_labels[item.candidate_key] else 0.0 for item in train_features]
    train_weight_values = [train_weights[item.candidate_key] for item in train_features]
    constant = fit_constant(labels, train_weight_values)
    isotonic = fit_isotonic_support(
        [item.support for item in train_features],
        labels,
        train_weight_values,
    )
    logistic_weights = rescale_weights_to_mean_one(train_weights)
    logistic = fit_fraction_logistic(
        train_features,
        labels,
        [logistic_weights[item.candidate_key] for item in train_features],
    )
    _write_models(output_dir, constant, isotonic, logistic, train_category)

    target_keys = [item.candidate_key for item in target_features]
    frozen_probabilities = {
        "constant": probabilities_by_key(target_keys, constant.predict(len(target_keys))),
        "geometric_support": probabilities_by_key(
            target_keys, isotonic.predict([item.support for item in target_features])
        ),
        "fraction_logistic": probabilities_by_key(
            target_keys, logistic.predict(target_features)
        ),
    }
    ranking_scores = {
        "geometric_support": {
            item.candidate_key: item.support for item in target_features
        },
        "fraction_logistic": frozen_probabilities["fraction_logistic"],
        "agreement_given_valid": {
            item.candidate_key: agreement_given_valid(item) for item in target_features
        },
        "support": {item.candidate_key: item.support for item in target_features},
    }
    decisions = _freeze_decisions(
        candidates=candidates,
        views=target_views,
        feature_by_key=feature_by_key,
        probabilities=frozen_probabilities,
        ranking_scores=ranking_scores,
    )
    _write_frozen_predictions(
        output_dir, frozen_probabilities, decisions, ranking_scores
    )
    fitted = {
        "constant": constant,
        "isotonic": isotonic,
        "logistic": logistic,
        "train_features": train_features,
        "target_features": target_features,
        "train_views": train_views,
        "target_views": target_views,
        "train_weights": train_weights,
        "train_prevalence": weighted_mean(
            {
                item.candidate_key: 1.0 if train_labels[item.candidate_key] else 0.0
                for item in train_features
            },
            train_weights,
        ),
    }
    frozen = {
        "probabilities": frozen_probabilities,
        "ranking_scores": ranking_scores,
        "decisions": decisions,
    }
    return fitted, frozen


def _evaluate_direction(
    *,
    fitted: Mapping[str, object],
    frozen: Mapping[str, object],
    train_category: str,
    target_category: str,
    candidates: Sequence[dict[str, str]],
    views: Sequence[dict[str, str]],
    feature_by_key: Mapping[str, object],
    labels: Mapping[str, bool],
    output_dir: Path,
) -> dict[str, object]:
    del views, feature_by_key
    train_features = fitted["train_features"]
    target_features = fitted["target_features"]
    train_views = fitted["train_views"]
    target_views = fitted["target_views"]
    train_weights = fitted["train_weights"]
    isotonic = fitted["isotonic"]
    logistic = fitted["logistic"]
    constant = fitted["constant"]
    frozen_probabilities = frozen["probabilities"]
    ranking_scores = frozen["ranking_scores"]
    decisions = frozen["decisions"]
    target_labels = {
        item.candidate_key: 1.0 if labels[item.candidate_key] else 0.0
        for item in target_features
    }
    target_weights = hierarchical_candidate_weights(
        [(item.candidate_key, item.view_key) for item in target_features],
        {row["view_key"]: row["category"] for row in target_views},
        {row["view_key"]: int(row["scene"]) for row in target_views},
    )
    probability_quality = {}
    for method in ("constant", "geometric_support", "fraction_logistic"):
        probability_quality[method] = {
            "brier": weighted_brier(
                frozen_probabilities[method], target_labels, target_weights
            ),
            "mean_prediction": weighted_mean(
                frozen_probabilities[method], target_weights
            ),
            "reliability": reliability_table(
                frozen_probabilities[method], target_labels, target_weights
            ),
        }
    probability_quality["train_prevalence"] = fitted["train_prevalence"]
    probability_quality["target_prevalence"] = weighted_mean(
        target_labels, target_weights
    )
    probability_quality["geometric_support_clipping"] = {
        "support_min": isotonic.support_min,
        "support_max": isotonic.support_max,
        "probability_min": isotonic.probability_min,
        "probability_max": isotonic.probability_max,
        "n_target_below_train_support": sum(
            item.support < isotonic.support_min for item in target_features
        ),
        "n_target_above_train_support": sum(
            item.support > isotonic.support_max for item in target_features
        ),
    }
    decision_metrics = _evaluate_frozen_decisions(
        decisions=decisions,
        candidates=candidates,
        views=target_views,
        labels=labels,
        ranking_scores=ranking_scores,
        probabilities=frozen_probabilities,
    )
    payload = {
        "train_category": train_category,
        "target_category": target_category,
        "n_train_views": len(train_views),
        "n_target_views": len(target_views),
        "n_train_candidates": len(train_features),
        "n_target_candidates": len(target_features),
        "logistic": {
            "intercept": logistic.intercept,
            "coefficients": logistic.coefficients,
            "n_iter": logistic.n_iter,
        },
        "constant_prevalence": constant.prevalence,
        "probability_quality": probability_quality,
        "decisions": decision_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def _freeze_decisions(
    *,
    candidates: Sequence[dict[str, str]],
    views: Sequence[dict[str, str]],
    feature_by_key: Mapping[str, object],
    probabilities: Mapping[str, Mapping[str, float]],
    ranking_scores: Mapping[str, Mapping[str, float | None]],
) -> dict[str, list[ViewDecision]]:
    inventory = [row["view_key"] for row in views]
    by_view = defaultdict(list)
    for row in candidates:
        if row["view_key"] in set(inventory):
            by_view[row["view_key"]].append(row)

    def scores_for(method: str, probability_threshold: float | None, use_probability: bool):
        scored = []
        for view_key in inventory:
            for row in by_view[view_key]:
                eligible = candidate_is_rank_eligible(row)
                key = row["candidate_key"]
                if method == "agreement_given_valid":
                    value = ranking_scores[method].get(key)
                    eligible = bool(eligible and value is not None)
                    score = 0.0 if value is None else float(value)
                elif use_probability:
                    score = float(probabilities[method].get(key, 0.0))
                    if key not in feature_by_key:
                        eligible = False
                        score = 0.0
                else:
                    score = float(ranking_scores[method].get(key, 0.0) or 0.0)
                    if key not in feature_by_key and row.get("off_image") != "True":
                        if row.get("valid_transform") == "True" and row.get("eligible") == "True":
                            score = float(row["support"])
                scored.append(
                    CandidateScore(
                        candidate_key=key,
                        view_key=view_key,
                        score=score,
                        eligible=eligible,
                    )
                )
        return select_view_decisions(
            scored,
            inventory,
            threshold=probability_threshold,
            seed=TIE_BREAK_SEED,
        )

    frozen = {
        "support_always_forward": scores_for("support", None, False),
        "support_raw_0.70": scores_for("support", SUPPORT_ILLUSTRATION, False),
        "geometric_always_forward": scores_for("geometric_support", None, False),
        "agreement_given_valid_always_forward": scores_for(
            "agreement_given_valid", None, False
        ),
        "fraction_always_forward": scores_for("fraction_logistic", None, True),
    }
    g_winners = {
        decision.view_key: decision for decision in frozen["geometric_always_forward"]
    }
    f_winners = {
        decision.view_key: decision for decision in frozen["fraction_always_forward"]
    }
    frozen["geometric_probability_0.90"] = _threshold_frozen_winners(
        g_winners,
        inventory,
        probabilities["geometric_support"],
        PROBABILITY_THRESHOLD,
    )
    frozen["fraction_probability_0.90"] = _threshold_frozen_winners(
        f_winners,
        inventory,
        probabilities["fraction_logistic"],
        PROBABILITY_THRESHOLD,
    )
    return frozen


def _threshold_frozen_winners(
    winners: Mapping[str, ViewDecision],
    inventory: Sequence[str],
    probabilities: Mapping[str, float],
    threshold: float,
) -> list[ViewDecision]:
    decided = []
    for view_key in inventory:
        decision = winners[view_key]
        probability = (
            None
            if decision.winner_key is None
            else probabilities.get(decision.winner_key)
        )
        forwarded = bool(
            decision.winner_key is not None
            and probability is not None
            and probability >= threshold
        )
        decided.append(
            ViewDecision(
                view_key=view_key,
                winner_key=decision.winner_key,
                winner_score=probability,
                forwarded=forwarded,
                candidate_count=decision.candidate_count,
                eligible_count=decision.eligible_count,
                empty=decision.empty,
                all_ineligible=decision.all_ineligible,
                tie_broken=decision.tie_broken,
                ranked_eligible_keys=decision.ranked_eligible_keys,
            )
        )
    return decided


def _evaluate_frozen_decisions(
    *,
    decisions: Mapping[str, Sequence[ViewDecision]],
    candidates: Sequence[dict[str, str]],
    views: Sequence[dict[str, str]],
    labels: Mapping[str, bool],
    ranking_scores: Mapping[str, Mapping[str, float | None]],
    probabilities: Mapping[str, Mapping[str, float]],
) -> dict[str, object]:
    inventory = [row["view_key"] for row in views]
    valid_keys = {
        row["candidate_key"]
        for row in candidates
        if row.get("valid_transform") == "True" and row["view_key"] in set(inventory)
    }
    references = operational_references(
        [
            CandidateReference(
                candidate_key=row["candidate_key"],
                view_key=row["view_key"],
                valid=bool(labels.get(row["candidate_key"], False)),
                displacement_mm=0.0,
            )
            for row in candidates
            if row["view_key"] in set(inventory)
        ],
        valid_keys,
    )
    view_category = {row["view_key"]: row["category"] for row in views}
    view_scene = {row["view_key"]: int(row["scene"]) for row in views}
    view_weights = hierarchical_view_weights(inventory, view_category, view_scene)
    valid_available = {
        view_key: any(
            reference.valid and reference.view_key == view_key for reference in references
        )
        for view_key in inventory
    }
    eligible_available = {}
    for view_key in inventory:
        eligible_keys = {
            row["candidate_key"]
            for row in candidates
            if row["view_key"] == view_key and candidate_is_rank_eligible(row)
        }
        eligible_available[view_key] = any(
            reference.valid and reference.candidate_key in eligible_keys
            for reference in references
        )
    outcomes = {}
    raw_counts = {}
    for name, frozen in decisions.items():
        view_outcomes = evaluate_view_outcomes(frozen, references, inventory)
        summary = summarize_outcomes(view_outcomes)
        raw_counts[name] = {
            "correct_handoffs": summary.correct_handoffs,
            "incorrect_handoff_valid_alternative": summary.incorrect_handoff_valid_alternative,
            "incorrect_handoff_no_valid_option": summary.incorrect_handoff_no_valid_option,
            "avoidable_abstentions": summary.avoidable_abstentions,
            "abstentions_without_valid_option": summary.abstentions_without_valid_option,
            "coverage": summary.coverage,
            "risk": summary.selective_risk,
            "correct_per_1000_views": (
                1000.0 * summary.correct_handoffs / summary.views if summary.views else 0.0
            ),
            "views_with_valid_option": summary.views_with_valid_option,
            "eligible_views_with_valid_option": summary.eligible_views_with_valid_option,
        }
        weighted = hierarchical_view_weights(inventory, view_category, view_scene)
        outcomes[name] = {
            "raw": raw_counts[name],
            "weighted_coverage": sum(
                weighted[item.view_key] for item in view_outcomes if item.forwarded
            ),
            "weighted_correct": sum(
                weighted[item.view_key]
                for item in view_outcomes
                if item.outcome == CORRECT_HANDOFF
            ),
            "weighted_risk": _weighted_risk(view_outcomes, weighted),
        }

    coverage = {}
    geometric_scores = {
        decision.view_key: (
            None
            if decision.winner_key is None
            else ranking_scores["geometric_support"][decision.winner_key]
        )
        for decision in decisions["geometric_always_forward"]
    }
    fraction_scores = {
        decision.view_key: (
            None
            if decision.winner_key is None
            else probabilities["fraction_logistic"][decision.winner_key]
        )
        for decision in decisions["fraction_always_forward"]
    }
    geometric_incorrect = {
        outcome.view_key: outcome.forwarded and outcome.outcome != CORRECT_HANDOFF
        for outcome in evaluate_view_outcomes(
            decisions["geometric_always_forward"], references, inventory
        )
    }
    fraction_incorrect = {
        outcome.view_key: outcome.forwarded and outcome.outcome != CORRECT_HANDOFF
        for outcome in evaluate_view_outcomes(
            decisions["fraction_always_forward"], references, inventory
        )
    }
    coverage["geometric_support"] = risk_at_weighted_coverage(
        view_keys=inventory,
        scores=geometric_scores,
        incorrect=geometric_incorrect,
        weights=view_weights,
        target_coverage=COVERAGE_TARGET,
    )
    coverage["fraction_logistic"] = risk_at_weighted_coverage(
        view_keys=inventory,
        scores=fraction_scores,
        incorrect=fraction_incorrect,
        weights=view_weights,
        target_coverage=COVERAGE_TARGET,
    )
    paired = {
        "fraction_versus_geometric": _paired_comparison(
            evaluate_view_outcomes(
                decisions["geometric_always_forward"], references, inventory
            ),
            evaluate_view_outcomes(
                decisions["fraction_always_forward"], references, inventory
            ),
            views,
        ),
        "agreement_given_valid_versus_support": _paired_comparison(
            evaluate_view_outcomes(
                decisions["support_always_forward"], references, inventory
            ),
            evaluate_view_outcomes(
                decisions["agreement_given_valid_always_forward"], references, inventory
            ),
            views,
        ),
        "geometric_threshold_versus_always_forward": _paired_comparison(
            evaluate_view_outcomes(
                decisions["geometric_always_forward"], references, inventory
            ),
            evaluate_view_outcomes(
                decisions["geometric_probability_0.90"], references, inventory
            ),
            views,
        ),
        "fraction_threshold_versus_always_forward": _paired_comparison(
            evaluate_view_outcomes(
                decisions["fraction_always_forward"], references, inventory
            ),
            evaluate_view_outcomes(
                decisions["fraction_probability_0.90"], references, inventory
            ),
            views,
        ),
    }
    return {
        "availability": {
            "valid_option_views": sum(valid_available.values()),
            "eligible_option_views": sum(eligible_available.values()),
        },
        "policies": outcomes,
        "coverage_0.80": coverage,
        "paired": paired,
        "raw_support_illustration": outcomes["support_raw_0.70"],
    }


def _always_forward_reconciliation(candidates, views, labels) -> dict[str, object]:
    inventory = [row["view_key"] for row in views]
    valid_keys = {
        row["candidate_key"]
        for row in candidates
        if row.get("valid_transform") == "True"
    }
    references = operational_references(
        [
            CandidateReference(
                candidate_key=row["candidate_key"],
                view_key=row["view_key"],
                valid=bool(labels.get(row["candidate_key"], False)),
                displacement_mm=0.0,
            )
            for row in candidates
        ],
        valid_keys,
    )
    support_scores = []
    av_scores = []
    for row in candidates:
        eligible = candidate_is_rank_eligible(row)
        support = 0.0 if row.get("support") in ("", None) else float(row["support"])
        support_scores.append(
            CandidateScore(row["candidate_key"], row["view_key"], support, eligible)
        )
        av = None
        if eligible and row.get("valid_returns") not in ("", None):
            valid_returns = int(float(row["valid_returns"]))
            if valid_returns > 0:
                av = float(row["agreement"]) / valid_returns
        av_scores.append(
            CandidateScore(
                row["candidate_key"],
                row["view_key"],
                0.0 if av is None else av,
                bool(eligible and av is not None),
            )
        )
    support_decisions = select_view_decisions(
        support_scores, inventory, threshold=None, seed=TIE_BREAK_SEED
    )
    av_decisions = select_view_decisions(
        av_scores, inventory, threshold=None, seed=TIE_BREAK_SEED
    )
    support_outcomes = evaluate_view_outcomes(support_decisions, references, inventory)
    av_outcomes = evaluate_view_outcomes(av_decisions, references, inventory)
    support_summary = summarize_outcomes(support_outcomes)
    av_summary = summarize_outcomes(av_outcomes)
    corrections = sum(
        (not left.outcome == CORRECT_HANDOFF) and right.outcome == CORRECT_HANDOFF
        for left, right in zip(support_outcomes, av_outcomes, strict=True)
    )
    regressions = sum(
        left.outcome == CORRECT_HANDOFF and right.outcome != CORRECT_HANDOFF
        for left, right in zip(support_outcomes, av_outcomes, strict=True)
    )
    by_category = {}
    for category in ("tube_fitting", "zigzag"):
        subset = [
            outcome
            for outcome, view in zip(support_outcomes, views, strict=True)
            if view["category"] == category
        ]
        counts = Counter(item.outcome for item in subset)
        by_category[category] = dict(counts)
        by_category[category]["views"] = len(subset)
    return {
        "support": {
            "correct_handoffs": support_summary.correct_handoffs,
            "incorrect_handoff_valid_alternative": support_summary.incorrect_handoff_valid_alternative,
            "incorrect_handoff_no_valid_option": support_summary.incorrect_handoff_no_valid_option,
            "abstentions": support_summary.avoidable_abstentions
            + support_summary.abstentions_without_valid_option,
            "views_with_valid_option": support_summary.views_with_valid_option,
            "by_category": by_category,
        },
        "agreement_given_valid": {
            "correct_handoffs": av_summary.correct_handoffs,
            "corrections_versus_support": corrections,
            "regressions_versus_support": regressions,
        },
    }


def _paired_comparison(baseline, challenger, views) -> dict[str, object]:
    corrections = 0
    regressions = 0
    abstention_transitions = Counter()
    by_scene: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    view_meta = {row["view_key"]: row for row in views}
    for left, right in zip(baseline, challenger, strict=True):
        meta = view_meta[left.view_key]
        scene_key = f"{meta['category']}|{meta['scene']}"
        left_correct = left.outcome == CORRECT_HANDOFF
        right_correct = right.outcome == CORRECT_HANDOFF
        if (not left_correct) and right_correct:
            corrections += 1
            by_scene[scene_key]["corrections"] += 1
            by_category[meta["category"]]["corrections"] += 1
        if left_correct and (not right_correct):
            regressions += 1
            by_scene[scene_key]["regressions"] += 1
            by_category[meta["category"]]["regressions"] += 1
        if left.forwarded != right.forwarded:
            abstention_transitions[f"{left.forwarded}->{right.forwarded}"] += 1
            by_scene[scene_key]["abstention_transitions"] += 1
    return {
        "corrections": corrections,
        "regressions": regressions,
        "abstention_transitions": dict(abstention_transitions),
        "by_scene": {key: dict(value) for key, value in sorted(by_scene.items())},
        "by_category": {key: dict(value) for key, value in sorted(by_category.items())},
    }


def _weighted_risk(outcomes, weights) -> float | None:
    forwarded = [item for item in outcomes if item.forwarded]
    mass = sum(weights[item.view_key] for item in forwarded)
    if mass == 0.0:
        return None
    incorrect = sum(
        weights[item.view_key]
        for item in forwarded
        if item.outcome != CORRECT_HANDOFF
    )
    return incorrect / mass


def _write_models(output_dir, constant, isotonic, logistic, train_category) -> None:
    payload = {
        "train_category": train_category,
        "constant": {"prevalence": constant.prevalence},
        "geometric_support": {
            "support_min": isotonic.support_min,
            "support_max": isotonic.support_max,
            "probability_min": isotonic.probability_min,
            "probability_max": isotonic.probability_max,
            "x_thresholds": [float(value) for value in isotonic.model.X_thresholds_],
            "y_thresholds": [float(value) for value in isotonic.model.y_thresholds_],
        },
        "fraction_logistic": {
            "intercept": logistic.intercept,
            "coefficients": logistic.coefficients,
            "n_iter": logistic.n_iter,
            "settings": MODEL_SETTINGS["fraction_logistic"],
        },
    }
    (output_dir / "models.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_frozen_predictions(output_dir, frozen, decisions, ranking_scores) -> None:
    (output_dir / "predictions.json").write_text(
        json.dumps(frozen, indent=2) + "\n",
        encoding="utf-8",
    )
    serializable = {
        name: [
            {
                "view_key": item.view_key,
                "winner_key": item.winner_key,
                "winner_score": item.winner_score,
                "forwarded": item.forwarded,
                "empty": item.empty,
                "all_ineligible": item.all_ineligible,
                "tie_broken": item.tie_broken,
                "ranked_eligible_keys": list(item.ranked_eligible_keys),
            }
            for item in items
        ]
        for name, items in decisions.items()
    }
    (output_dir / "decisions.json").write_text(
        json.dumps(serializable, indent=2) + "\n",
        encoding="utf-8",
    )
    ranking_payload = {
        method: {key: value for key, value in scores.items()}
        for method, scores in ranking_scores.items()
    }
    (output_dir / "ranking_scores.json").write_text(
        json.dumps(ranking_payload, indent=2) + "\n",
        encoding="utf-8",
    )


def _operational_labels(candidates, references) -> dict[str, bool]:
    reference_by_key = {row["candidate_key"]: row for row in references}
    labels = {}
    for row in candidates:
        reference = reference_by_key[row["candidate_key"]]
        labels[row["candidate_key"]] = (
            row.get("valid_transform") == "True"
            and reference.get(LABEL_FIELD) == "True"
        )
    return labels


def _assert_split_isolation(split: Mapping[str, object], views: Sequence[Mapping[str, str]]) -> None:
    train_views = set(split["train_view_keys"])
    target_views = set(split["target_view_keys"])
    if train_views & target_views:
        raise ValueError("training and target views overlap")
    train_scenes = {
        (row["category"], row["scene"])
        for row in views
        if row["view_key"] in train_views
    }
    target_scenes = {
        (row["category"], row["scene"])
        for row in views
        if row["view_key"] in target_views
    }
    if train_scenes & target_scenes:
        raise ValueError("a scene appears in both sides of a development fit")
    if set(split["train_candidate_keys"]) & set(split["target_candidate_keys"]):
        raise ValueError("training and target candidates overlap")


def _equal_direction_mean(direction_results: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    names = list(direction_results)
    if len(names) != 2:
        raise ValueError("equal-direction mean requires both development directions")
    left, right = (direction_results[name] for name in names)
    methods = ("constant", "geometric_support", "fraction_logistic")
    brier = {
        method: 0.5
        * (
            left["probability_quality"][method]["brier"]
            + right["probability_quality"][method]["brier"]
        )
        for method in methods
    }
    policies = {}
    for policy in left["decisions"]["policies"]:
        policies[policy] = {
            "weighted_coverage": 0.5
            * (
                left["decisions"]["policies"][policy]["weighted_coverage"]
                + right["decisions"]["policies"][policy]["weighted_coverage"]
            ),
            "weighted_correct": 0.5
            * (
                left["decisions"]["policies"][policy]["weighted_correct"]
                + right["decisions"]["policies"][policy]["weighted_correct"]
            ),
        }
    return {"brier": brier, "policies": policies}


def _category(view_key: str) -> str:
    return view_key.split("|", 1)[0]

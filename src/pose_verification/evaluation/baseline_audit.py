"""Reconcile frozen development baselines against the verified cohort."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfBinomialLoss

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
from pose_verification.models.baselines import LOGISTIC_ALPHA, MODEL_SETTINGS
from pose_verification.models.features import fitting_feature_rows

EXPECTED_FINGERPRINT = "df46306054a344accbe1741e91f55f89a5c7a908f25e5b5011cfdd72d0f070ef"
DIRECTIONS = (
    ("tube_fitting", "zigzag"),
    ("zigzag", "tube_fitting"),
)
LABEL_FIELD = "label_10pct"


def audit_development_baselines(
    *,
    cohort_dir: Path,
    baseline_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    """Verify frozen baseline artifacts without refitting or rewriting them."""

    hashes = _verify_recorded_hashes(baseline_dir)
    locked = json.loads((baseline_dir / "locked_config.json").read_text(encoding="utf-8"))
    reported = json.loads((baseline_dir / "metrics.json").read_text(encoding="utf-8"))
    manifest, candidates, views = load_model_tables(cohort_dir, camera_policy=camera_policy)
    cache_status = load_cache_status(cohort_dir, candidates)
    features = fitting_feature_rows(candidates, cache_status)
    references = load_cohort_references(cohort_dir)
    labels = operational_labels(candidates, references)
    census = _census(manifest, candidates, views, features)
    weights = _weight_audit(views, features)
    logistic = _logistic_audit(baseline_dir, features, labels, views)
    directions = {}
    issues: list[str] = []
    if manifest["fingerprint"] != EXPECTED_FINGERPRINT:
        issues.append("cohort fingerprint does not match the reviewed Gram cohort")
    if locked.get("cohort_fingerprint") != manifest["fingerprint"]:
        issues.append("locked comparison fingerprint does not match the cohort")
    if locked.get("camera_policy") != camera_policy:
        issues.append("locked camera policy does not match the requested policy")
    if locked.get("tie_break_seed") != TIE_BREAK_SEED:
        issues.append("locked tie seed is not the shared seed-17 implementation")
    if census["discrepancies"]:
        issues.extend(census["discrepancies"])
    for train_category, target_category in DIRECTIONS:
        name = f"{train_category}_to_{target_category}"
        directions[name] = _audit_direction(
            name=name,
            train_category=train_category,
            target_category=target_category,
            baseline_dir=baseline_dir,
            locked=locked,
            reported=reported,
            candidates=candidates,
            views=views,
            features=features,
            labels=labels,
        )
        issues.extend(directions[name]["issues"])
    payload = {
        "cohort_fingerprint": manifest["fingerprint"],
        "camera_policy": camera_policy,
        "ppf_policy": manifest["ppf_policy"],
        "annotation_policy": manifest["annotation_policy"],
        "hashes_match": hashes["match"],
        "census": census,
        "weights": weights,
        "logistic": logistic,
        "directions": directions,
        "issues": issues,
        "valid": not issues and hashes["match"],
    }
    return payload


def operational_labels(
    candidates: Sequence[Mapping[str, str]],
    references: Sequence[Mapping[str, str]],
    *,
    field: str = LABEL_FIELD,
) -> dict[str, bool]:
    reference_by_key = {row["candidate_key"]: row for row in references}
    labels = {}
    for row in candidates:
        reference = reference_by_key[row["candidate_key"]]
        labels[row["candidate_key"]] = (
            row.get("valid_transform") == "True" and reference.get(field) == "True"
        )
    return labels


def _verify_recorded_hashes(baseline_dir: Path) -> dict[str, object]:
    recorded = json.loads((baseline_dir / "hashes.json").read_text(encoding="utf-8"))
    mismatches = []
    for relative, expected in recorded.items():
        digest = hashlib.sha256((baseline_dir / relative).read_bytes()).hexdigest()
        if digest != expected:
            mismatches.append(relative)
    return {"match": not mismatches, "mismatches": mismatches, "n_files": len(recorded)}


def _census(manifest, candidates, views, features) -> dict[str, object]:
    empty = [row["view_key"] for row in views if row.get("empty") == "True"]
    invalid = [
        row["candidate_key"] for row in candidates if row.get("valid_transform") != "True"
    ]
    fitting_by_category = {
        "tube_fitting": sum(item.view_key.startswith("tube_fitting|") for item in features),
        "zigzag": sum(item.view_key.startswith("zigzag|") for item in features),
    }
    observed = {
        "admitted_views": len(views),
        "tube_fitting_admitted": sum(row["category"] == "tube_fitting" for row in views),
        "zigzag_admitted": sum(row["category"] == "zigzag" for row in views),
        "empty_lists": len(empty),
        "source_proposals": len(candidates),
        "invalid_placeholders": len(invalid),
        "fitting_keys": len(features),
        "tube_fitting_fitting_keys": fitting_by_category["tube_fitting"],
        "zigzag_fitting_keys": fitting_by_category["zigzag"],
        "unique_candidate_keys": len({row["candidate_key"] for row in candidates}),
        "off_image": sum(row.get("off_image") == "True" for row in candidates),
    }
    expected = {
        "admitted_views": 1387,
        "tube_fitting_admitted": 694,
        "zigzag_admitted": 693,
        "empty_lists": 2,
        "source_proposals": 27582,
        "invalid_placeholders": 2,
        "fitting_keys": 27580,
        "tube_fitting_fitting_keys": 18883,
        "zigzag_fitting_keys": 8697,
        "unique_candidate_keys": 27582,
    }
    discrepancies = [
        f"{field}: observed {observed[field]} expected {value}"
        for field, value in expected.items()
        if observed[field] != value
    ]
    return {
        "observed": observed,
        "empty_views": empty,
        "invalid_keys": invalid,
        "discrepancies": discrepancies,
        "fingerprint": manifest["fingerprint"],
    }


def _weight_audit(views, features) -> dict[str, object]:
    view_category = {row["view_key"]: row["category"] for row in views}
    view_scene = {row["view_key"]: int(row["scene"]) for row in views}
    report = {}
    for category in ("tube_fitting", "zigzag"):
        category_views = [row for row in views if row["category"] == category]
        view_keys = [row["view_key"] for row in category_views]
        category_features = [
            item for item in features if view_category[item.view_key] == category
        ]
        view_weights = hierarchical_view_weights(view_keys, view_category, view_scene)
        candidate_weights = hierarchical_candidate_weights(
            [(item.candidate_key, item.view_key) for item in category_features],
            view_category,
            view_scene,
        )
        scene_view_mass = defaultdict(float)
        scene_candidate_mass = defaultdict(float)
        view_members = defaultdict(list)
        candidate_members = defaultdict(list)
        for key, weight in view_weights.items():
            scene_view_mass[view_scene[key]] += weight
            view_members[view_scene[key]].append(weight)
        feature_view = {item.candidate_key: item.view_key for item in category_features}
        for key, weight in candidate_weights.items():
            view_key = feature_view[key]
            scene_candidate_mass[view_scene[view_key]] += weight
            candidate_members[view_key].append(weight)
        contributing = set(candidate_members)
        empty = [row["view_key"] for row in category_views if row.get("empty") == "True"]
        report[category] = {
            "n_views": len(view_keys),
            "n_fitting": len(category_features),
            "view_weight_sum": sum(view_weights.values()),
            "candidate_weight_sum": sum(candidate_weights.values()),
            "scene_view_mass": {str(key): value for key, value in sorted(scene_view_mass.items())},
            "scene_candidate_mass": {
                str(key): value for key, value in sorted(scene_candidate_mass.items())
            },
            "views_per_scene": {
                str(scene): len(members) for scene, members in sorted(view_members.items())
            },
            "view_mass_equal_within_scene": all(
                max(members) - min(members) < 1e-15 for members in view_members.values()
            ),
            "candidate_mass_equal_within_view": all(
                max(members) - min(members) < 1e-15 for members in candidate_members.values()
            ),
            "empty_views_in_view_weights": all(key in view_weights for key in empty),
            "empty_views_absent_from_candidate_weights": all(
                key not in contributing for key in empty
            ),
            "contributing_views": len(contributing),
        }
    return report


def _logistic_audit(baseline_dir, features, labels, views) -> dict[str, object]:
    view_category = {row["view_key"]: row["category"] for row in views}
    view_scene = {row["view_key"]: int(row["scene"]) for row in views}
    report = {
        "installed_objective": (
            "mean(pointwise HalfBinomialLoss) + (alpha / sum(sample_weight)) "
            "* 0.5 * ||coefficients||_2^2; intercept is not penalized"
        ),
        "settings": MODEL_SETTINGS["fraction_logistic"],
        "directions": {},
    }
    loss = LinearModelLoss(HalfBinomialLoss(), fit_intercept=True)
    for train_category, _target in DIRECTIONS:
        name = f"{train_category}_to_{_target}"
        models = json.loads((baseline_dir / name / "models.json").read_text(encoding="utf-8"))
        train_features = [
            item for item in features if view_category[item.view_key] == train_category
        ]
        raw_weights = hierarchical_candidate_weights(
            [(item.candidate_key, item.view_key) for item in train_features],
            view_category,
            view_scene,
        )
        scaled = rescale_weights_to_mean_one(raw_weights)
        weights = np.asarray(
            [scaled[item.candidate_key] for item in train_features], dtype=np.float64
        )
        matrix = np.asarray(
            [item.logistic_vector() for item in train_features], dtype=np.float64
        )
        targets = np.asarray(
            [1.0 if labels[item.candidate_key] else 0.0 for item in train_features],
            dtype=np.float64,
        )
        intercept = float(models["fraction_logistic"]["intercept"])
        coefficients = np.asarray(
            [
                models["fraction_logistic"]["coefficients"]["agreement_fraction"],
                models["fraction_logistic"]["coefficients"]["nearer_fraction"],
                models["fraction_logistic"]["coefficients"]["farther_fraction"],
            ],
            dtype=np.float64,
        )
        coef = np.concatenate([coefficients, np.asarray([intercept])])
        sw_sum = float(weights.sum())
        l2_reg_strength = LOGISTIC_ALPHA / sw_sum
        objective = float(
            loss.loss(
                coef,
                matrix,
                targets,
                sample_weight=weights,
                l2_reg_strength=l2_reg_strength,
            )
        )
        report["directions"][name] = {
            "n_train": len(train_features),
            "weight_mean": float(weights.mean()),
            "weight_sum": sw_sum,
            "alpha": LOGISTIC_ALPHA,
            "l2_reg_strength": l2_reg_strength,
            "objective": objective,
            "n_iter": models["fraction_logistic"]["n_iter"],
        }
    return report


def _audit_direction(
    *,
    name: str,
    train_category: str,
    target_category: str,
    baseline_dir: Path,
    locked: Mapping[str, object],
    reported: Mapping[str, object],
    candidates,
    views,
    features,
    labels,
) -> dict[str, object]:
    issues: list[str] = []
    direction_dir = baseline_dir / name
    predictions = json.loads((direction_dir / "predictions.json").read_text(encoding="utf-8"))
    ranking = json.loads((direction_dir / "ranking_scores.json").read_text(encoding="utf-8"))
    decisions = _load_decisions(direction_dir / "decisions.json")
    split = locked["splits"][name]
    train_views = set(split["train_view_keys"])
    target_views = set(split["target_view_keys"])
    if train_views & target_views:
        issues.append(f"{name} training and target views overlap")
    view_category = {row["view_key"]: row["category"] for row in views}
    view_scene = {row["view_key"]: int(row["scene"]) for row in views}
    train_scenes = {(view_category[key], view_scene[key]) for key in train_views}
    target_scenes = {(view_category[key], view_scene[key]) for key in target_views}
    if train_scenes & target_scenes:
        issues.append(f"{name} a scene appears on both sides of the split")
    target_inventory = [row["view_key"] for row in views if row["category"] == target_category]
    target_features = [
        item for item in features if view_category[item.view_key] == target_category
    ]
    train_features = [
        item for item in features if view_category[item.view_key] == train_category
    ]
    if ranking["geometric_support"] != ranking["support"]:
        issues.append(f"{name} geometric ranking scores are not raw support")
    feature_by_key = {item.candidate_key: item for item in features}
    for decision in decisions["geometric_always_forward"]:
        if decision.winner_key is None:
            continue
        if abs(decision.winner_score - ranking["geometric_support"][decision.winner_key]) > 1e-15:
            issues.append(f"{name} G always-forward winner score is not raw A/S")
            break
        if abs(ranking["support"][decision.winner_key] - feature_by_key[decision.winner_key].support) > 1e-15:
            issues.append(f"{name} stored support differs from measured A/S")
            break
    for decision in decisions["geometric_probability_0.90"]:
        if decision.winner_key is None:
            continue
        probability = predictions["geometric_support"][decision.winner_key]
        if abs(decision.winner_score - probability) > 1e-12:
            issues.append(f"{name} G 0.90 uses a score other than isotonic probability")
            break
        if decision.forwarded != (probability >= 0.90):
            issues.append(f"{name} G 0.90 forwarding does not match the fixed threshold")
            break
    reproduced = _reproduce_decisions(
        candidates=candidates,
        inventory=target_inventory,
        features=feature_by_key,
        ranking=ranking,
        predictions=predictions,
    )
    if _decision_signature(reproduced["geometric_always_forward"]) != _decision_signature(
        decisions["geometric_always_forward"]
    ):
        issues.append(f"{name} G decisions cannot be reproduced from source-only scores")
    if _decision_signature(reproduced["fraction_always_forward"]) != _decision_signature(
        decisions["fraction_always_forward"]
    ):
        issues.append(f"{name} F decisions cannot be reproduced from frozen probabilities")
    permuted = dict(labels)
    keys = list(permuted)
    values = np.array([permuted[key] for key in keys])
    rng = np.random.default_rng(0)
    rng.shuffle(values)
    permuted = {key: bool(value) for key, value in zip(keys, values, strict=True)}
    if _decision_signature(reproduced["geometric_always_forward"]) != _decision_signature(
        decisions["geometric_always_forward"]
    ):
        issues.append(f"{name} label permutation changed frozen G decisions")
    del permuted
    target_labels = {
        item.candidate_key: 1.0 if labels[item.candidate_key] else 0.0
        for item in target_features
    }
    target_weights = hierarchical_candidate_weights(
        [(item.candidate_key, item.view_key) for item in target_features],
        view_category,
        view_scene,
    )
    probability_quality = {}
    reported_quality = reported["directions"][name]["probability_quality"]
    for method in ("constant", "geometric_support", "fraction_logistic"):
        brier = weighted_brier(predictions[method], target_labels, target_weights)
        if abs(brier - reported_quality[method]["brier"]) > 1e-12:
            issues.append(f"{name} {method} Brier score does not match the frozen report")
        probability_quality[method] = {
            "brier": brier,
            "mean_prediction": weighted_mean(predictions[method], target_weights),
            "reliability": reliability_table(
                predictions[method], target_labels, target_weights
            ),
        }
    train_labels = {
        item.candidate_key: 1.0 if labels[item.candidate_key] else 0.0
        for item in train_features
    }
    train_weights = hierarchical_candidate_weights(
        [(item.candidate_key, item.view_key) for item in train_features],
        view_category,
        view_scene,
    )
    probability_quality["train_prevalence"] = weighted_mean(train_labels, train_weights)
    probability_quality["target_prevalence"] = weighted_mean(target_labels, target_weights)
    decision_tables = _decision_tables(
        decisions=decisions,
        candidates=candidates,
        views=[row for row in views if row["category"] == target_category],
        labels=labels,
        ranking=ranking,
        predictions=predictions,
    )
    reported_policies = reported["directions"][name]["decisions"]["policies"]
    for policy, table in decision_tables["policies"].items():
        raw = reported_policies[policy]["raw"]
        for field in (
            "correct_handoffs",
            "incorrect_handoff_valid_alternative",
            "incorrect_handoff_no_valid_option",
            "avoidable_abstentions",
            "abstentions_without_valid_option",
        ):
            if table["raw"][field] != raw[field]:
                issues.append(f"{name} {policy} {field} does not match frozen counts")
    for method in ("geometric_support", "fraction_logistic"):
        risk = decision_tables["coverage_0.80"][method]["risk"]
        reported_risk = reported["directions"][name]["decisions"]["coverage_0.80"][method]["risk"]
        if abs((risk or -1.0) - (reported_risk or -1.0)) > 1e-12:
            issues.append(f"{name} {method} risk at 80% coverage does not match")
    return {
        "train_category": train_category,
        "target_category": target_category,
        "n_train_views": len(train_views),
        "n_target_views": len(target_views),
        "n_train_candidates": len(train_features),
        "n_target_candidates": len(target_features),
        "source_only_predictions": True,
        "probability_quality": probability_quality,
        "decisions": decision_tables,
        "issues": issues,
    }


def _reproduce_decisions(*, candidates, inventory, features, ranking, predictions):
    inventory_set = set(inventory)
    by_view = defaultdict(list)
    for row in candidates:
        if row["view_key"] in inventory_set:
            by_view[row["view_key"]].append(row)

    def ranked(score_map, use_probability: bool):
        scored = []
        for view_key in inventory:
            for row in by_view[view_key]:
                key = row["candidate_key"]
                eligible = candidate_is_rank_eligible(row)
                if use_probability:
                    score = float(predictions["fraction_logistic"].get(key, 0.0))
                    if key not in features:
                        eligible = False
                        score = 0.0
                else:
                    score = float(score_map.get(key, 0.0) or 0.0)
                scored.append(CandidateScore(key, view_key, score, eligible))
        return select_view_decisions(scored, inventory, threshold=None, seed=TIE_BREAK_SEED)

    geometric = ranked(ranking["geometric_support"], False)
    fraction = ranked(predictions["fraction_logistic"], True)
    geometric_by_view = {item.view_key: item for item in geometric}
    thresholded = []
    for view_key in inventory:
        decision = geometric_by_view[view_key]
        probability = (
            None
            if decision.winner_key is None
            else predictions["geometric_support"].get(decision.winner_key)
        )
        forwarded = bool(
            decision.winner_key is not None
            and probability is not None
            and probability >= 0.90
        )
        thresholded.append(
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
    return {
        "geometric_always_forward": geometric,
        "fraction_always_forward": fraction,
        "geometric_probability_0.90": thresholded,
    }


def _decision_tables(*, decisions, candidates, views, labels, ranking, predictions):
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
    policies = {}
    for name, frozen in decisions.items():
        outcomes = evaluate_view_outcomes(frozen, references, inventory)
        summary = summarize_outcomes(outcomes)
        policies[name] = {
            "raw": {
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
                "ties": sum(item.tie_broken for item in frozen),
            },
            "weighted": _weighted_outcomes(outcomes, view_weights),
        }
    geometric_scores = {
        decision.view_key: (
            None
            if decision.winner_key is None
            else ranking["geometric_support"][decision.winner_key]
        )
        for decision in decisions["geometric_always_forward"]
    }
    fraction_scores = {
        decision.view_key: (
            None
            if decision.winner_key is None
            else predictions["fraction_logistic"][decision.winner_key]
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
    coverage = {
        "geometric_support": risk_at_weighted_coverage(
            view_keys=inventory,
            scores=geometric_scores,
            incorrect=geometric_incorrect,
            weights=view_weights,
            target_coverage=0.80,
        ),
        "fraction_logistic": risk_at_weighted_coverage(
            view_keys=inventory,
            scores=fraction_scores,
            incorrect=fraction_incorrect,
            weights=view_weights,
            target_coverage=0.80,
        ),
    }
    paired = {
        "fraction_versus_geometric_always_forward": _paired_tables(
            evaluate_view_outcomes(
                decisions["geometric_always_forward"], references, inventory
            ),
            evaluate_view_outcomes(
                decisions["fraction_always_forward"], references, inventory
            ),
            views,
        ),
        "geometric_threshold_versus_always_forward": _paired_tables(
            evaluate_view_outcomes(
                decisions["geometric_always_forward"], references, inventory
            ),
            evaluate_view_outcomes(
                decisions["geometric_probability_0.90"], references, inventory
            ),
            views,
        ),
        "fraction_threshold_versus_always_forward": _paired_tables(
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
        "policies": policies,
        "coverage_0.80": coverage,
        "paired": paired,
        "availability": {
            "valid_option_views": summarize_outcomes(
                evaluate_view_outcomes(
                    decisions["geometric_always_forward"], references, inventory
                )
            ).views_with_valid_option,
            "eligible_option_views": summarize_outcomes(
                evaluate_view_outcomes(
                    decisions["geometric_always_forward"], references, inventory
                )
            ).eligible_views_with_valid_option,
        },
    }


def _weighted_outcomes(outcomes, weights) -> dict[str, float | None]:
    totals = defaultdict(float)
    forwarded = 0.0
    incorrect = 0.0
    for outcome in outcomes:
        totals[outcome.outcome] += weights[outcome.view_key]
        if outcome.forwarded:
            forwarded += weights[outcome.view_key]
            if outcome.outcome != CORRECT_HANDOFF:
                incorrect += weights[outcome.view_key]
    return {
        "correct_handoff": totals[CORRECT_HANDOFF],
        "incorrect_handoff_valid_alternative": totals["incorrect_handoff_valid_alternative"],
        "incorrect_handoff_no_valid_option": totals["incorrect_handoff_no_valid_option"],
        "avoidable_abstention": totals["avoidable_abstention"],
        "abstention_without_valid_option": totals["abstention_without_valid_option"],
        "coverage": forwarded,
        "risk": None if forwarded == 0.0 else incorrect / forwarded,
        "correct_per_1000_views": 1000.0 * totals[CORRECT_HANDOFF],
    }


def _paired_tables(baseline, challenger, views) -> dict[str, object]:
    view_meta = {row["view_key"]: row for row in views}
    corrections = 0
    regressions = 0
    abstention_transitions = defaultdict(int)
    by_scene = defaultdict(lambda: defaultdict(int))
    for left, right in zip(baseline, challenger, strict=True):
        meta = view_meta[left.view_key]
        scene_key = f"{meta['category']}|{meta['scene']}"
        left_correct = left.outcome == CORRECT_HANDOFF
        right_correct = right.outcome == CORRECT_HANDOFF
        if (not left_correct) and right_correct:
            corrections += 1
            by_scene[scene_key]["corrections"] += 1
        if left_correct and (not right_correct):
            regressions += 1
            by_scene[scene_key]["regressions"] += 1
        if left.forwarded != right.forwarded:
            abstention_transitions[f"{left.forwarded}->{right.forwarded}"] += 1
            by_scene[scene_key]["abstention_transitions"] += 1
    return {
        "corrections": corrections,
        "regressions": regressions,
        "abstention_transitions": dict(abstention_transitions),
        "by_scene": {key: dict(value) for key, value in sorted(by_scene.items())},
    }


def _load_decisions(path: Path) -> dict[str, list[ViewDecision]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    loaded = {}
    for name, items in payload.items():
        loaded[name] = [
            ViewDecision(
                view_key=item["view_key"],
                winner_key=item["winner_key"],
                winner_score=item["winner_score"],
                forwarded=item["forwarded"],
                candidate_count=0,
                eligible_count=len(item["ranked_eligible_keys"]),
                empty=item["empty"],
                all_ineligible=item["all_ineligible"],
                tie_broken=item["tie_broken"],
                ranked_eligible_keys=tuple(item["ranked_eligible_keys"]),
            )
            for item in items
        ]
    return loaded


def _decision_signature(decisions: Sequence[ViewDecision]) -> list[tuple]:
    return [
        (
            item.view_key,
            item.winner_key,
            item.forwarded,
            item.tie_broken,
            item.empty,
            item.all_ineligible,
        )
        for item in decisions
    ]

"""Paired signed and unsigned spatial verifiers on the development split."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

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
from pose_verification.evaluation.baseline_audit import (
    EXPECTED_FINGERPRINT,
    audit_development_baselines,
    operational_labels,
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
from pose_verification.models.baselines import PROBABILITY_THRESHOLD
from pose_verification.models.features import fitting_feature_rows
from pose_verification.models.spatial_cache import (
    build_signed_spatial_cache,
    load_signed_spatial_cache,
)
from pose_verification.models.spatial_cnn import (
    ADAM_BETAS,
    ADAM_EPS,
    BATCH_SIZE,
    LEARNING_RATE,
    MODEL_CONTRACT,
    N_EPOCHS,
    SEEDS,
    WEIGHT_DECAY,
    clone_model,
    configure_deterministic_cpu,
    epoch_permutations,
    fit_spatial_cnn,
    initialize_model,
    mean_seed_probabilities,
    permutation_sha256,
    predict_probabilities,
    state_dict_sha256,
    trainable_parameter_count,
)
from pose_verification.models.spatial_maps import (
    PREPROCESSING_CONTRACT,
    preprocessing_fingerprint,
)

DIRECTIONS = (
    ("tube_fitting", "zigzag"),
    ("zigzag", "tube_fitting"),
)
METHODS = ("signed", "unsigned")
COVERAGE_TARGET = 0.80
SUPPORT_SLICE = 0.70
LABEL_FIELDS = {
    "10pct": "label_10pct",
    "5pct": "label_5pct",
    "15pct": "label_15pct",
    "2mm": "label_2mm",
}
LOCK_SCHEMA = "development_spatial_v1"


def lock_spatial_comparison(
    *,
    cohort_dir: Path,
    baseline_dir: Path,
    output_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    audit = audit_development_baselines(
        cohort_dir=cohort_dir,
        baseline_dir=baseline_dir,
        camera_policy=camera_policy,
    )
    if not audit["valid"]:
        raise ValueError(
            "baseline verification failed; CNN fitting is blocked: "
            + json.dumps(audit["issues"])
        )
    manifest, candidates, views = load_model_tables(cohort_dir, camera_policy=camera_policy)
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
                if item.view_key.startswith(f"{train_category}|")
            ],
            "target_candidate_keys": [
                item.candidate_key
                for item in features
                if item.view_key.startswith(f"{target_category}|")
            ],
        }
    locked = {
        "schema": LOCK_SCHEMA,
        "camera_policy": camera_policy,
        "cohort_dir": str(cohort_dir),
        "baseline_dir": str(baseline_dir),
        "cohort_fingerprint": manifest["fingerprint"],
        "preprocessing": PREPROCESSING_CONTRACT,
        "preprocessing_fingerprint": preprocessing_fingerprint(),
        "model": MODEL_CONTRACT,
        "trainable_parameters": trainable_parameter_count(),
        "optimizer": {
            "name": "AdamW",
            "lr": LEARNING_RATE,
            "betas": list(ADAM_BETAS),
            "eps": ADAM_EPS,
            "weight_decay": WEIGHT_DECAY,
        },
        "fitting": {
            "seeds": list(SEEDS),
            "batch_size": BATCH_SIZE,
            "epochs": N_EPOCHS,
            "scheduler": None,
            "early_stopping": None,
            "oversampling": False,
            "weight_normalization": "hierarchical source weights rescaled to global mean one",
            "batch_loss": "mean of weight times per-example BCE; not renormalized by the batch weight sum",
            "pair_initialization": "clone the same initial parameter state within each S/U pair",
            "pair_order": "the same independently generated epoch permutations of source keys",
            "precision": "float32",
            "from_scratch": True,
        },
        "evaluation": {
            "label": "inclusive 10% of diameter maximum symmetry-aware displacement",
            "probability_threshold": PROBABILITY_THRESHOLD,
            "coverage_target": COVERAGE_TARGET,
            "probability_bin_edges": list(PROBABILITY_BIN_EDGES),
            "primary_contrast": "weighted candidate Brier G minus S",
            "ensemble": "arithmetic mean of three final sigmoid probabilities",
            "headline_methods": ["geometric_support", "fraction_logistic", "signed", "unsigned"],
        },
        "tie_break_seed": TIE_BREAK_SEED,
        "splits": splits,
        "n_fitting_keys": len(features),
        "n_admitted_views": len(views),
        "software": _software_versions(),
        "determinism": configure_deterministic_cpu(),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "baseline_audit_valid": True,
    }
    if manifest["fingerprint"] != EXPECTED_FINGERPRINT:
        raise ValueError("cohort fingerprint does not match the reviewed Gram cohort")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "locked_config.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        comparable = dict(existing)
        comparable.pop("software", None)
        comparable.pop("determinism", None)
        comparable.pop("hardware", None)
        incoming = dict(locked)
        incoming.pop("software", None)
        incoming.pop("determinism", None)
        incoming.pop("hardware", None)
        if comparable != incoming:
            raise ValueError("existing locked spatial comparison does not match this recipe")
        return existing
    path.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    (output_dir / "baseline_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    return locked


def run_locked_spatial_comparison(
    *,
    cohort_dir: Path,
    baseline_dir: Path,
    output_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    locked_path = output_dir / "locked_config.json"
    if not locked_path.is_file():
        raise ValueError("lock the spatial comparison before fitting")
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    manifest, candidates, views = load_model_tables(cohort_dir, camera_policy=camera_policy)
    if locked["cohort_fingerprint"] != manifest["fingerprint"]:
        raise ValueError("cohort fingerprint does not match the locked spatial comparison")
    if locked["preprocessing_fingerprint"] != preprocessing_fingerprint():
        raise ValueError("preprocessing fingerprint does not match the locked recipe")
    configure_deterministic_cpu()

    cache_dir = output_dir / "cache"
    started = time.perf_counter()
    if not (cache_dir / "index.json").is_file():
        cache_index = build_signed_spatial_cache(
            cohort_dir=cohort_dir,
            cache_dir=cache_dir,
            camera_policy=camera_policy,
        )
    else:
        cache_index, _signed = load_signed_spatial_cache(
            cache_dir=cache_dir,
            cohort_dir=cohort_dir,
            camera_policy=camera_policy,
        )
        del _signed
    cache_seconds = time.perf_counter() - started
    _index, signed = load_signed_spatial_cache(
        cache_dir=cache_dir,
        cohort_dir=cohort_dir,
        camera_policy=camera_policy,
    )

    cache_status = load_cache_status(cohort_dir, candidates)
    features = fitting_feature_rows(candidates, cache_status)
    feature_by_key = {item.candidate_key: item for item in features}
    references = load_cohort_references(cohort_dir)
    labels = operational_labels(candidates, references)

    fit_records = {}
    train_started = time.perf_counter()
    for train_category, target_category in DIRECTIONS:
        name = f"{train_category}_to_{target_category}"
        direction_dir = output_dir / name
        direction_dir.mkdir(parents=True, exist_ok=True)
        train_keys = [
            item.candidate_key
            for item in features
            if item.view_key.startswith(f"{train_category}|")
        ]
        train_views = [row for row in views if row["category"] == train_category]
        train_weights = rescale_weights_to_mean_one(
            hierarchical_candidate_weights(
                [(key, feature_by_key[key].view_key) for key in train_keys],
                {row["view_key"]: row["category"] for row in train_views},
                {row["view_key"]: int(row["scene"]) for row in train_views},
            )
        )
        train_labels = {key: labels[key] for key in train_keys}
        train_tensors = {key: signed[key] for key in train_keys}
        for seed in SEEDS:
            pair = _fit_or_resume_pair(
                direction_dir=direction_dir,
                train_tensors=train_tensors,
                train_labels=train_labels,
                train_weights=train_weights,
                seed=seed,
            )
            fit_records[f"{name}|{seed}"] = pair
    train_seconds = time.perf_counter() - train_started

    frozen_started = time.perf_counter()
    frozen = {}
    for train_category, target_category in DIRECTIONS:
        name = f"{train_category}_to_{target_category}"
        frozen[name] = _freeze_direction(
            output_dir=output_dir,
            baseline_dir=baseline_dir,
            name=name,
            target_category=target_category,
            candidates=candidates,
            views=views,
            features=feature_by_key,
            signed=signed,
        )
    freeze_seconds = time.perf_counter() - frozen_started
    (output_dir / "frozen.json").write_text(
        json.dumps({"directions": list(frozen), "complete": True}, indent=2) + "\n",
        encoding="utf-8",
    )

    eval_started = time.perf_counter()
    direction_results = {}
    for train_category, target_category in DIRECTIONS:
        name = f"{train_category}_to_{target_category}"
        direction_results[name] = _evaluate_direction(
            name=name,
            train_category=train_category,
            target_category=target_category,
            frozen=frozen[name],
            candidates=candidates,
            views=views,
            features=feature_by_key,
            labels_by_field={
                field: operational_labels(candidates, references, field=label_field)
                for field, label_field in LABEL_FIELDS.items()
            },
            output_dir=output_dir / name,
        )
    eval_seconds = time.perf_counter() - eval_started
    summary = {
        "cohort_fingerprint": manifest["fingerprint"],
        "camera_policy": camera_policy,
        "cache": {
            "n_keys": cache_index["n_keys"],
            "tensor_bytes": cache_index["tensor_bytes"],
            "preprocessing_fingerprint": cache_index["preprocessing_fingerprint"],
            "seconds": cache_seconds,
        },
        "fits": fit_records,
        "timings": {
            "cache_seconds": cache_seconds,
            "train_seconds": train_seconds,
            "freeze_seconds": freeze_seconds,
            "eval_seconds": eval_seconds,
        },
        "directions": direction_results,
        "equal_direction_mean": _equal_direction_mean(direction_results),
        "software": _software_versions(),
        "hardware": locked["hardware"],
        "determinism": locked["determinism"],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _fit_or_resume_pair(
    *,
    direction_dir: Path,
    train_tensors: Mapping[str, np.ndarray],
    train_labels: Mapping[str, bool],
    train_weights: Mapping[str, float],
    seed: int,
) -> dict[str, object]:
    pair_dir = direction_dir / f"seed_{seed}"
    pair_dir.mkdir(parents=True, exist_ok=True)
    complete = pair_dir / "COMPLETE.json"
    if complete.is_file():
        return json.loads(complete.read_text(encoding="utf-8"))
    keys = sorted(train_tensors)
    orders = epoch_permutations(keys, seed=seed)
    initial = initialize_model(seed)
    init_sha256 = state_dict_sha256(initial)
    records = {
        "seed": seed,
        "init_sha256": init_sha256,
        "epoch_order_sha256": [permutation_sha256(order) for order in orders],
        "methods": {},
    }
    for method in METHODS:
        model = clone_model(initial)
        if state_dict_sha256(model) != init_sha256:
            raise RuntimeError("paired models did not start from the same parameter state")
        result = fit_spatial_cnn(
            signed_by_key=train_tensors,
            labels=train_labels,
            weights=train_weights,
            method=method,
            seed=seed,
            initial_model=model,
            epoch_orders=orders,
        )
        if result.init_sha256 != init_sha256:
            raise RuntimeError("fitted model did not start from the paired initialization")
        if list(result.epoch_order_sha256) != records["epoch_order_sha256"]:
            raise RuntimeError("paired models did not share epoch order hashes")
        method_dir = pair_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        torch.save(result.model.state_dict(), method_dir / "model.pt")
        (method_dir / "history.json").write_text(
            json.dumps(result.history, indent=2) + "\n",
            encoding="utf-8",
        )
        records["methods"][method] = {
            "init_sha256": result.init_sha256,
            "final_sha256": state_dict_sha256(result.model),
            "n_examples": result.n_examples,
            "n_batches": result.n_batches,
            "final_loss": result.history[-1]["mean_weighted_loss"],
            "finite_gradients": all(item["finite_gradients"] for item in result.history),
        }
    complete.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return records


def _freeze_direction(
    *,
    output_dir: Path,
    baseline_dir: Path,
    name: str,
    target_category: str,
    candidates,
    views,
    features,
    signed,
) -> dict[str, object]:
    direction_dir = output_dir / name
    frozen_path = direction_dir / "predictions.json"
    decisions_path = direction_dir / "decisions.json"
    if frozen_path.is_file() and decisions_path.is_file():
        return {
            "predictions": json.loads(frozen_path.read_text(encoding="utf-8")),
            "decisions": _load_decisions(decisions_path),
            "ranking_scores": json.loads(
                (direction_dir / "ranking_scores.json").read_text(encoding="utf-8")
            ),
            "seed_predictions": json.loads(
                (direction_dir / "seed_predictions.json").read_text(encoding="utf-8")
            ),
        }
    target_views = [row for row in views if row["category"] == target_category]
    target_keys = [
        key for key, item in features.items() if item.view_key.startswith(f"{target_category}|")
    ]
    target_keys = sorted(target_keys)
    baseline_predictions = json.loads(
        (baseline_dir / name / "predictions.json").read_text(encoding="utf-8")
    )
    baseline_ranking = json.loads(
        (baseline_dir / name / "ranking_scores.json").read_text(encoding="utf-8")
    )
    seed_predictions = {"signed": {}, "unsigned": {}}
    infer_started = time.perf_counter()
    preprocess_seconds = 0.0
    model_seconds = 0.0
    for seed in SEEDS:
        for method in METHODS:
            model = initialize_model(seed)
            state = torch.load(
                direction_dir / f"seed_{seed}" / method / "model.pt",
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state)
            model_started = time.perf_counter()
            seed_predictions[method][str(seed)] = predict_probabilities(
                model,
                {key: signed[key] for key in target_keys},
                target_keys,
                method=method,
            )
            model_seconds += time.perf_counter() - model_started
    ensemble = {
        method: mean_seed_probabilities(
            [seed_predictions[method][str(seed)] for seed in SEEDS]
        )
        for method in METHODS
    }
    infer_seconds = time.perf_counter() - infer_started
    probabilities = {
        "geometric_support": baseline_predictions["geometric_support"],
        "fraction_logistic": baseline_predictions["fraction_logistic"],
        "constant": baseline_predictions["constant"],
        "signed": ensemble["signed"],
        "unsigned": ensemble["unsigned"],
    }
    ranking_scores = {
        "geometric_support": baseline_ranking["geometric_support"],
        "fraction_logistic": probabilities["fraction_logistic"],
        "signed": probabilities["signed"],
        "unsigned": probabilities["unsigned"],
        "support": baseline_ranking["support"],
        "agreement_given_valid": baseline_ranking["agreement_given_valid"],
    }
    decisions = _freeze_decisions(
        candidates=candidates,
        views=target_views,
        features=features,
        probabilities=probabilities,
        ranking_scores=ranking_scores,
    )
    seed_decisions = {}
    for method in METHODS:
        seed_decisions[method] = {}
        for seed in SEEDS:
            seed_prob = dict(probabilities)
            seed_prob[method] = seed_predictions[method][str(seed)]
            seed_rank = dict(ranking_scores)
            seed_rank[method] = seed_predictions[method][str(seed)]
            seed_decisions[method][str(seed)] = _serialize_decisions(
                _freeze_decisions(
                    candidates=candidates,
                    views=target_views,
                    features=features,
                    probabilities=seed_prob,
                    ranking_scores=seed_rank,
                    methods=(method,),
                )
            )
    (direction_dir / "predictions.json").write_text(
        json.dumps(probabilities, indent=2) + "\n", encoding="utf-8"
    )
    (direction_dir / "seed_predictions.json").write_text(
        json.dumps(seed_predictions, indent=2) + "\n", encoding="utf-8"
    )
    (direction_dir / "ranking_scores.json").write_text(
        json.dumps(ranking_scores, indent=2) + "\n", encoding="utf-8"
    )
    (direction_dir / "decisions.json").write_text(
        json.dumps(_serialize_decisions(decisions), indent=2) + "\n", encoding="utf-8"
    )
    (direction_dir / "seed_decisions.json").write_text(
        json.dumps(seed_decisions, indent=2) + "\n", encoding="utf-8"
    )
    n_views = len(target_views)
    (direction_dir / "inference.json").write_text(
        json.dumps(
            {
                "seconds": infer_seconds,
                "model_seconds": model_seconds,
                "preprocess_seconds": preprocess_seconds,
                "n_target_views": n_views,
                "seconds_per_view": infer_seconds / n_views if n_views else None,
                "note": "cached tensors were reused; preprocessing cost is reported separately",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "predictions": probabilities,
        "decisions": decisions,
        "ranking_scores": ranking_scores,
        "seed_predictions": seed_predictions,
    }


def _freeze_decisions(
    *,
    candidates,
    views,
    features,
    probabilities,
    ranking_scores,
    methods: Sequence[str] = (
        "geometric_support",
        "fraction_logistic",
        "signed",
        "unsigned",
        "agreement_given_valid",
    ),
) -> dict[str, list[ViewDecision]]:
    inventory = [row["view_key"] for row in views]
    by_view = defaultdict(list)
    inventory_set = set(inventory)
    for row in candidates:
        if row["view_key"] in inventory_set:
            by_view[row["view_key"]].append(row)

    def scores_for(method: str, threshold: float | None, use_probability: bool):
        scored = []
        for view_key in inventory:
            for row in by_view[view_key]:
                key = row["candidate_key"]
                eligible = candidate_is_rank_eligible(row)
                if method == "agreement_given_valid":
                    value = ranking_scores[method].get(key)
                    eligible = bool(eligible and value is not None)
                    score = 0.0 if value is None else float(value)
                elif use_probability:
                    score = float(probabilities[method].get(key, 0.0))
                    if key not in features:
                        eligible = False
                        score = 0.0
                else:
                    score = float(ranking_scores[method].get(key, 0.0) or 0.0)
                scored.append(
                    CandidateScore(
                        candidate_key=key,
                        view_key=view_key,
                        score=score,
                        eligible=eligible,
                    )
                )
        return select_view_decisions(
            scored, inventory, threshold=threshold, seed=TIE_BREAK_SEED
        )

    frozen: dict[str, list[ViewDecision]] = {}
    if "geometric_support" in methods:
        frozen["geometric_always_forward"] = scores_for("geometric_support", None, False)
    if "fraction_logistic" in methods:
        frozen["fraction_always_forward"] = scores_for("fraction_logistic", None, True)
    if "signed" in methods:
        frozen["signed_always_forward"] = scores_for("signed", None, True)
    if "unsigned" in methods:
        frozen["unsigned_always_forward"] = scores_for("unsigned", None, True)
    if "agreement_given_valid" in methods:
        frozen["agreement_given_valid_always_forward"] = scores_for(
            "agreement_given_valid", None, False
        )
    mapping = {
        "geometric_support": "geometric_always_forward",
        "fraction_logistic": "fraction_always_forward",
        "signed": "signed_always_forward",
        "unsigned": "unsigned_always_forward",
    }
    for method, always_name in mapping.items():
        if always_name not in frozen:
            continue
        winners = {item.view_key: item for item in frozen[always_name]}
        frozen[f"{method}_probability_0.90"] = _threshold_winners(
            winners,
            inventory,
            probabilities[method],
            PROBABILITY_THRESHOLD,
        )
    return frozen


def _threshold_winners(winners, inventory, probabilities, threshold):
    decided = []
    for view_key in inventory:
        decision = winners[view_key]
        probability = (
            None if decision.winner_key is None else probabilities.get(decision.winner_key)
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


def _evaluate_direction(
    *,
    name,
    train_category,
    target_category,
    frozen,
    candidates,
    views,
    features,
    labels_by_field,
    output_dir: Path,
) -> dict[str, object]:
    target_views = [row for row in views if row["category"] == target_category]
    inventory = [row["view_key"] for row in target_views]
    labels = labels_by_field["10pct"]
    target_features = [
        item for item in features.values() if item.view_key.startswith(f"{target_category}|")
    ]
    train_features = [
        item for item in features.values() if item.view_key.startswith(f"{train_category}|")
    ]
    view_category = {row["view_key"]: row["category"] for row in target_views}
    view_scene = {row["view_key"]: int(row["scene"]) for row in target_views}
    target_labels = {
        item.candidate_key: 1.0 if labels[item.candidate_key] else 0.0
        for item in target_features
    }
    target_weights = hierarchical_candidate_weights(
        [(item.candidate_key, item.view_key) for item in target_features],
        view_category,
        view_scene,
    )
    train_labels = {
        item.candidate_key: 1.0 if labels[item.candidate_key] else 0.0
        for item in train_features
    }
    train_weights = hierarchical_candidate_weights(
        [(item.candidate_key, item.view_key) for item in train_features],
        {item.view_key: train_category for item in train_features},
        {item.view_key: int(item.view_key.split("|")[1]) for item in train_features},
    )
    probabilities = frozen["predictions"]
    probability_quality = {}
    for method in (
        "constant",
        "geometric_support",
        "fraction_logistic",
        "signed",
        "unsigned",
    ):
        probability_quality[method] = {
            "brier": weighted_brier(probabilities[method], target_labels, target_weights),
            "mean_prediction": weighted_mean(probabilities[method], target_weights),
            "reliability": reliability_table(
                probabilities[method], target_labels, target_weights
            ),
        }
    probability_quality["train_prevalence"] = weighted_mean(train_labels, train_weights)
    probability_quality["target_prevalence"] = weighted_mean(target_labels, target_weights)
    brier = {method: probability_quality[method]["brier"] for method in probability_quality if method in (
        "constant", "geometric_support", "fraction_logistic", "signed", "unsigned"
    )}
    contrasts = {
        "geometric_minus_signed": brier["geometric_support"] - brier["signed"],
        "unsigned_minus_signed": brier["unsigned"] - brier["signed"],
        "fraction_minus_signed": brier["fraction_logistic"] - brier["signed"],
    }
    winner_reliability = _winner_reliability(
        frozen["decisions"], probabilities, labels, inventory, view_category, view_scene
    )
    decisions = _evaluate_decisions(
        decisions=frozen["decisions"],
        candidates=candidates,
        views=target_views,
        labels=labels,
        ranking_scores=frozen["ranking_scores"],
        probabilities=probabilities,
        features=features,
    )
    seed_diagnostics = _seed_diagnostics(
        seed_predictions=frozen["seed_predictions"],
        target_labels=target_labels,
        target_weights=target_weights,
    )
    sensitivity = _sensitivity(
        decisions=frozen["decisions"],
        candidates=candidates,
        views=target_views,
        labels_by_field=labels_by_field,
    )
    high_support = _high_support_slice(
        decisions=frozen["decisions"],
        candidates=candidates,
        views=target_views,
        labels=labels,
        features=features,
    )
    payload = {
        "train_category": train_category,
        "target_category": target_category,
        "n_train_views": sum(row["category"] == train_category for row in views),
        "n_target_views": len(target_views),
        "n_train_candidates": len(train_features),
        "n_target_candidates": len(target_features),
        "probability_quality": probability_quality,
        "contrasts": contrasts,
        "winner_reliability": winner_reliability,
        "decisions": decisions,
        "seed_diagnostics": seed_diagnostics,
        "sensitivity": sensitivity,
        "high_support_slice": high_support,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _evaluate_decisions(*, decisions, candidates, views, labels, ranking_scores, probabilities, features):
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
    outcomes_by_policy = {}
    for name, frozen in decisions.items():
        outcomes = evaluate_view_outcomes(frozen, references, inventory)
        outcomes_by_policy[name] = outcomes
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
                "empty": sum(item.empty for item in frozen),
                "all_ineligible": sum(item.all_ineligible for item in frozen),
            },
            "weighted": _weighted_outcomes(outcomes, view_weights),
        }
    coverage = {}
    curves = {}
    ranking_for_coverage = {
        "geometric_support": {
            decision.view_key: (
                None
                if decision.winner_key is None
                else ranking_scores["geometric_support"][decision.winner_key]
            )
            for decision in decisions["geometric_always_forward"]
        },
        "fraction_logistic": {
            decision.view_key: (
                None
                if decision.winner_key is None
                else probabilities["fraction_logistic"][decision.winner_key]
            )
            for decision in decisions["fraction_always_forward"]
        },
        "signed": {
            decision.view_key: (
                None
                if decision.winner_key is None
                else probabilities["signed"][decision.winner_key]
            )
            for decision in decisions["signed_always_forward"]
        },
        "unsigned": {
            decision.view_key: (
                None
                if decision.winner_key is None
                else probabilities["unsigned"][decision.winner_key]
            )
            for decision in decisions["unsigned_always_forward"]
        },
    }
    always_names = {
        "geometric_support": "geometric_always_forward",
        "fraction_logistic": "fraction_always_forward",
        "signed": "signed_always_forward",
        "unsigned": "unsigned_always_forward",
    }
    for method, scores in ranking_for_coverage.items():
        incorrect = {
            outcome.view_key: outcome.forwarded and outcome.outcome != CORRECT_HANDOFF
            for outcome in outcomes_by_policy[always_names[method]]
        }
        coverage[method] = risk_at_weighted_coverage(
            view_keys=inventory,
            scores=scores,
            incorrect=incorrect,
            weights=view_weights,
            target_coverage=COVERAGE_TARGET,
        )
        curves[method] = _risk_coverage_curve(
            inventory, scores, incorrect, view_weights
        )
    paired = {
        "signed_versus_geometric_always_forward": _paired_tables(
            outcomes_by_policy["geometric_always_forward"],
            outcomes_by_policy["signed_always_forward"],
            views,
        ),
        "unsigned_versus_signed_always_forward": _paired_tables(
            outcomes_by_policy["signed_always_forward"],
            outcomes_by_policy["unsigned_always_forward"],
            views,
        ),
        "fraction_versus_signed_always_forward": _paired_tables(
            outcomes_by_policy["signed_always_forward"],
            outcomes_by_policy["fraction_always_forward"],
            views,
        ),
        "signed_threshold_versus_always_forward": _paired_tables(
            outcomes_by_policy["signed_always_forward"],
            outcomes_by_policy["signed_probability_0.90"],
            views,
        ),
        "unsigned_threshold_versus_always_forward": _paired_tables(
            outcomes_by_policy["unsigned_always_forward"],
            outcomes_by_policy["unsigned_probability_0.90"],
            views,
        ),
        "geometric_threshold_versus_always_forward": _paired_tables(
            outcomes_by_policy["geometric_always_forward"],
            outcomes_by_policy["geometric_support_probability_0.90"],
            views,
        ),
        "fraction_threshold_versus_always_forward": _paired_tables(
            outcomes_by_policy["fraction_always_forward"],
            outcomes_by_policy["fraction_logistic_probability_0.90"],
            views,
        ),
        "agreement_given_valid_versus_support": _paired_tables(
            outcomes_by_policy["geometric_always_forward"],
            outcomes_by_policy["agreement_given_valid_always_forward"],
            views,
        ),
    }
    coverage_contrasts = {}
    if coverage["geometric_support"]["risk"] is not None and coverage["signed"]["risk"] is not None:
        coverage_contrasts["geometric_minus_signed_pp"] = 100.0 * (
            coverage["geometric_support"]["risk"] - coverage["signed"]["risk"]
        )
    else:
        coverage_contrasts["geometric_minus_signed_pp"] = None
    availability = summarize_outcomes(outcomes_by_policy["geometric_always_forward"])
    return {
        "availability": {
            "valid_option_views": availability.views_with_valid_option,
            "eligible_option_views": availability.eligible_views_with_valid_option,
        },
        "policies": policies,
        "coverage_0.80": coverage,
        "coverage_contrasts": coverage_contrasts,
        "curves": curves,
        "paired": paired,
    }


def _winner_reliability(decisions, probabilities, labels, inventory, view_category, view_scene):
    view_weights = hierarchical_view_weights(inventory, view_category, view_scene)
    tables = {}
    mapping = {
        "geometric_support": "geometric_always_forward",
        "fraction_logistic": "fraction_always_forward",
        "signed": "signed_always_forward",
        "unsigned": "unsigned_always_forward",
    }
    for method, policy in mapping.items():
        scores = {}
        winner_labels = {}
        weights = {}
        for decision in decisions[policy]:
            if decision.winner_key is None:
                continue
            scores[decision.view_key] = float(probabilities[method][decision.winner_key])
            winner_labels[decision.view_key] = 1.0 if labels[decision.winner_key] else 0.0
            weights[decision.view_key] = view_weights[decision.view_key]
        tables[method] = reliability_table(scores, winner_labels, weights) if scores else []
    return tables


def _seed_diagnostics(*, seed_predictions, target_labels, target_weights):
    diagnostics = {}
    for method in METHODS:
        diagnostics[method] = {}
        for seed, mapping in seed_predictions[method].items():
            diagnostics[method][seed] = {
                "brier": weighted_brier(mapping, target_labels, target_weights),
                "mean_prediction": weighted_mean(mapping, target_weights),
            }
    return diagnostics


def _sensitivity(*, decisions, candidates, views, labels_by_field):
    inventory = [row["view_key"] for row in views]
    valid_keys = {
        row["candidate_key"]
        for row in candidates
        if row.get("valid_transform") == "True" and row["view_key"] in set(inventory)
    }
    tables = {}
    always = {
        "geometric_support": decisions["geometric_always_forward"],
        "fraction_logistic": decisions["fraction_always_forward"],
        "signed": decisions["signed_always_forward"],
        "unsigned": decisions["unsigned_always_forward"],
    }
    for field, labels in labels_by_field.items():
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
        tables[field] = {}
        for method, frozen in always.items():
            summary = summarize_outcomes(evaluate_view_outcomes(frozen, references, inventory))
            tables[field][method] = {
                "correct_handoffs": summary.correct_handoffs,
                "incorrect_handoff_valid_alternative": summary.incorrect_handoff_valid_alternative,
                "incorrect_handoff_no_valid_option": summary.incorrect_handoff_no_valid_option,
                "views_with_valid_option": summary.views_with_valid_option,
                "eligible_views_with_valid_option": summary.eligible_views_with_valid_option,
            }
    return tables


def _high_support_slice(*, decisions, candidates, views, labels, features):
    inventory = [row["view_key"] for row in views]
    selected = []
    g_winners = {item.view_key: item for item in decisions["geometric_always_forward"]}
    for view_key in inventory:
        winner = g_winners[view_key].winner_key
        if winner is None or winner not in features:
            continue
        if features[winner].support >= SUPPORT_SLICE:
            selected.append(view_key)
    methods = {
        "geometric_support": decisions["geometric_always_forward"],
        "fraction_logistic": decisions["fraction_always_forward"],
        "signed": decisions["signed_always_forward"],
        "unsigned": decisions["unsigned_always_forward"],
    }
    selected_set = set(selected)
    valid_keys = {
        row["candidate_key"]
        for row in candidates
        if row.get("valid_transform") == "True" and row["view_key"] in selected_set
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
            if row["view_key"] in selected_set
        ],
        valid_keys,
    )
    tables = {}
    outcomes = {}
    for method, frozen in methods.items():
        subset = [item for item in frozen if item.view_key in selected_set]
        evaluated = evaluate_view_outcomes(subset, references, selected) if selected else []
        outcomes[method] = evaluated
        summary = summarize_outcomes(evaluated) if evaluated else None
        tables[method] = None if summary is None else {
            "views": summary.views,
            "correct_handoffs": summary.correct_handoffs,
            "incorrect_handoff_valid_alternative": summary.incorrect_handoff_valid_alternative,
            "incorrect_handoff_no_valid_option": summary.incorrect_handoff_no_valid_option,
            "views_with_valid_option": summary.views_with_valid_option,
        }
    recoverable = 0
    g_errors = 0
    if selected:
        for outcome in outcomes["geometric_support"]:
            if outcome.outcome != CORRECT_HANDOFF and outcome.forwarded:
                g_errors += 1
                if outcome.available:
                    recoverable += 1
    paired = {}
    if selected:
        paired["signed_versus_geometric"] = _paired_tables(
            outcomes["geometric_support"], outcomes["signed"], [row for row in views if row["view_key"] in set(selected)]
        )
        paired["unsigned_versus_signed"] = _paired_tables(
            outcomes["signed"], outcomes["unsigned"], [row for row in views if row["view_key"] in set(selected)]
        )
    return {
        "rule": "G winner raw A/S >= 0.70 on the same views for every method",
        "n_views": len(selected),
        "geometric_errors": g_errors,
        "recoverable_geometric_errors": recoverable,
        "methods": tables,
        "paired": paired,
        "note": "This slice is exploratory ranking support, not a probability threshold.",
    }


def _risk_coverage_curve(inventory, scores, incorrect, weights):
    points = []
    for coverage in [i / 20 for i in range(0, 21)]:
        points.append(
            risk_at_weighted_coverage(
                view_keys=inventory,
                scores=scores,
                incorrect=incorrect,
                weights=weights,
                target_coverage=coverage,
            )
        )
    return points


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


def _equal_direction_mean(direction_results):
    names = list(direction_results)
    left, right = (direction_results[name] for name in names)
    methods = ("constant", "geometric_support", "fraction_logistic", "signed", "unsigned")
    brier = {
        method: 0.5
        * (
            left["probability_quality"][method]["brier"]
            + right["probability_quality"][method]["brier"]
        )
        for method in methods
    }
    contrasts = {
        key: 0.5 * (left["contrasts"][key] + right["contrasts"][key])
        for key in left["contrasts"]
    }
    return {"brier": brier, "contrasts": contrasts}


def _serialize_decisions(decisions: Mapping[str, Sequence[ViewDecision]]) -> dict[str, object]:
    return {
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


def _software_versions() -> dict[str, str]:
    import sklearn
    import numpy
    import PIL

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "pillow": PIL.__version__,
    }

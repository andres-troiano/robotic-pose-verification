"""Reconstruct one ROBI view from original CAD, depth and PPF inputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_inventory import CATEGORIES
from pose_verification.datasets.robi_scene import (
    load_scene_view,
    pose_names_follow_numeric_order,
)
from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    select_view_decisions,
)
from pose_verification.evaluation.alignment import (
    VERIFIED_OBJECT_TO_WORLD,
    as_object_to_world,
    verify_object_to_world_convention,
)
from pose_verification.evaluation.displacement import identity_symmetry, match_candidate
from pose_verification.evaluation.handoffs import (
    CandidateReference,
    evaluate_view_outcomes,
    operational_references,
    summarize_outcomes,
)
from pose_verification.evaluation.labels import TOLERANCES, label_candidate
from pose_verification.evaluation.overlay import write_candidate_overlay
from pose_verification.evaluation.evidence_cache import (
    encode_candidate_map,
    verify_cached_candidate,
    write_view_cache,
)
from pose_verification.evaluation.support import (
    evidence_maps,
    score_rendered_support,
)
from pose_verification.geometry.camera import CameraIntrinsics
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.symmetry import axis_alignment_report, sixfold_local_y
from pose_verification.geometry.transforms import (
    CAMERA_POLICIES,
    CAMERA_POLICY_STRICT,
    PPF_POLICIES,
    PPF_POLICY_ORIENTED,
    camera_policy_record,
    check_ppf_transform,
    object_to_camera,
    ppf_policy_record,
)
from pose_verification.rendering.depth import render_depth

SUPPORT_THRESHOLD = 0.70
DIAGNOSTIC_MODES = ("full", "lean")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruct one ROBI view without using the pilot CSV."
    )
    parser.add_argument("--cad", required=True, type=Path)
    parser.add_argument("--depth", required=True, type=Path)
    parser.add_argument("--depth-meta", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--view-list", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--category", default="tube_fitting")
    parser.add_argument("--scene", default=4, type=int)
    parser.add_argument("--sensor", default="Ensenso")
    parser.add_argument("--generator", default="PPF")
    parser.add_argument("--view", default=10, type=int)
    parser.add_argument("--overlay-candidates", nargs=2, type=int, default=None)
    parser.add_argument(
        "--ppf-policy",
        choices=PPF_POLICIES,
        default=PPF_POLICY_ORIENTED,
    )
    parser.add_argument(
        "--diagnostics",
        choices=DIAGNOSTIC_MODES,
        default="full",
    )
    parser.add_argument(
        "--camera-policy",
        choices=CAMERA_POLICIES,
        default=CAMERA_POLICY_STRICT,
    )
    args = parser.parse_args(argv)
    if args.category not in CATEGORIES:
        print(f"unsupported category: {args.category}", file=sys.stderr)
        return 1
    overlay = tuple(args.overlay_candidates) if args.overlay_candidates else None
    reconstruct_observation(
        cad_path=args.cad,
        depth_path=args.depth,
        depth_meta_path=args.depth_meta,
        camera_path=args.camera,
        annotation_path=args.annotations,
        prediction_path=args.predictions,
        view_list_path=args.view_list,
        output_dir=args.output_dir,
        category=args.category,
        scene=args.scene,
        sensor=args.sensor,
        generator=args.generator,
        view=args.view,
        overlay_candidates=overlay,
        ppf_policy=args.ppf_policy,
        diagnostics=args.diagnostics,
        camera_policy=args.camera_policy,
    )
    print(f"wrote {args.output_dir}")
    return 0


def reconstruct_observation(
    *,
    cad_path: Path,
    depth_path: Path,
    depth_meta_path: Path,
    camera_path: Path,
    annotation_path: Path,
    prediction_path: Path,
    view_list_path: Path,
    output_dir: Path,
    category: str,
    scene: int,
    sensor: str,
    generator: str,
    view: int,
    overlay_candidates: tuple[int, int] | None = None,
    ppf_policy: str = PPF_POLICY_ORIENTED,
    diagnostics: str = "full",
    mesh: TriangleMesh | None = None,
    intrinsics: CameraIntrinsics | None = None,
    annotations_world=None,
    view_listed: bool | None = None,
    refuse_overwrite: bool = True,
    cache_evidence: bool = False,
    camera_policy: str = CAMERA_POLICY_STRICT,
) -> dict[str, object]:
    if ppf_policy not in PPF_POLICIES:
        raise ValueError(f"unknown PPF policy: {ppf_policy}")
    if camera_policy not in CAMERA_POLICIES:
        raise ValueError(f"unknown camera policy: {camera_policy}")
    if diagnostics not in DIAGNOSTIC_MODES:
        raise ValueError(f"unknown diagnostics mode: {diagnostics}")
    _prepare_output_dir(output_dir, refuse_overwrite=refuse_overwrite)

    started = time.perf_counter()
    load_started = started
    spec = CATEGORIES[category]
    scene_view = load_scene_view(
        cad_path=cad_path,
        depth_path=depth_path,
        depth_meta_path=depth_meta_path,
        camera_path=camera_path,
        annotation_path=annotation_path,
        prediction_path=prediction_path,
        view_list_path=view_list_path,
        category=category,
        scene=scene,
        sensor=sensor,
        view=view,
        ppf_policy=ppf_policy,
        mesh=mesh,
        intrinsics=intrinsics,
        annotations_world=annotations_world,
        view_listed=view_listed,
        camera_policy=camera_policy,
    )
    _validate_loaded_view(scene_view, category=category, scene=scene, view=view)
    load_s = time.perf_counter() - load_started

    alignment_started = time.perf_counter()
    stored_annotations = [pose.matrix for pose in scene_view.annotations_world]
    stored_predictions = [pose.matrix for pose in scene_view.predictions_world]
    prediction_check = lambda matrix: check_ppf_transform(matrix, ppf_policy)
    if diagnostics == "full":
        alignment = verify_object_to_world_convention(
            scene_view.mesh,
            scene_view.camera_pose_world,
            stored_annotations,
            scene_view.depth,
            scene_view.intrinsics,
            family="annotation",
            camera_policy=camera_policy,
        )
        valid_predictions = [
            pose.matrix for pose in scene_view.predictions_world if pose.check.valid
        ]
        if valid_predictions:
            prediction_alignment = verify_object_to_world_convention(
                scene_view.mesh,
                scene_view.camera_pose_world,
                valid_predictions,
                scene_view.depth,
                scene_view.intrinsics,
                pose_check=prediction_check,
                family="prediction",
                camera_policy=camera_policy,
            )
        else:
            prediction_alignment = []
    else:
        alignment = []
        prediction_alignment = []
    alignment_s = time.perf_counter() - alignment_started

    annotations = [
        as_object_to_world(pose.matrix, VERIFIED_OBJECT_TO_WORLD)
        for pose in scene_view.annotations_world
        if pose.check.valid
    ]
    predictions = [
        as_object_to_world(pose.matrix, VERIFIED_OBJECT_TO_WORLD)
        for pose in scene_view.predictions_world
    ]

    view_key = f"{category}|{scene}|{sensor}|{generator}|{view}"
    render_started = time.perf_counter()
    candidate_rows: list[dict[str, object]] = []
    scores: list[CandidateScore] = []
    coverage_scores: list[CandidateScore] = []
    rendered_by_index = {}
    evidence_by_index = {}
    skipped_nonpositive = 0
    for pose, prediction in zip(predictions, scene_view.predictions_world, strict=True):
        candidate_key = f"{view_key}|{prediction.index0}"
        valid_transform = prediction.check.valid
        if valid_transform:
            camera_pose = object_to_camera(
                scene_view.camera_pose_world, pose, camera_policy=camera_policy
            )
            rendered = render_depth(scene_view.mesh, camera_pose, scene_view.intrinsics)
            skipped_nonpositive += rendered.skipped_nonpositive_triangles
            support = score_rendered_support(scene_view.depth, rendered)
            if not support.partitions():
                raise RuntimeError(
                    f"evidence counts do not partition candidate {candidate_key}"
                )
        else:
            rendered = None
            support = None
        eligible = bool(valid_transform and support is not None and support.eligible)
        ranking_score = 0.0 if support is None else support.score
        scores.append(
            CandidateScore(
                candidate_key=candidate_key,
                view_key=view_key,
                score=ranking_score,
                eligible=eligible,
            )
        )
        agreement_given_valid = (
            None if support is None else support.agreement_given_valid
        )
        coverage_scores.append(
            CandidateScore(
                candidate_key=candidate_key,
                view_key=view_key,
                score=0.0 if agreement_given_valid is None else agreement_given_valid,
                eligible=eligible and agreement_given_valid is not None,
            )
        )
        rendered_by_index[prediction.index0] = rendered
        if rendered is not None:
            evidence_by_index[prediction.index0] = evidence_maps(scene_view.depth, rendered)
        elif cache_evidence:
            evidence_by_index[prediction.index0] = None
        candidate_rows.append(
            _candidate_row(
                view_key=view_key,
                category=category,
                scene=scene,
                prediction=prediction,
                candidate_key=candidate_key,
                support=support,
                eligible=eligible,
                rendered=rendered,
            )
        )
    render_s = time.perf_counter() - render_started

    select_started = time.perf_counter()
    always = select_view_decisions(scores, [view_key], threshold=None, seed=TIE_BREAK_SEED)
    cutoff = select_view_decisions(
        scores, [view_key], threshold=SUPPORT_THRESHOLD, seed=TIE_BREAK_SEED
    )
    coverage_rank = select_view_decisions(
        coverage_scores, [view_key], threshold=None, seed=TIE_BREAK_SEED
    )
    rank = {
        key: index
        for index, key in enumerate(always[0].ranked_eligible_keys, start=1)
    }
    coverage_ranks = {
        key: index
        for index, key in enumerate(coverage_rank[0].ranked_eligible_keys, start=1)
    }
    for row in candidate_rows:
        row["rank"] = rank.get(str(row["candidate_key"]), "")
        row["rank_agreement_given_valid"] = coverage_ranks.get(str(row["candidate_key"]), "")

    decisions = {
        "view_key": view_key,
        "ppf_policy": ppf_policy,
        "diagnostics": diagnostics,
        "always_forward": _decision_payload(always[0]),
        "support_ge_0.70": _decision_payload(cutoff[0]),
        "agreement_given_valid": _decision_payload(coverage_rank[0]),
        "tie_break_seed": TIE_BREAK_SEED,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "candidates.csv", candidate_rows)
    (output_dir / "decisions.json").write_text(
        json.dumps(decisions, indent=2) + "\n",
        encoding="utf-8",
    )
    select_s = time.perf_counter() - select_started

    label_started = time.perf_counter()
    symmetries = (
        sixfold_local_y() if spec.symmetry == "sixfold_local_y" else identity_symmetry()
    )
    identity = identity_symmetry()
    reference_rows: list[dict[str, object]] = []
    references_by_tolerance: dict[str, list[CandidateReference]] = {
        tolerance.name: [] for tolerance in TOLERANCES
    }
    identity_references_10: list[CandidateReference] = []
    valid_transform_keys: set[str] = set()
    for pose, prediction in zip(predictions, scene_view.predictions_world, strict=True):
        candidate_key = f"{view_key}|{prediction.index0}"
        labels_defined = bool(np.isfinite(pose).all())
        if labels_defined:
            identity_match = match_candidate(scene_view.mesh, pose, annotations, identity)
            symmetry_match = match_candidate(scene_view.mesh, pose, annotations, symmetries)
            labels = {
                tolerance.name: label_candidate(
                    symmetry_match.error_mm,
                    spec.diameter_mm,
                    tolerance,
                )
                for tolerance in TOLERANCES
            }
            identity_label_10 = label_candidate(
                identity_match.error_mm, spec.diameter_mm, TOLERANCES[2]
            )
        else:
            identity_match = None
            symmetry_match = None
            labels = {tolerance.name: False for tolerance in TOLERANCES}
            identity_label_10 = False
        if prediction.check.valid:
            valid_transform_keys.add(candidate_key)
            for tolerance in TOLERANCES:
                references_by_tolerance[tolerance.name].append(
                    CandidateReference(
                        candidate_key=candidate_key,
                        view_key=view_key,
                        valid=bool(labels[tolerance.name]) if labels_defined else False,
                        displacement_mm=(
                            float("inf")
                            if symmetry_match is None
                            else symmetry_match.error_mm
                        ),
                    )
                )
            identity_references_10.append(
                CandidateReference(
                    candidate_key=candidate_key,
                    view_key=view_key,
                    valid=bool(identity_label_10) if labels_defined else False,
                    displacement_mm=(
                        float("inf") if identity_match is None else identity_match.error_mm
                    ),
                )
            )
        reference_rows.append(
            {
                "view_key": view_key,
                "category": category,
                "scene": scene,
                "candidate_index0": prediction.index0,
                "candidate_key": candidate_key,
                "valid_transform": prediction.check.valid,
                "diagnostic_label": not prediction.check.valid,
                "max_displacement_no_sym_mm": (
                    "" if identity_match is None else identity_match.error_mm
                ),
                "max_displacement_sym_mm": (
                    "" if symmetry_match is None else symmetry_match.error_mm
                ),
                "matched_gt_index0": (
                    "" if symmetry_match is None else symmetry_match.instance_index0
                ),
                "symmetry_index0": (
                    "" if symmetry_match is None else symmetry_match.symmetry_index0
                ),
                "symmetry_tied": "" if symmetry_match is None else symmetry_match.tied,
                "identity_matched_gt_index0": (
                    "" if identity_match is None else identity_match.instance_index0
                ),
                "label_identity_10pct": (
                    "" if identity_match is None else identity_label_10
                ),
                **{
                    f"label_{name}": ("" if symmetry_match is None else labels[name])
                    for name in labels
                },
            }
        )

    operational = {
        tolerance.name: operational_references(
            [
                CandidateReference(
                    candidate_key=row["candidate_key"],
                    view_key=view_key,
                    valid=str(row[f"label_{tolerance.name}"]) == "True",
                    displacement_mm=(
                        float("inf")
                        if row["max_displacement_sym_mm"] == ""
                        else float(row["max_displacement_sym_mm"])
                    ),
                )
                for row in reference_rows
            ],
            valid_transform_keys,
        )
        for tolerance in TOLERANCES
    }
    outcomes = {
        tolerance.name: {
            "always_forward": evaluate_view_outcomes(
                always, operational[tolerance.name], [view_key]
            )[0],
            "support_ge_0.70": evaluate_view_outcomes(
                cutoff, operational[tolerance.name], [view_key]
            )[0],
            "agreement_given_valid": evaluate_view_outcomes(
                coverage_rank, operational[tolerance.name], [view_key]
            )[0],
        }
        for tolerance in TOLERANCES
    }
    identity_always = evaluate_view_outcomes(always, identity_references_10, [view_key])[0]
    decisions["outcomes"] = {
        name: {policy: outcome.outcome for policy, outcome in policies.items()}
        for name, policies in outcomes.items()
    }
    decisions["first_valid_rank_10pct"] = outcomes["10pct"]["always_forward"].first_valid_rank
    decisions["identity_always_forward_10pct"] = identity_always.outcome
    label_s = time.perf_counter() - label_started

    cache_started = time.perf_counter()
    if cache_evidence:
        cached_maps = []
        native_shape = scene_view.depth.depth_mm.shape
        for row, prediction in zip(candidate_rows, scene_view.predictions_world, strict=True):
            evidence = evidence_by_index.get(prediction.index0)
            cached = encode_candidate_map(
                candidate_key=str(row["candidate_key"]),
                evidence=evidence,
                native_shape=native_shape,
                valid_transform=bool(prediction.check.valid),
            )
            support_counts = None
            if prediction.check.valid:
                support_counts = {
                    "silhouette_pixels": int(row["silhouette_pixels"]),
                    "agreement": int(row["agreement"]),
                    "nearer": int(row["nearer"]),
                    "farther": int(row["farther"]),
                    "missing": int(row["missing"]),
                }
            verify_cached_candidate(cached, evidence, support_counts)
            cached_maps.append(cached)
        write_view_cache(
            output_dir / "evidence.npz",
            cached_maps,
            native_shape=native_shape,
        )
    cache_s = time.perf_counter() - cache_started

    write_started = time.perf_counter()
    _write_csv(output_dir / "references.csv", reference_rows)
    (output_dir / "decisions.json").write_text(
        json.dumps(decisions, indent=2) + "\n",
        encoding="utf-8",
    )

    if (
        overlay_candidates is not None
        and overlay_candidates[0] in evidence_by_index
        and overlay_candidates[1] in evidence_by_index
    ):
        index_a, index_b = overlay_candidates
        write_candidate_overlay(
            output_dir / f"candidates_{index_a}_{index_b}.png",
            scene_view.depth.depth_mm,
            evidence_by_index[index_a],
            evidence_by_index[index_b],
            score_rendered_support(scene_view.depth, rendered_by_index[index_a]),
            score_rendered_support(scene_view.depth, rendered_by_index[index_b]),
            title_a=f"candidate {index_a}",
            title_b=f"candidate {index_b}",
            error_a_mm=next(
                float(row["max_displacement_sym_mm"])
                for row in reference_rows
                if row["candidate_index0"] == index_a
            ),
            error_b_mm=next(
                float(row["max_displacement_sym_mm"])
                for row in reference_rows
                if row["candidate_index0"] == index_b
            ),
        )

    elapsed = time.perf_counter() - started
    write_s = time.perf_counter() - write_started
    manifest = {
        "view_key": view_key,
        "ppf_policy": ppf_policy_record(ppf_policy),
        "camera_policy": camera_policy_record(camera_policy),
        "diagnostics": diagnostics,
        "frame_convention": "object_to_world",
        "inputs": {
            "cad": _file_record(cad_path),
            "depth": _file_record(depth_path),
            "depth_meta": _file_record(depth_meta_path),
            "camera": _file_record(camera_path),
            "annotations": _file_record(annotation_path),
            "predictions": _file_record(prediction_path),
            "view_list": _file_record(view_list_path),
        },
        "view_listed": scene_view.view_listed,
        "camera_check": scene_view.camera_check.__dict__,
        "n_annotations": len(scene_view.annotations_world),
        "n_predictions": len(scene_view.predictions_world),
        "n_valid_predictions": sum(
            pose.check.valid for pose in scene_view.predictions_world
        ),
        "annotation_order_numeric": pose_names_follow_numeric_order(
            scene_view.annotations_world
        ),
        "prediction_order_numeric": pose_names_follow_numeric_order(
            scene_view.predictions_world
        ),
        "invalid_annotations": [
            pose.name for pose in scene_view.annotations_world if not pose.check.valid
        ],
        "invalid_predictions": [
            pose.name for pose in scene_view.predictions_world if not pose.check.valid
        ],
        "unit_determinant_flags": [
            pose.name
            for pose in scene_view.predictions_world
            if pose.check.unit_determinant_flag
        ],
        "stored_annotation_convention": "object_to_world",
        "stored_prediction_convention": "object_to_world",
        "alignment": [stats.__dict__ for stats in alignment],
        "prediction_alignment": [stats.__dict__ for stats in prediction_alignment],
        "axis_report": axis_alignment_report(scene_view.mesh)
        if diagnostics == "full" and spec.symmetry == "sixfold_local_y"
        else None,
        "diameter_mm": spec.diameter_mm,
        "symmetry": spec.symmetry,
        "mesh_vertices": scene_view.mesh.n_vertices,
        "mesh_faces": scene_view.mesh.n_faces,
        "intrinsics": scene_view.intrinsics.__dict__,
        "skipped_nonpositive_triangles": skipped_nonpositive,
        "always_forward": summarize_outcomes(
            [outcomes["10pct"]["always_forward"]]
        ).__dict__,
        "support_ge_0.70": summarize_outcomes(
            [outcomes["10pct"]["support_ge_0.70"]]
        ).__dict__,
        "acceptable_10pct": int(
            sum(
                1
                for row in reference_rows
                if row["valid_transform"] and row["label_10pct"] is True
            )
        ),
        "runtime_s": elapsed,
        "runtime_stages_s": {
            "load": load_s,
            "alignment": alignment_s,
            "isolated_render_and_evidence": render_s,
            "selection": select_s,
            "reference_labels": label_s,
            "evidence_cache": cache_s,
            "write": write_s,
        },
        "empty_predictions": len(scene_view.predictions_world) == 0,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return {
        "view_key": view_key,
        "candidates": candidate_rows,
        "references": reference_rows,
        "decisions": decisions,
        "manifest": manifest,
        "outcomes": outcomes,
        "identity_always": identity_always,
        "runtime_s": elapsed,
        "runtime_stages_s": manifest["runtime_stages_s"],
        "input_bytes": sum(
            path.stat().st_size
            for path in (
                cad_path,
                depth_path,
                depth_meta_path,
                camera_path,
                annotation_path,
                prediction_path,
                view_list_path,
            )
        ),
    }


def _validate_loaded_view(scene_view, *, category: str, scene: int, view: int) -> None:
    if scene_view.category != category or scene_view.scene != scene or scene_view.view != view:
        raise ValueError("loaded view identifiers do not match the requested observation")
    if not scene_view.view_listed:
        raise ValueError(f"view {view} is not listed for this sensor")
    if not scene_view.camera_check.valid:
        raise ValueError(f"invalid camera transform: {scene_view.camera_check.reasons}")
    if scene_view.intrinsics.width <= 0 or scene_view.intrinsics.height <= 0:
        raise ValueError("camera metadata has a nonpositive image size")
    if scene_view.depth.depth_mm.shape != (
        scene_view.intrinsics.height,
        scene_view.intrinsics.width,
    ):
        raise ValueError("depth integrity check failed")
    if not pose_names_follow_numeric_order(scene_view.annotations_world):
        raise ValueError("annotation identifiers are not in numeric order")
    if not pose_names_follow_numeric_order(scene_view.predictions_world):
        raise ValueError("prediction identifiers are not in numeric order")


def _candidate_row(
    *,
    view_key: str,
    category: str,
    scene: int,
    prediction,
    candidate_key: str,
    support,
    eligible: bool,
    rendered,
) -> dict[str, object]:
    valid_transform = prediction.check.valid
    off_image = bool(valid_transform and support is not None and support.silhouette_pixels == 0)
    zero_valid_returns = bool(
        valid_transform
        and support is not None
        and support.silhouette_pixels > 0
        and support.valid_returns == 0
    )
    return {
        "view_key": view_key,
        "category": category,
        "scene": scene,
        "candidate_index0": prediction.index0,
        "candidate_key": candidate_key,
        "valid_transform": valid_transform,
        "transform_reasons": ",".join(prediction.check.reasons),
        "unit_determinant_flag": prediction.check.unit_determinant_flag,
        "score_defined": support is not None,
        "off_image": off_image,
        "zero_valid_returns": zero_valid_returns,
        "silhouette_pixels": "" if support is None else support.silhouette_pixels,
        "agreement": "" if support is None else support.agreement,
        "nearer": "" if support is None else support.nearer,
        "farther": "" if support is None else support.farther,
        "missing": "" if support is None else support.missing,
        "valid_returns": "" if support is None else support.valid_returns,
        "coverage": "" if support is None or support.coverage is None else support.coverage,
        "agreement_given_valid": (
            ""
            if support is None or support.agreement_given_valid is None
            else support.agreement_given_valid
        ),
        "farther_given_valid": (
            ""
            if support is None or support.farther_given_valid is None
            else support.farther_given_valid
        ),
        "support": "" if support is None else support.score,
        "eligible": eligible,
        "skipped_nonpositive_triangles": (
            "" if rendered is None else rendered.skipped_nonpositive_triangles
        ),
    }


def _prepare_output_dir(output_dir: Path, *, refuse_overwrite: bool) -> None:
    if refuse_overwrite and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite existing reconstruction outputs: {output_dir}"
        )


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _decision_payload(decision) -> dict:
    return {
        "winner_key": decision.winner_key,
        "winner_score": decision.winner_score,
        "forwarded": decision.forwarded,
        "ranked_eligible_keys": list(decision.ranked_eligible_keys),
        "tie_broken": decision.tie_broken,
        "empty": decision.empty,
        "all_ineligible": decision.all_ineligible,
    }


def _file_record(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


if __name__ == "__main__":
    raise SystemExit(main())

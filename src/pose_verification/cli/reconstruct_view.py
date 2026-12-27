"""Reconstruct one ROBI view from original CAD, depth and PPF inputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_scene import load_scene_view
from pose_verification.decisions.selection import (
    TIE_BREAK_SEED,
    CandidateScore,
    select_view_decisions,
)
from pose_verification.evaluation.alignment import (
    as_object_to_world,
    choose_object_to_world_convention,
)
from pose_verification.evaluation.displacement import identity_symmetry, match_candidate
from pose_verification.evaluation.handoffs import (
    CandidateReference,
    evaluate_view_outcomes,
    summarize_outcomes,
)
from pose_verification.evaluation.labels import TOLERANCES, label_candidate
from pose_verification.evaluation.overlay import write_candidate_overlay
from pose_verification.evaluation.support import evidence_maps, score_rendered_support
from pose_verification.geometry.symmetry import axis_alignment_report, sixfold_local_y
from pose_verification.geometry.transforms import object_to_camera
from pose_verification.rendering.depth import render_depth

TUBE_FITTING_DIAMETER_MM = 24.5
VIEW_CATEGORY = "tube_fitting"
VIEW_SCENE = 4
VIEW_SENSOR = "Ensenso"
VIEW_GENERATOR = "PPF"
VIEW_ID = 10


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
    args = parser.parse_args(argv)

    scene = load_scene_view(
        cad_path=args.cad,
        depth_path=args.depth,
        depth_meta_path=args.depth_meta,
        camera_path=args.camera,
        annotation_path=args.annotations,
        prediction_path=args.predictions,
        view_list_path=args.view_list,
        category=VIEW_CATEGORY,
        scene=VIEW_SCENE,
        sensor=VIEW_SENSOR,
        view=VIEW_ID,
    )
    if not scene.view_listed:
        print("view 10 is not listed for this sensor", file=sys.stderr)
        return 1
    if not scene.camera_check.valid:
        print(f"invalid camera transform: {scene.camera_check.reasons}", file=sys.stderr)
        return 1

    stored_annotations = [pose.matrix for pose in scene.annotations_world]
    stored_predictions = [pose.matrix for pose in scene.predictions_world]
    stored_is_object_to_world, alignment = choose_object_to_world_convention(
        scene.mesh,
        scene.camera_pose_world,
        stored_annotations,
        scene.depth,
        scene.intrinsics,
    )
    prediction_is_object_to_world, prediction_alignment = choose_object_to_world_convention(
        scene.mesh,
        scene.camera_pose_world,
        stored_predictions,
        scene.depth,
        scene.intrinsics,
    )
    annotations = [
        as_object_to_world(pose.matrix, stored_is_object_to_world)
        for pose in scene.annotations_world
    ]
    predictions = [
        as_object_to_world(pose.matrix, prediction_is_object_to_world)
        for pose in scene.predictions_world
    ]

    view_key = f"{VIEW_CATEGORY}|{VIEW_SCENE}|{VIEW_SENSOR}|{VIEW_GENERATOR}|{VIEW_ID}"
    candidate_rows = []
    scores = []
    rendered_by_index = {}
    evidence_by_index = {}
    for pose, prediction in zip(predictions, scene.predictions_world, strict=True):
        camera_pose = object_to_camera(scene.camera_pose_world, pose)
        rendered = render_depth(scene.mesh, camera_pose, scene.intrinsics)
        support = score_rendered_support(scene.depth, rendered)
        candidate_key = f"{view_key}|{prediction.index0}"
        scores.append(
            CandidateScore(
                candidate_key=candidate_key,
                view_key=view_key,
                score=support.score,
                eligible=support.eligible and prediction.check.valid,
            )
        )
        rendered_by_index[prediction.index0] = rendered
        evidence_by_index[prediction.index0] = evidence_maps(scene.depth, rendered)
        candidate_rows.append(
            {
                "candidate_index0": prediction.index0,
                "candidate_key": candidate_key,
                "valid_transform": prediction.check.valid,
                "transform_reasons": ",".join(prediction.check.reasons),
                "silhouette_pixels": support.silhouette_pixels,
                "agreement": support.agreement,
                "nearer": support.nearer,
                "farther": support.farther,
                "missing": support.missing,
                "support": support.score,
                "eligible": support.eligible and prediction.check.valid,
            }
        )

    always = select_view_decisions(scores, [view_key], threshold=None, seed=TIE_BREAK_SEED)
    cutoff = select_view_decisions(scores, [view_key], threshold=0.70, seed=TIE_BREAK_SEED)

    axis_report = axis_alignment_report(scene.mesh)
    symmetries = sixfold_local_y()
    identity = identity_symmetry()
    reference_rows = []
    references_10 = []
    for pose, prediction in zip(predictions, scene.predictions_world, strict=True):
        identity_match = match_candidate(scene.mesh, pose, annotations, identity)
        symmetry_match = match_candidate(scene.mesh, pose, annotations, symmetries)
        labels = {
            tolerance.name: label_candidate(
                symmetry_match.error_mm,
                TUBE_FITTING_DIAMETER_MM,
                tolerance,
            )
            for tolerance in TOLERANCES
        }
        references_10.append(
            CandidateReference(
                candidate_key=f"{view_key}|{prediction.index0}",
                view_key=view_key,
                valid=labels["10pct"],
                displacement_mm=symmetry_match.error_mm,
            )
        )
        reference_rows.append(
            {
                "candidate_index0": prediction.index0,
                "max_displacement_no_sym_mm": identity_match.error_mm,
                "max_displacement_sym_mm": symmetry_match.error_mm,
                "matched_gt_index0": symmetry_match.instance_index0,
                "symmetry_index0": symmetry_match.symmetry_index0,
                "symmetry_tied": symmetry_match.tied,
                **{f"label_{name}": labels[name] for name in labels},
            }
        )

    always_outcomes = evaluate_view_outcomes(always, references_10, [view_key])
    cutoff_outcomes = evaluate_view_outcomes(cutoff, references_10, [view_key])
    always_summary = summarize_outcomes(always_outcomes)
    cutoff_summary = summarize_outcomes(cutoff_outcomes)

    rank = {
        key: index
        for index, key in enumerate(always[0].ranked_eligible_keys, start=1)
    }
    for row in candidate_rows:
        row["rank"] = rank.get(row["candidate_key"], "")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "candidates.csv", candidate_rows)
    _write_csv(args.output_dir / "references.csv", reference_rows)
    decisions = {
        "always_forward": _decision_payload(always[0]),
        "support_ge_0.70": _decision_payload(cutoff[0]),
        "always_forward_outcome": always_outcomes[0].outcome,
        "support_ge_0.70_outcome": cutoff_outcomes[0].outcome,
        "tie_break_seed": TIE_BREAK_SEED,
    }
    (args.output_dir / "decisions.json").write_text(
        json.dumps(decisions, indent=2) + "\n",
        encoding="utf-8",
    )

    index_a, index_b = 2, 28
    write_candidate_overlay(
        args.output_dir / "candidates_2_28.png",
        scene.depth.depth_mm,
        evidence_by_index[index_a],
        evidence_by_index[index_b],
        score_rendered_support(scene.depth, rendered_by_index[index_a]),
        score_rendered_support(scene.depth, rendered_by_index[index_b]),
        title_a="candidate 2",
        title_b="candidate 28",
        error_a_mm=next(
            row["max_displacement_sym_mm"]
            for row in reference_rows
            if row["candidate_index0"] == index_a
        ),
        error_b_mm=next(
            row["max_displacement_sym_mm"]
            for row in reference_rows
            if row["candidate_index0"] == index_b
        ),
    )

    manifest = {
        "inputs": {
            "cad": _file_record(args.cad),
            "depth": _file_record(args.depth),
            "depth_meta": _file_record(args.depth_meta),
            "camera": _file_record(args.camera),
            "annotations": _file_record(args.annotations),
            "predictions": _file_record(args.predictions),
            "view_list": _file_record(args.view_list),
        },
        "view_listed": scene.view_listed,
        "camera_check": scene.camera_check.__dict__,
        "n_annotations": len(scene.annotations_world),
        "n_predictions": len(scene.predictions_world),
        "invalid_annotations": [
            pose.name for pose in scene.annotations_world if not pose.check.valid
        ],
        "invalid_predictions": [
            pose.name for pose in scene.predictions_world if not pose.check.valid
        ],
        "stored_annotation_convention": (
            "object_to_world" if stored_is_object_to_world else "world_to_object"
        ),
        "stored_prediction_convention": (
            "object_to_world" if prediction_is_object_to_world else "world_to_object"
        ),
        "alignment": [stats.__dict__ for stats in alignment],
        "prediction_alignment": [stats.__dict__ for stats in prediction_alignment],
        "axis_report": axis_report,
        "diameter_mm": TUBE_FITTING_DIAMETER_MM,
        "mesh_vertices": scene.mesh.n_vertices,
        "mesh_faces": scene.mesh.n_faces,
        "intrinsics": scene.intrinsics.__dict__,
        "always_forward": always_summary.__dict__,
        "support_ge_0.70": cutoff_summary.__dict__,
        "acceptable_10pct": int(sum(1 for row in reference_rows if row["label_10pct"])),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output_dir}")
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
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

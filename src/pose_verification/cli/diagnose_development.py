"""Run full alignment diagnostics on a development sample without changing scores."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

from pose_verification.cli.reconstruct_view import reconstruct_observation
from pose_verification.datasets.robi_inventory import (
    listed_development_inventory,
    shard_dir,
    view_paths,
)
from pose_verification.datasets.robi_scene import load_pose_table, view_list_labels
from pose_verification.geometry.camera import load_camera_yaml
from pose_verification.geometry.mesh import load_stl_mm
from pose_verification.geometry.transforms import (
    CAMERA_POLICIES,
    CAMERA_POLICY_STRICT,
    PPF_POLICY_ORIENTED,
    require_compatible_camera_policy,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diagnose selected development views with full alignment checks."
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--camera-policy",
        choices=CAMERA_POLICIES,
        default=None,
        help="Camera policy used to load diagnostics. Defaults to the run manifest.",
    )
    args = parser.parse_args(argv)
    camera_policy = _run_camera_policy(args.run_dir, args.camera_policy)
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.resume:
        print(f"refusing to overwrite {args.output_dir}", file=sys.stderr)
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)

    smoke = json.loads((args.run_dir / "smoke_views.json").read_text(encoding="utf-8"))
    inventory = {view.view_key: view for view in listed_development_inventory(args.root)}
    selected = list(smoke["additional"])
    selected.extend(_flagged_views(args.run_dir))
    # Prior view-10 checks are retained from earlier reports unless a view is flagged.
    ordered_keys = []
    for key in selected:
        if key not in ordered_keys:
            ordered_keys.append(key)

    meshes = {
        "Tube_fitting.stl": load_stl_mm(args.root / "cad" / "Tube_fitting.stl"),
        "Zigzag.stl": load_stl_mm(args.root / "cad" / "Zigzag.stl"),
    }
    intrinsics = load_camera_yaml(args.root / "toolkit" / "cam" / "Ensenso_DEPTH.yml")
    annotation_cache = {}
    view_list_cache = {}
    started = time.perf_counter()
    reports = []
    mismatches = []
    for key in ordered_keys:
        if key not in inventory:
            continue
        view = inventory[key]
        lean = shard_dir(args.run_dir, view)
        if (lean / "EXCLUDED.json").is_file():
            reports.append(
                {
                    "view_key": key,
                    "status": "excluded_invalid_camera",
                    "camera_annotations_checked": True,
                }
            )
            continue
        paths = view_paths(args.root, view)
        scene_key = (view.category, view.scene)
        if scene_key not in annotation_cache:
            annotation_cache[scene_key] = load_pose_table(paths.annotations)
            view_list_cache[scene_key] = view_list_labels(paths.view_list)
        out = shard_dir(args.output_dir, view)
        lean = shard_dir(args.run_dir, view)
        if args.resume and (out / "manifest.json").is_file() and (out / "candidates.csv").is_file():
            result = {
                "candidates": list(csv.DictReader((out / "candidates.csv").open(encoding="utf-8"))),
                "decisions": json.loads((out / "decisions.json").read_text(encoding="utf-8")),
                "manifest": json.loads((out / "manifest.json").read_text(encoding="utf-8")),
                "runtime_s": 0.0,
            }
            lean_manifest = json.loads((lean / "manifest.json").read_text(encoding="utf-8"))
            reports.append(_compare_diagnostic_outputs(key, result, lean, mismatches))
            print(f"resumed diagnostic {key}", flush=True)
            continue
        lean_manifest = json.loads((lean / "manifest.json").read_text(encoding="utf-8"))
        empty_or_invalid = (
            lean_manifest["n_predictions"] == 0 or lean_manifest["n_valid_predictions"] == 0
        )
        try:
            result = reconstruct_observation(
                cad_path=paths.cad,
                depth_path=paths.depth,
                depth_meta_path=paths.depth_meta,
                camera_path=paths.camera,
                annotation_path=paths.annotations,
                prediction_path=paths.predictions,
                view_list_path=paths.view_list,
                output_dir=out,
                category=view.category,
                scene=view.scene,
                sensor=view.sensor,
                generator=view.generator,
                view=view.view,
                diagnostics="full",
                ppf_policy=PPF_POLICY_ORIENTED,
                camera_policy=camera_policy,
                mesh=meshes[view.spec.cad_name],
                intrinsics=intrinsics,
                annotations_world=annotation_cache[scene_key],
                view_listed=f"view_{view.view}" in view_list_cache[scene_key],
            )
        except ValueError as exc:
            if empty_or_invalid and "prediction" in str(exc):
                reports.append(
                    {
                        "view_key": key,
                        "status": "ppf_alignment_unavailable",
                        "reason": str(exc),
                        "camera_annotations_checked": True,
                    }
                )
                continue
            raise
        reports.append(_compare_diagnostic_outputs(key, result, lean, mismatches))
        print(f"diagnosed {key}", flush=True)

    payload = {
        "n_views": len(ordered_keys),
        "camera_policy": camera_policy,
        "runtime_s": time.perf_counter() - started,
        "reports": reports,
        "mismatches": mismatches,
    }
    (args.output_dir / "diagnostics.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    if mismatches:
        print(json.dumps(mismatches, indent=2), file=sys.stderr)
        return 1
    print(f"wrote {args.output_dir}")
    return 0


def _compare_diagnostic_outputs(key, result, lean: Path, mismatches: list) -> dict[str, object]:
    lean_candidates = {
        row["candidate_key"]: row
        for row in csv.DictReader((lean / "candidates.csv").open(encoding="utf-8"))
    }
    for row in result["candidates"]:
        reference = lean_candidates[row["candidate_key"]]
        for field in ("support", "eligible", "agreement", "nearer", "farther", "missing"):
            if str(row[field]) != str(reference[field]):
                mismatches.append(
                    {
                        "candidate_key": row["candidate_key"],
                        "field": field,
                        "full": row[field],
                        "lean": reference[field],
                    }
                )
    lean_decisions = json.loads((lean / "decisions.json").read_text(encoding="utf-8"))
    for policy in ("always_forward", "support_ge_0.70", "agreement_given_valid"):
        if result["decisions"][policy] != lean_decisions[policy]:
            mismatches.append({"view_key": key, "field": policy})
    prediction_alignment = result["manifest"].get("prediction_alignment", [])
    return {
        "view_key": key,
        "status": "checked" if prediction_alignment or result["manifest"].get("n_valid_predictions", 0) else "ppf_alignment_unavailable",
        "annotation_convention": result["manifest"]["stored_annotation_convention"],
        "prediction_convention": result["manifest"]["stored_prediction_convention"],
        "empty_predictions": result["manifest"]["empty_predictions"],
        "runtime_s": result["runtime_s"],
    }


def _run_camera_policy(run_dir: Path, requested: str | None) -> str:
    manifest_path = run_dir / "run_manifest.json"
    recorded = None
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = payload.get("camera_policy")
    return require_compatible_camera_policy(
        recorded,
        requested,
        default=CAMERA_POLICY_STRICT,
    )


def _flagged_views(run_dir: Path) -> list[str]:
    views = []
    candidates_path = run_dir / "candidates.csv"
    views_path = run_dir / "views.csv"
    if candidates_path.is_file():
        for row in csv.DictReader(candidates_path.open(encoding="utf-8")):
            if (
                row.get("unit_determinant_flag") == "True"
                or row.get("valid_transform") != "True"
                or row.get("off_image") == "True"
                or row.get("zero_valid_returns") == "True"
            ):
                if row["view_key"] not in views:
                    views.append(row["view_key"])
    if views_path.is_file():
        for row in csv.DictReader(views_path.open(encoding="utf-8")):
            if row.get("empty") == "True" and row["view_key"] not in views:
                views.append(row["view_key"])
    return views


if __name__ == "__main__":
    raise SystemExit(main())

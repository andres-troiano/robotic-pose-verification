"""Summarize a completed development reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pose_verification.datasets.robi_inventory import (
    listed_development_inventory,
    shard_dir,
    view_paths,
)
from pose_verification.datasets.robi_scene import load_scene_view
from pose_verification.evaluation.alignment import (
    VERIFIED_OBJECT_TO_WORLD,
    as_object_to_world,
)
from pose_verification.evaluation.development import (
    load_run_tables,
    summarize_development_run,
)
from pose_verification.evaluation.evidence_cache import (
    counts_from_maps,
    read_view_cache,
    restore_native_maps,
)
from pose_verification.evaluation.support import evidence_maps
from pose_verification.geometry.transforms import (
    CAMERA_POLICIES,
    CAMERA_POLICY_STRICT,
    PPF_POLICY_ORIENTED,
    object_to_camera,
)
from pose_verification.rendering.depth import render_depth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate development reconstruction ledgers.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--camera-policy",
        choices=CAMERA_POLICIES,
        default=None,
        help="Camera policy used to re-render pixel samples. Defaults to the run manifest.",
    )
    args = parser.parse_args(argv)

    camera_policy = _camera_policy(args.run_dir, args.camera_policy)
    candidates, references, views = load_run_tables(args.run_dir)
    summary = summarize_development_run(candidates, references, views)
    summary["camera_policy"] = camera_policy
    exclusions_path = args.run_dir / "exclusions.json"
    if exclusions_path.is_file():
        summary["exclusions"] = json.loads(exclusions_path.read_text(encoding="utf-8"))
    cache_report = _reconcile_cache(args.root, args.run_dir, candidates, camera_policy)
    summary["cache"] = cache_report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0 if cache_report["n_mismatches"] == 0 else 1


def _camera_policy(run_dir: Path, requested: str | None) -> str:
    if requested is not None:
        return requested
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = payload.get("camera_policy")
        if isinstance(recorded, dict) and recorded.get("name") in CAMERA_POLICIES:
            return str(recorded["name"])
        if recorded in CAMERA_POLICIES:
            return str(recorded)
    return CAMERA_POLICY_STRICT


def _reconcile_cache(
    root: Path,
    run_dir: Path,
    candidates: list[dict[str, str]],
    camera_policy: str,
) -> dict[str, object]:
    by_view: dict[str, list[dict[str, str]]] = {}
    for row in candidates:
        by_view.setdefault(row["view_key"], []).append(row)
    mismatches = []
    n_maps = 0
    inventory = listed_development_inventory(root)
    checked_views = {row["view_key"] for row in candidates} | {
        view.view_key for view in inventory if (shard_dir(run_dir, view) / "COMPLETE.json").is_file()
    }
    sample_keys = _deterministic_sample(candidates)
    pixel_mismatches = []
    n_pixel_checks = 0
    for view in inventory:
        if view.view_key not in checked_views and not (shard_dir(run_dir, view) / "evidence.npz").is_file():
            continue
        shard = shard_dir(run_dir, view)
        if (shard / "EXCLUDED.json").is_file():
            continue
        cache_path = shard / "evidence.npz"
        if not cache_path.is_file():
            mismatches.append({"view_key": view.view_key, "reason": "missing cache"})
            continue
        cached = {item.candidate_key: item for item in read_view_cache(cache_path)}
        rows = by_view.get(view.view_key, [])
        if set(cached) != {row["candidate_key"] for row in rows}:
            mismatches.append({"view_key": view.view_key, "reason": "cache keys differ"})
        for row in rows:
            item = cached[row["candidate_key"]]
            n_maps += 1
            restored = restore_native_maps(item)
            counts = counts_from_maps(restored)
            if row["valid_transform"] != "True":
                if item.status != "invalid_transform":
                    mismatches.append({"candidate_key": row["candidate_key"], "reason": "invalid status"})
                elif item.crop is not None:
                    mismatches.append(
                        {
                            "candidate_key": row["candidate_key"],
                            "reason": "invalid candidate stored a crop",
                        }
                    )
                elif any(counts.values()):
                    mismatches.append(
                        {
                            "candidate_key": row["candidate_key"],
                            "reason": "invalid placeholder counts are not zero",
                        }
                    )
                continue
            expected = {
                "silhouette_pixels": int(row["silhouette_pixels"]),
                "agreement": int(row["agreement"]),
                "nearer": int(row["nearer"]),
                "farther": int(row["farther"]),
                "missing": int(row["missing"]),
            }
            if counts != expected:
                mismatches.append(
                    {
                        "candidate_key": row["candidate_key"],
                        "reason": "count mismatch",
                        "cache": counts,
                        "ledger": expected,
                    }
                )
        sample_rows = [row for row in rows if row["candidate_key"] in sample_keys]
        if sample_rows:
            pixel_mismatches.extend(
                _compare_sample_masks(root, view, cached, sample_rows, camera_policy)
            )
            n_pixel_checks += len(sample_rows)
    mismatches.extend(pixel_mismatches)
    return {
        "n_maps": n_maps,
        "n_pixel_checks": n_pixel_checks,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:50],
    }


def _deterministic_sample(candidates: list[dict[str, str]]) -> set[str]:
    selected: set[str] = set()
    scored = [row for row in candidates if row.get("valid_transform") == "True"]
    for index, row in enumerate(sorted(scored, key=lambda item: item["candidate_key"])):
        missing = row.get("missing") not in ("", None) and int(row["missing"]) > 0
        if index % 97 == 0 or missing and index % 11 == 0:
            selected.add(row["candidate_key"])
    return selected


def _compare_sample_masks(root, view, cached, rows, camera_policy: str) -> list[dict[str, object]]:
    paths = view_paths(root, view)
    scene_view = load_scene_view(
        cad_path=paths.cad,
        depth_path=paths.depth,
        depth_meta_path=paths.depth_meta,
        camera_path=paths.camera,
        annotation_path=paths.annotations,
        prediction_path=paths.predictions,
        view_list_path=paths.view_list,
        category=view.category,
        scene=view.scene,
        sensor=view.sensor,
        view=view.view,
        ppf_policy=PPF_POLICY_ORIENTED,
        camera_policy=camera_policy,
    )
    predictions = {
        pose.index0: pose
        for pose in scene_view.predictions_world
        if pose.check.valid
    }
    mismatches = []
    for row in rows:
        pose = predictions[int(row["candidate_index0"])]
        camera_pose = object_to_camera(
            scene_view.camera_pose_world,
            as_object_to_world(pose.matrix, VERIFIED_OBJECT_TO_WORLD),
            camera_policy=camera_policy,
        )
        rendered = render_depth(scene_view.mesh, camera_pose, scene_view.intrinsics)
        evidence = evidence_maps(scene_view.depth, rendered)
        restored = restore_native_maps(cached[row["candidate_key"]])
        for name in ("silhouette", "agreement", "nearer", "farther", "missing"):
            if not np.array_equal(restored[name], evidence[name]):
                mismatches.append(
                    {
                        "candidate_key": row["candidate_key"],
                        "reason": f"pixel mismatch on {name}",
                    }
                )
                break
        silhouette = evidence["silhouette"]
        if np.any(silhouette):
            border = bool(
                silhouette[0, :].any()
                or silhouette[-1, :].any()
                or silhouette[:, 0].any()
                or silhouette[:, -1].any()
            )
            if border and not np.array_equal(restored["silhouette"], silhouette):
                mismatches.append(
                    {
                        "candidate_key": row["candidate_key"],
                        "reason": "border silhouette mismatch",
                    }
                )
    return mismatches


if __name__ == "__main__":
    raise SystemExit(main())

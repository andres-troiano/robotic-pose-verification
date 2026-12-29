"""Optional development benchmark for a compiled depth rasterizer."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    listed_development_inventory,
    view_paths,
)
from pose_verification.datasets.robi_scene import load_scene_view
from pose_verification.evaluation.displacement import identity_symmetry, match_candidate
from pose_verification.evaluation.labels import TOLERANCES, label_candidate
from pose_verification.geometry.camera import load_camera_yaml
from pose_verification.geometry.mesh import load_stl_mm
from pose_verification.geometry.symmetry import sixfold_local_y
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    PPF_POLICY_ORIENTED,
    as_matrix,
    check_camera_transform,
    check_ppf_transform,
    object_to_camera,
)
from pose_verification.models.spatial_maps import pooled_signed_tensor
from pose_verification.protocol.specification import fingerprint, load_specification, require_frozen
from pose_verification.rendering.compare import compare_downstream, compare_renders, equivalent
from pose_verification.rendering.compiled import (
    COMPILE_FLAGS,
    CompiledDepthLibrary,
    HistoricalZBufferLibrary,
    candidate_source_path,
    compile_shared_library,
    historical_depth_to_reference_layout,
    historical_guard_source_path,
    pack_historical_triangles,
    render_depth_compiled,
)
from pose_verification.rendering.depth import render_depth
from pose_verification.evaluation.support import evidence_maps, score_rendered_support


THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile, compare and time an optional depth rasterizer."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    compile_cmd = commands.add_parser("compile", help="build optional shared libraries")
    compile_cmd.add_argument("--output-dir", required=True, type=Path)
    compile_cmd.add_argument("--prototype-source", required=True, type=Path)
    compile_cmd.add_argument("--compiler", default="clang++")

    select_cmd = commands.add_parser("select-workload", help="select development views")
    select_cmd.add_argument("--root", required=True, type=Path)
    select_cmd.add_argument("--output", required=True, type=Path)
    select_cmd.add_argument("--target-poses", type=int, default=300)

    run_cmd = commands.add_parser("run", help="compare and time the selected workload")
    run_cmd.add_argument("--root", required=True, type=Path)
    run_cmd.add_argument("--workload", required=True, type=Path)
    run_cmd.add_argument("--library", required=True, type=Path)
    run_cmd.add_argument("--prototype-library", required=True, type=Path)
    run_cmd.add_argument("--output-dir", required=True, type=Path)
    run_cmd.add_argument("--reference-labels", type=Path)
    run_cmd.add_argument("--repetitions", type=int, default=3)
    run_cmd.add_argument("--specification", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "compile":
        return _compile(args)
    if args.command == "select-workload":
        return _select_workload(args)
    return _run(args)


def _compile(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=False)
    candidate = compile_shared_library(
        [candidate_source_path()],
        args.output_dir / "triangle_depth.dylib",
        compiler=args.compiler,
    )
    prototype = compile_shared_library(
        [args.prototype_source, historical_guard_source_path()],
        args.output_dir / "historical_zbuffer.dylib",
        compiler=args.compiler,
    )
    record = {
        "candidate": candidate,
        "prototype": prototype,
        "candidate_library_sha256": sha256_file(args.output_dir / "triangle_depth.dylib"),
        "prototype_library_sha256": sha256_file(args.output_dir / "historical_zbuffer.dylib"),
        "architecture": platform.machine(),
        "platform": platform.platform(),
        "flags": list(COMPILE_FLAGS),
    }
    _write_json(args.output_dir / "compile.json", record)
    print(json.dumps(record, indent=2), flush=True)
    return 0


def _select_workload(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    inventory = listed_development_inventory(args.root)
    rows = []
    for view in inventory:
        paths = view_paths(args.root, view)
        predictions = json.loads(paths.predictions.read_text(encoding="utf-8"))
        camera_pose = json.loads(paths.depth_meta.read_text(encoding="utf-8").splitlines()[0])[
            "cam_pose"
        ]
        camera_ok = check_camera_transform(as_matrix(camera_pose), CAMERA_POLICY_GRAM).valid
        n_valid = 0
        for matrix in predictions.values():
            if check_ppf_transform(as_matrix(matrix), PPF_POLICY_ORIENTED).valid:
                n_valid += 1
        rows.append(
            {
                "view_key": view.view_key,
                "category": view.category,
                "scene": view.scene,
                "view": view.view,
                "n_proposals": len(predictions),
                "n_valid": n_valid,
                "camera_admitted": camera_ok,
                "prediction_sha256": sha256_file(paths.predictions),
                "depth_sha256": sha256_file(paths.depth),
                "depth_meta_sha256": sha256_file(paths.depth_meta),
            }
        )
    selected = _choose_views(rows, args.target_poses)
    payload = {
        "selection_rule": (
            "admitted development views only; per category take empty, low, "
            "median and high valid-proposal counts, then fill toward the target "
            "pose count with remaining views spaced across the valid-proposal "
            "count order"
        ),
        "target_poses": args.target_poses,
        "n_listed": len(rows),
        "selected": selected,
        "n_selected_views": len(selected),
        "n_selected_valid_poses": sum(row["n_valid"] for row in selected),
        "cad_sha256": {
            "tube_fitting": sha256_file(args.root / "cad" / "Tube_fitting.stl"),
            "zigzag": sha256_file(args.root / "cad" / "Zigzag.stl"),
        },
        "camera_sha256": sha256_file(args.root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, payload)
    print(
        f"selected {payload['n_selected_views']} views "
        f"{payload['n_selected_valid_poses']} valid poses",
        flush=True,
    )
    return 0


def _choose_views(rows: list[dict[str, object]], target_poses: int) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    selected_keys: set[str] = set()
    for category in ("tube_fitting", "zigzag"):
        admitted = [
            row
            for row in rows
            if row["category"] == category and row["camera_admitted"]
        ]
        admitted.sort(key=lambda row: (int(row["n_valid"]), str(row["view_key"])))
        if not admitted:
            continue
        picks = [admitted[0], admitted[len(admitted) // 2], admitted[-1]]
        empty = [row for row in admitted if int(row["n_valid"]) == 0]
        if empty:
            picks.append(empty[0])
        for row in picks:
            key = str(row["view_key"])
            if key not in selected_keys:
                selected.append(row)
                selected_keys.add(key)
    remaining = [
        row
        for row in rows
        if row["camera_admitted"]
        and str(row["view_key"]) not in selected_keys
        and int(row["n_valid"]) > 0
    ]
    remaining.sort(key=lambda row: (int(row["n_valid"]), str(row["view_key"])))
    total = sum(int(row["n_valid"]) for row in selected)
    if remaining and total < target_poses:
        step = max(1, len(remaining) // 8)
        for row in remaining[::step]:
            if total >= target_poses:
                break
            key = str(row["view_key"])
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
            total += int(row["n_valid"])
        for row in remaining:
            if total >= target_poses:
                break
            key = str(row["view_key"])
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
            total += int(row["n_valid"])
    selected.sort(key=lambda row: str(row["view_key"]))
    return selected


def _run(args: argparse.Namespace) -> int:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    for key, value in THREAD_ENV.items():
        os.environ[key] = value

    specification = load_specification(args.specification)
    require_frozen(specification)
    workload = json.loads(args.workload.read_text(encoding="utf-8"))
    library = CompiledDepthLibrary(args.library)
    prototype = HistoricalZBufferLibrary(args.prototype_library)
    manifest = {
        "specification_fingerprint": fingerprint(specification),
        "renderer_reference": "pose_verification.rendering.depth.render_depth",
        "candidate_library": str(args.library),
        "candidate_library_sha256": sha256_file(args.library),
        "prototype_library_sha256": sha256_file(args.prototype_library),
        "workload_sha256": sha256_file(args.workload),
        "sources": {
            "triangle_depth.cpp": sha256_file(candidate_source_path()),
            "compiled.py": sha256_file(Path(__file__).resolve().parents[1] / "rendering" / "compiled.py"),
            "compare.py": sha256_file(Path(__file__).resolve().parents[1] / "rendering" / "compare.py"),
            "benchmark_depth_rendering.py": sha256_file(Path(__file__)),
            "depth.py": sha256_file(Path(__file__).resolve().parents[1] / "rendering" / "depth.py"),
        },
        "thread_env": THREAD_ENV,
        "repetitions": args.repetitions,
        "camera_policy": CAMERA_POLICY_GRAM,
        "ppf_policy": PPF_POLICY_ORIENTED,
    }
    _write_json(args.output_dir / "run_manifest.json", manifest)

    intrinsics = load_camera_yaml(args.root / "toolkit" / "cam" / "Ensenso_DEPTH.yml")
    meshes = {
        "tube_fitting": load_stl_mm(args.root / "cad" / "Tube_fitting.stl"),
        "zigzag": load_stl_mm(args.root / "cad" / "Zigzag.stl"),
    }
    label_index = _load_reference_labels(args.reference_labels)

    smoke = _smoke(args, workload, meshes, intrinsics, library, prototype)
    _write_json(args.output_dir / "smoke.json", smoke)
    if not smoke["candidate_equivalent"]:
        print("smoke candidate is not equivalent; stopping before timing", flush=True)
        return 1

    comparison = _compare_workload(
        args, workload, meshes, intrinsics, library, prototype, label_index
    )
    _write_json(args.output_dir / "comparison.json", comparison)
    if not comparison["candidate_equivalent"]:
        print("candidate is not equivalent on the selected workload", flush=True)
        return 1

    timing = _time_workload(args, workload, meshes, intrinsics, library)
    _write_json(args.output_dir / "timing.json", timing)
    print(json.dumps({"equivalent": True, "timing": timing["summary"]}, indent=2), flush=True)
    return 0


def _smoke(args, workload, meshes, intrinsics, library, prototype) -> dict[str, object]:
    view_row = min(workload["selected"], key=lambda row: (int(row["n_valid"]) or 10**9, row["view_key"]))
    result = _evaluate_view(
        args.root,
        view_row,
        meshes[view_row["category"]],
        intrinsics,
        library,
        prototype,
        label_index=None,
        limit_poses=3,
    )
    print(
        f"smoke {view_row['view_key']} poses {result['n_valid']} "
        f"equivalent {result['candidate_equivalent']}",
        flush=True,
    )
    return result


def _compare_workload(args, workload, meshes, intrinsics, library, prototype, label_index):
    started = time.perf_counter()
    views = []
    n_done = 0
    n_total = int(workload["n_selected_valid_poses"])
    first_failure = None
    prototype_failure = None
    labels_unchanged = True
    for view_row in workload["selected"]:
        result = _evaluate_view(
            args.root,
            view_row,
            meshes[view_row["category"]],
            intrinsics,
            library,
            prototype,
            label_index,
            limit_poses=None,
        )
        views.append(result)
        n_done += int(result["n_valid"])
        if not result["candidate_equivalent"] and first_failure is None:
            first_failure = result["first_failure"]
        if result["prototype_first_failure"] and prototype_failure is None:
            prototype_failure = result["prototype_first_failure"]
        if result["labels_unchanged"] is False:
            labels_unchanged = False
        elapsed = time.perf_counter() - started
        print(
            f"compare {view_row['view_key']} completed {n_done}/{n_total} "
            f"elapsed {elapsed:.1f}s",
            flush=True,
        )
        _write_json(
            args.output_dir / "progress.json",
            {"stage": "compare", "completed": n_done, "total": n_total, "elapsed_s": elapsed},
        )
    equivalent_all = all(view["candidate_equivalent"] for view in views)
    return {
        "candidate_equivalent": equivalent_all,
        "first_failure": first_failure,
        "prototype_first_failure": prototype_failure,
        "labels_unchanged": labels_unchanged,
        "n_views": len(views),
        "n_valid": n_done,
        "views": views,
        "elapsed_s": time.perf_counter() - started,
    }


def _evaluate_view(
    root: Path,
    view_row: dict[str, object],
    mesh,
    intrinsics,
    library,
    prototype,
    label_index,
    limit_poses: int | None,
) -> dict[str, object]:
    from pose_verification.datasets.robi_inventory import parse_view_key

    view = parse_view_key(str(view_row["view_key"]))
    paths = view_paths(root, view)
    scene = load_scene_view(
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
        mesh=mesh,
        intrinsics=intrinsics,
        camera_policy=CAMERA_POLICY_GRAM,
    )
    spec = CATEGORIES[view.category]
    symmetries = sixfold_local_y() if spec.symmetry == "sixfold_local_y" else identity_symmetry()
    annotations = [
        pose.matrix for pose in scene.annotations_world if pose.check.valid
    ]
    n_valid = 0
    candidate_ok = True
    first_failure = None
    prototype_first = None
    labels_unchanged = True if label_index is not None else None
    max_error = 0.0
    for prediction in scene.predictions_world:
        if not prediction.check.valid:
            continue
        camera_pose = object_to_camera(
            scene.camera_pose_world, prediction.matrix, camera_policy=CAMERA_POLICY_GRAM
        )
        reference = render_depth(scene.mesh, camera_pose, scene.intrinsics)
        candidate = render_depth_compiled(scene.mesh, camera_pose, scene.intrinsics, library)
        render_cmp = compare_renders(reference, candidate)
        downstream = compare_downstream(scene.depth, reference, candidate)
        if render_cmp.max_abs_finite_error_mm is not None:
            max_error = max(max_error, render_cmp.max_abs_finite_error_mm)
        if not equivalent(render_cmp, downstream):
            candidate_ok = False
            if first_failure is None:
                first_failure = {
                    "candidate_key": f"{view.view_key}|{prediction.index0}",
                    "render": render_cmp.__dict__,
                    "downstream": downstream,
                }
        packed = pack_historical_triangles(scene.mesh, camera_pose, scene.intrinsics)
        try:
            historical = historical_depth_to_reference_layout(
                prototype.render_triangles(packed, scene.intrinsics.width, scene.intrinsics.height)
            )
            proto_cmp = compare_renders(reference, historical)
            if not proto_cmp.depth_exact or not proto_cmp.silhouette_match:
                if prototype_first is None:
                    prototype_first = {
                        "candidate_key": f"{view.view_key}|{prediction.index0}",
                        "render": proto_cmp.__dict__,
                    }
        except RuntimeError as exc:
            if prototype_first is None:
                prototype_first = {
                    "candidate_key": f"{view.view_key}|{prediction.index0}",
                    "error": str(exc),
                }
        if label_index is not None:
            key = f"{view.view_key}|{prediction.index0}"
            match = match_candidate(scene.mesh, prediction.matrix, annotations, symmetries)
            labels = {
                tolerance.name: label_candidate(
                    match.error_mm, spec.diameter_mm, tolerance
                )
                for tolerance in TOLERANCES
            }
            stored = label_index.get(key)
            if stored is None or any(stored[name] != labels[name] for name in labels):
                labels_unchanged = False
        n_valid += 1
        if limit_poses is not None and n_valid >= limit_poses:
            break
    return {
        "view_key": view.view_key,
        "n_valid": n_valid,
        "candidate_equivalent": candidate_ok,
        "first_failure": first_failure,
        "prototype_first_failure": prototype_first,
        "max_abs_finite_error_mm": max_error,
        "labels_unchanged": labels_unchanged,
    }


def _time_workload(args, workload, meshes, intrinsics, library):
    def one_pass(backend: str) -> dict[str, object]:
        started = time.perf_counter()
        n_done = 0
        n_total = int(workload["n_selected_valid_poses"])
        kernel_s = 0.0
        evidence_s = 0.0
        for view_row in workload["selected"]:
            from pose_verification.datasets.robi_inventory import parse_view_key

            view = parse_view_key(str(view_row["view_key"]))
            paths = view_paths(args.root, view)
            scene = load_scene_view(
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
                mesh=meshes[view.category],
                intrinsics=intrinsics,
                camera_policy=CAMERA_POLICY_GRAM,
            )
            for prediction in scene.predictions_world:
                if not prediction.check.valid:
                    continue
                camera_pose = object_to_camera(
                    scene.camera_pose_world,
                    prediction.matrix,
                    camera_policy=CAMERA_POLICY_GRAM,
                )
                render_started = time.perf_counter()
                if backend == "reference":
                    rendered = render_depth(scene.mesh, camera_pose, scene.intrinsics)
                else:
                    rendered = render_depth_compiled(
                        scene.mesh, camera_pose, scene.intrinsics, library
                    )
                kernel_s += time.perf_counter() - render_started
                evidence_started = time.perf_counter()
                support = score_rendered_support(scene.depth, rendered)
                if support.eligible:
                    pooled_signed_tensor(evidence_maps(scene.depth, rendered))
                evidence_s += time.perf_counter() - evidence_started
                n_done += 1
            elapsed = time.perf_counter() - started
            print(
                f"time {backend} {view.view_key} completed {n_done}/{n_total} "
                f"elapsed {elapsed:.1f}s",
                flush=True,
            )
        wall = time.perf_counter() - started
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "backend": backend,
            "wall_s": wall,
            "kernel_s": kernel_s,
            "evidence_s": evidence_s,
            "n_valid": n_done,
            "poses_per_s": n_done / wall if wall else None,
            "peak_rss": rss,
        }

    print("warmup reference", flush=True)
    one_pass("reference")
    print("warmup candidate", flush=True)
    one_pass("candidate")
    repetitions = []
    for index in range(args.repetitions):
        order = ("reference", "candidate") if index % 2 == 0 else ("candidate", "reference")
        pair = {}
        for backend in order:
            pair[backend] = one_pass(backend)
        repetitions.append(pair)
        _write_json(
            args.output_dir / "timing_progress.json",
            {"completed_repetitions": index + 1, "total": args.repetitions},
        )
    ref_walls = [pair["reference"]["wall_s"] for pair in repetitions]
    cand_walls = [pair["candidate"]["wall_s"] for pair in repetitions]
    ref_kernel = [pair["reference"]["kernel_s"] for pair in repetitions]
    cand_kernel = [pair["candidate"]["kernel_s"] for pair in repetitions]
    summary = {
        "reference_wall_median_s": float(np.median(ref_walls)),
        "candidate_wall_median_s": float(np.median(cand_walls)),
        "reference_wall_range_s": [float(min(ref_walls)), float(max(ref_walls))],
        "candidate_wall_range_s": [float(min(cand_walls)), float(max(cand_walls))],
        "reference_kernel_median_s": float(np.median(ref_kernel)),
        "candidate_kernel_median_s": float(np.median(cand_kernel)),
        "complete_path_speedup": float(np.median(ref_walls) / np.median(cand_walls)),
        "kernel_speedup": float(np.median(ref_kernel) / np.median(cand_kernel)),
    }
    return {"repetitions": repetitions, "summary": summary}


def _load_reference_labels(path: Path | None) -> dict[str, dict[str, bool]] | None:
    if path is None:
        return None
    labels = {}
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels[row["candidate_key"]] = {
                "2mm": row["label_2mm"] == "True",
                "5pct": row["label_5pct"] == "True",
                "10pct": row["label_10pct"] == "True",
                "15pct": row["label_15pct"] == "True",
            }
    return labels


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

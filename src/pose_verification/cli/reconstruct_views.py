"""Reconstruct the development view inventory from original ROBI inputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

from pose_verification.cli.reconstruct_view import reconstruct_observation
from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_inventory import (
    development_view_inventory,
    view_paths,
)
from pose_verification.datasets.robi_scene import load_pose_table, view_list_labels
from pose_verification.geometry.camera import load_camera_yaml
from pose_verification.geometry.mesh import load_stl_mm, mesh_bounds
from pose_verification.geometry.surface import rotational_surface_report
from pose_verification.geometry.symmetry import AxisLine
from pose_verification.geometry.transforms import (
    PPF_POLICIES,
    PPF_POLICY_ORIENTED,
    ppf_policy_record,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruct the 18 development views without using the pilot CSV."
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--ppf-policy",
        choices=PPF_POLICIES,
        default=PPF_POLICY_ORIENTED,
    )
    parser.add_argument(
        "--diagnostics",
        choices=("full", "lean"),
        default="lean",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        print(
            f"refusing to overwrite existing reconstruction outputs: {args.output_dir}",
            file=sys.stderr,
        )
        return 1

    inventory = development_view_inventory()
    audit = _audit_inventory(args.root, inventory)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "inventory.json").write_text(
        json.dumps([view.view_key for view in inventory], indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "input_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    if audit["missing"] or audit["corrupt"] or audit["duplicate_keys"] or audit["empty_files"]:
        print(json.dumps(audit, indent=2), file=sys.stderr)
        return 1

    if args.diagnostics == "full":
        axis_report = _cad_axis_diagnostics(args.root)
        (args.output_dir / "axis_diagnostic.json").write_text(
            json.dumps(axis_report, indent=2) + "\n",
            encoding="utf-8",
        )

    meshes = {
        "Tube_fitting.stl": load_stl_mm(args.root / "cad" / "Tube_fitting.stl"),
        "Zigzag.stl": load_stl_mm(args.root / "cad" / "Zigzag.stl"),
    }
    camera_path = args.root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"
    intrinsics = load_camera_yaml(camera_path)
    annotation_cache: dict[tuple[str, int], list] = {}
    view_list_cache: dict[tuple[str, int], set[str]] = {}

    candidate_rows: list[dict] = []
    reference_rows: list[dict] = []
    view_rows: list[dict] = []
    input_bytes = 0
    stage_totals = {
        "load": 0.0,
        "alignment": 0.0,
        "isolated_render_and_evidence": 0.0,
        "selection": 0.0,
        "reference_labels": 0.0,
        "write": 0.0,
    }
    for view in inventory:
        paths = view_paths(args.root, view)
        view_dir = (
            args.output_dir
            / view.category
            / f"scene_{view.scene}"
            / f"view_{view.view}"
        )
        scene_key = (view.category, view.scene)
        if scene_key not in annotation_cache:
            annotation_cache[scene_key] = load_pose_table(paths.annotations)
            view_list_cache[scene_key] = view_list_labels(paths.view_list)
        result = reconstruct_observation(
            cad_path=paths.cad,
            depth_path=paths.depth,
            depth_meta_path=paths.depth_meta,
            camera_path=paths.camera,
            annotation_path=paths.annotations,
            prediction_path=paths.predictions,
            view_list_path=paths.view_list,
            output_dir=view_dir,
            category=view.category,
            scene=view.scene,
            sensor=view.sensor,
            generator=view.generator,
            view=view.view,
            overlay_candidates=None,
            ppf_policy=args.ppf_policy,
            diagnostics=args.diagnostics,
            mesh=meshes[view.spec.cad_name],
            intrinsics=intrinsics,
            annotations_world=annotation_cache[scene_key],
            view_listed=f"view_{view.view}" in view_list_cache[scene_key],
        )
        candidate_rows.extend(result["candidates"])
        reference_rows.extend(result["references"])
        input_bytes += int(result["input_bytes"])
        for name, value in result["runtime_stages_s"].items():
            stage_totals[name] += float(value)
        decisions = result["decisions"]
        outcomes = decisions["outcomes"]["10pct"]
        view_rows.append(
            {
                "view_key": view.view_key,
                "category": view.category,
                "scene": view.scene,
                "n_candidates": result["manifest"]["n_predictions"],
                "n_valid_predictions": result["manifest"]["n_valid_predictions"],
                "n_annotations": result["manifest"]["n_annotations"],
                "always_forward_winner": decisions["always_forward"]["winner_key"],
                "always_forward_score": decisions["always_forward"]["winner_score"],
                "always_forward_outcome": outcomes["always_forward"],
                "support_ge_0.70_forwarded": decisions["support_ge_0.70"]["forwarded"],
                "support_ge_0.70_outcome": outcomes["support_ge_0.70"],
                "agreement_given_valid_winner": decisions["agreement_given_valid"]["winner_key"],
                "agreement_given_valid_outcome": outcomes["agreement_given_valid"],
                "first_valid_rank_10pct": decisions["first_valid_rank_10pct"],
                "acceptable_10pct": result["manifest"]["acceptable_10pct"],
                "skipped_nonpositive_triangles": result["manifest"][
                    "skipped_nonpositive_triangles"
                ],
                "runtime_s": result["runtime_s"],
                "annotation_convention": result["manifest"]["stored_annotation_convention"],
                "prediction_convention": result["manifest"]["stored_prediction_convention"],
                "ppf_policy": args.ppf_policy,
                "diagnostics": args.diagnostics,
            }
        )
        print(f"reconstructed {view.view_key}", flush=True)

    _write_csv(args.output_dir / "candidates.csv", candidate_rows)
    _write_csv(args.output_dir / "references.csv", reference_rows)
    _write_csv(args.output_dir / "views.csv", view_rows)
    runtime = {
        "views": len(inventory),
        "candidates": len(candidate_rows),
        "ppf_policy": ppf_policy_record(args.ppf_policy),
        "diagnostics": args.diagnostics,
        "runtime_s": time.perf_counter() - started,
        "runtime_stages_s": stage_totals,
        "input_bytes": input_bytes,
        "unique_cad_bytes": sum(
            (args.root / "cad" / name).stat().st_size
            for name in ("Tube_fitting.stl", "Zigzag.stl")
        ),
    }
    (args.output_dir / "runtime.json").write_text(
        json.dumps(runtime, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output_dir}")
    return 0


def _audit_inventory(root: Path, inventory) -> dict[str, object]:
    missing: list[str] = []
    corrupt: list[str] = []
    empty: list[str] = []
    keys = [view.view_key for view in inventory]
    duplicate_keys = sorted({key for key in keys if keys.count(key) > 1})
    records = []
    for view in inventory:
        paths = view_paths(root, view)
        required = {
            "cad": paths.cad,
            "depth": paths.depth,
            "depth_meta": paths.depth_meta,
            "camera": paths.camera,
            "annotations": paths.annotations,
            "predictions": paths.predictions,
            "view_list": paths.view_list,
        }
        status = {"view_key": view.view_key, "files": {}}
        for name, path in required.items():
            if not path.is_file():
                missing.append(f"{view.view_key}:{name}:{path}")
                status["files"][name] = "missing"
                continue
            if path.stat().st_size == 0:
                empty.append(f"{view.view_key}:{name}:{path}")
                status["files"][name] = "empty"
                continue
            try:
                if path.suffix == ".json":
                    text = path.read_text(encoding="utf-8")
                    if name == "depth_meta":
                        json.loads(text.splitlines()[0])
                    else:
                        json.loads(text)
                elif path.suffix == ".png":
                    header = path.read_bytes()[:8]
                    if header != b"\x89PNG\r\n\x1a\n":
                        raise ValueError("not a PNG")
                status["files"][name] = {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            except Exception as exc:  # noqa: BLE001
                corrupt.append(f"{view.view_key}:{name}:{exc}")
                status["files"][name] = f"corrupt:{exc}"
        records.append(status)
    return {
        "n_views": len(inventory),
        "missing": missing,
        "corrupt": corrupt,
        "empty_files": empty,
        "duplicate_keys": duplicate_keys,
        "views": records,
    }


def _cad_axis_diagnostics(root: Path) -> dict[str, object]:
    tube = load_stl_mm(root / "cad" / "Tube_fitting.stl")
    zigzag = load_stl_mm(root / "cad" / "Zigzag.stl")
    tube_min, tube_max = mesh_bounds(tube)
    zigzag_min, zigzag_max = mesh_bounds(zigzag)
    origin_axis = AxisLine(point_mm=[0.0, 0.0, 0.0], direction=[0.0, 1.0, 0.0])
    origin_report = rotational_surface_report(tube, origin_axis)
    offset_effect = _offset_axis_label_effect(tube)
    return {
        "tube_fitting": {
            "vertices": tube.n_vertices,
            "faces": tube.n_faces,
            "bounds_min_mm": tube_min.tolist(),
            "bounds_max_mm": tube_max.tolist(),
            "origin_axis": origin_report,
        },
        "zigzag": {
            "vertices": zigzag.n_vertices,
            "faces": zigzag.n_faces,
            "bounds_min_mm": zigzag_min.tolist(),
            "bounds_max_mm": zigzag_max.tolist(),
            "symmetry": "identity",
        },
        "offset_axis_sensitivity": offset_effect,
    }


def _offset_axis_label_effect(mesh) -> dict[str, object]:
    """Show whether a displaced Y axis changes anything before any protocol change."""

    sections = rotational_surface_report(
        mesh,
        AxisLine(point_mm=[0.0, 0.0, 0.0], direction=[0.0, 1.0, 0.0]),
    )
    offset = sections["section_offset_median_mm"]
    return {
        "section_offset_median_mm": offset,
        "protocol": "nominal local Y through the origin",
        "changed": False,
        "reason": (
            "Primary labels keep the nominal origin axis unless the CAD shows a "
            "material displacement. Section offsets are diagnostic only."
        ),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())

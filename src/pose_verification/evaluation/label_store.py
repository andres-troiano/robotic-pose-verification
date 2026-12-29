"""Development geometry labels stored apart from feature reconstruction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np

from pose_verification.datasets.inference_view import require_development_category
from pose_verification.datasets.robi_inventory import CATEGORIES, ViewSpec, view_paths
from pose_verification.datasets.robi_scene import load_pose_table, pose_names_follow_numeric_order
from pose_verification.evaluation.alignment import VERIFIED_OBJECT_TO_WORLD, as_object_to_world
from pose_verification.evaluation.development import write_csv
from pose_verification.evaluation.displacement import identity_symmetry, match_candidate
from pose_verification.evaluation.labels import TOLERANCES, label_candidate
from pose_verification.geometry.mesh import TriangleMesh, load_stl_mm
from pose_verification.geometry.symmetry import sixfold_local_y
from pose_verification.geometry.transforms import (
    PPF_POLICY_ORIENTED,
    check_ppf_transform,
    check_rigid_transform,
)
from pose_verification.preprocessing.storage import IntegrityError

LABEL_SCHEMA = "development_label_store_v1"
LABEL_FIELDS = (
    "view_key",
    "category",
    "scene",
    "candidate_index0",
    "candidate_key",
    "valid_transform",
    "diagnostic_label",
    "max_displacement_no_sym_mm",
    "max_displacement_sym_mm",
    "matched_gt_index0",
    "symmetry_index0",
    "symmetry_tied",
    "identity_matched_gt_index0",
    "label_identity_10pct",
    "label_2mm",
    "label_5pct",
    "label_10pct",
    "label_15pct",
)


def development_symmetries(category: str) -> tuple[np.ndarray, ...]:
    require_development_category(category)
    spec = CATEGORIES[category]
    if spec.symmetry == "sixfold_local_y":
        return sixfold_local_y()
    if spec.symmetry == "identity":
        return identity_symmetry()
    raise ValueError(f"unsupported development symmetry: {spec.symmetry}")


def load_strict_annotations(path: Path) -> list[np.ndarray]:
    poses = load_pose_table(path, checker=check_rigid_transform)
    if not pose_names_follow_numeric_order(poses):
        raise ValueError(f"annotation identifiers are not in numeric order: {path}")
    invalid = [pose.name for pose in poses if not pose.check.valid]
    if invalid:
        raise ValueError(f"strict annotation validation failed for {invalid[0]} in {path}")
    return [as_object_to_world(pose.matrix, VERIFIED_OBJECT_TO_WORLD) for pose in poses]


def label_view(
    *,
    mesh: TriangleMesh,
    predictions: Sequence,
    annotations: Sequence[np.ndarray],
    category: str,
    scene: int,
    view_key: str,
) -> list[dict[str, object]]:
    require_development_category(category)
    spec = CATEGORIES[category]
    symmetries = development_symmetries(category)
    identity = identity_symmetry()
    rows: list[dict[str, object]] = []
    for prediction in predictions:
        candidate_key = f"{view_key}|{prediction.index0}"
        pose = as_object_to_world(prediction.matrix, VERIFIED_OBJECT_TO_WORLD)
        labels_defined = bool(np.isfinite(pose).all())
        if labels_defined:
            identity_match = match_candidate(mesh, pose, list(annotations), identity)
            symmetry_match = match_candidate(mesh, pose, list(annotations), symmetries)
            labels = {
                tolerance.name: label_candidate(
                    symmetry_match.error_mm, spec.diameter_mm, tolerance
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
        rows.append(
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
                "label_identity_10pct": "" if identity_match is None else identity_label_10,
                **{
                    f"label_{name}": ("" if symmetry_match is None else labels[name])
                    for name in labels
                },
            }
        )
    return rows


def write_label_store(
    *,
    root: Path,
    inventory: Sequence[ViewSpec],
    admitted_keys: Sequence[str],
    output_dir: Path,
    meshes: Mapping[str, TriangleMesh] | None = None,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise IntegrityError(f"refusing to overwrite label store {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded_meshes = dict(meshes or {})
    annotation_cache: dict[tuple[str, int], list[np.ndarray]] = {}
    rows: list[dict[str, object]] = []
    admitted = set(admitted_keys)
    for view in inventory:
        if view.view_key not in admitted:
            continue
        require_development_category(view.category)
        paths = view_paths(root, view)
        mesh = loaded_meshes.get(view.category)
        if mesh is None:
            mesh = load_stl_mm(paths.cad)
            loaded_meshes[view.category] = mesh
        scene_key = (view.category, view.scene)
        if scene_key not in annotation_cache:
            annotation_cache[scene_key] = load_strict_annotations(paths.annotations)
        predictions = load_pose_table(
            paths.predictions,
            checker=lambda matrix: check_ppf_transform(matrix, PPF_POLICY_ORIENTED),
        )
        rows.extend(
            label_view(
                mesh=mesh,
                predictions=predictions,
                annotations=annotation_cache[scene_key],
                category=view.category,
                scene=view.scene,
                view_key=view.view_key,
            )
        )
    write_csv(output_dir / "labels.csv", rows)
    by_key = {str(row["candidate_key"]): row for row in rows}
    if len(by_key) != len(rows):
        raise IntegrityError("label store contains duplicate candidate keys")
    payload = {
        "schema": LABEL_SCHEMA,
        "n_rows": len(rows),
        "keys": [str(row["candidate_key"]) for row in rows],
        "tolerances": [tolerance.name for tolerance in TOLERANCES],
    }
    (output_dir / "index.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_category_labels(store_dir: Path, category: str) -> dict[str, bool]:
    require_development_category(category)
    from pose_verification.evaluation.development import read_csv

    labels = {}
    for row in read_csv(Path(store_dir) / "labels.csv"):
        if row["category"] != category:
            continue
        if row["valid_transform"] != "True":
            continue
        labels[row["candidate_key"]] = row["label_10pct"] == "True"
    return labels


def compare_label_rows(
    fresh: Sequence[Mapping[str, object]],
    historical: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    historical_by_key = {row["candidate_key"]: row for row in historical}
    mismatches = []
    max_abs = 0.0
    missing = []
    extra = []
    fresh_keys = [str(row["candidate_key"]) for row in fresh]
    hist_keys = [row["candidate_key"] for row in historical]
    missing = [key for key in hist_keys if key not in set(fresh_keys)]
    extra = [key for key in fresh_keys if key not in historical_by_key]
    discrete_fields = (
        "valid_transform",
        "diagnostic_label",
        "matched_gt_index0",
        "symmetry_index0",
        "symmetry_tied",
        "identity_matched_gt_index0",
        "label_identity_10pct",
        "label_2mm",
        "label_5pct",
        "label_10pct",
        "label_15pct",
    )
    distance_fields = ("max_displacement_no_sym_mm", "max_displacement_sym_mm")
    for row in fresh:
        key = str(row["candidate_key"])
        previous = historical_by_key.get(key)
        if previous is None:
            continue
        for field in discrete_fields:
            if _norm(row.get(field)) != _norm(previous.get(field)):
                mismatches.append(
                    {
                        "candidate_key": key,
                        "field": field,
                        "fresh": row.get(field),
                        "historical": previous.get(field),
                    }
                )
        for field in distance_fields:
            left = row.get(field)
            right = previous.get(field)
            if _norm(left) == "" and _norm(right) == "":
                continue
            if _norm(left) == "" or _norm(right) == "":
                mismatches.append(
                    {
                        "candidate_key": key,
                        "field": field,
                        "fresh": left,
                        "historical": right,
                    }
                )
                continue
            error = abs(float(left) - float(right))
            max_abs = max(max_abs, error)
            if error != 0.0:
                mismatches.append(
                    {
                        "candidate_key": key,
                        "field": field,
                        "fresh": left,
                        "historical": right,
                        "abs_error_mm": error,
                    }
                )
    return {
        "n_fresh": len(fresh),
        "n_historical": len(historical),
        "missing": missing,
        "extra": extra,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:50],
        "max_abs_distance_error_mm": max_abs,
        "exact_discrete": not any(item["field"] in discrete_fields for item in mismatches),
    }


def _norm(value: object) -> str:
    if value is True:
        return "True"
    if value is False:
        return "False"
    if value is None:
        return ""
    return str(value)

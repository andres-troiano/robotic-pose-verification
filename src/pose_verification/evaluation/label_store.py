"""Geometry labels stored apart from feature reconstruction.

Each category has its own folder with operational rows for valid proposals and a
separate file of diagnostic rows for invalid ones. A fitting consumer opens only
the folders of the categories it may use.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import (
    DEVELOPMENT_PLAN,
    TRANSFER,
    CategoryPlan,
    ScopeError,
)
from pose_verification.datasets.robi_inventory import ViewPaths, ViewSpec
from pose_verification.datasets.robi_layout import category_layout, layout_view_paths
from pose_verification.datasets.robi_scene import load_pose_table, pose_names_follow_numeric_order
from pose_verification.datasets.synthetic_scenes import verify_synthetic_tree
from pose_verification.evaluation.alignment import VERIFIED_OBJECT_TO_WORLD, as_object_to_world
from pose_verification.evaluation.axial_labels import AxialLabelResult
from pose_verification.evaluation.category_symmetry import (
    AxialGrid,
    Symmetry,
    category_symmetries,
)
from pose_verification.evaluation.development import write_csv
from pose_verification.evaluation.displacement import identity_symmetry, match_candidate
from pose_verification.evaluation.labels import TOLERANCES, label_candidate
from pose_verification.evaluation.reconcile_features import key_coverage
from pose_verification.geometry.mesh import TriangleMesh, load_stl_mm
from pose_verification.geometry.transforms import (
    PPF_POLICY_ORIENTED,
    check_ppf_transform,
    check_rigid_transform,
)
from pose_verification.preprocessing.storage import IntegrityError, read_json
from pose_verification.protocol.input_verification import VerifiedInputs

LABEL_SCHEMA = "development_label_partition_v1"
OPERATIONAL_FILE = "operational.csv"
DIAGNOSTIC_FILE = "diagnostic.csv"
INDEX_FILE = "index.json"
SHARED_LABEL_FILE = "labels.csv"
PRIMARY_TOLERANCE = "10pct"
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
    DEVELOPMENT_PLAN.require_category(category)
    return category_symmetries(DEVELOPMENT_PLAN)[category]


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
    """Label one development view. Reserved labels come only from ``write_label_store``."""

    return _label_rows(
        mesh=mesh,
        predictions=predictions,
        annotations=annotations,
        category=category,
        scene=scene,
        view_key=view_key,
        symmetries=development_symmetries(category),
    )


def _label_rows(
    *,
    mesh: TriangleMesh,
    predictions: Sequence,
    annotations: Sequence[np.ndarray],
    category: str,
    scene: int,
    view_key: str,
    symmetries: Symmetry,
) -> list[dict[str, object]]:
    spec = category_layout(category)
    identity = identity_symmetry()
    rows: list[dict[str, object]] = []
    for prediction in predictions:
        candidate_key = f"{view_key}|{prediction.index0}"
        pose = as_object_to_world(prediction.matrix, VERIFIED_OBJECT_TO_WORLD)
        labels_defined = bool(np.isfinite(pose).all())
        axial = None
        if labels_defined:
            identity_match = match_candidate(mesh, pose, list(annotations), identity)
            if isinstance(symmetries, AxialGrid):
                symmetry_match, axial = symmetries.match(
                    mesh, pose, list(annotations), spec.diameter_mm
                )
            else:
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
                **(_axial_fields(axial) if isinstance(symmetries, AxialGrid) else {}),
            }
        )
    return rows


def _axial_fields(axial: AxialLabelResult | None) -> dict[str, object]:
    """Record the grid behind an axial label and what stays open for continuous rotation."""

    if axial is None:
        return {"axial_samples": "", "unresolved_continuous": ""}
    return {
        "axial_samples": axial.refined_n or axial.n,
        "unresolved_continuous": ";".join(
            item.name for item in axial.thresholds if item.unresolved_continuous
        ),
    }


def write_label_store(
    *,
    root: Path,
    inventory: Sequence[ViewSpec],
    admitted_keys: Sequence[str],
    output_dir: Path,
    meshes: Mapping[str, TriangleMesh] | None = None,
    plan: CategoryPlan = DEVELOPMENT_PLAN,
    geometry: Mapping[str, object] | None = None,
    specification: Mapping[str, object] | None = None,
    inputs: VerifiedInputs | None = None,
    provenance: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Label the admitted views and publish one partition per category.

    A plan with reserved categories derives every symmetry from its geometry record and
    uses only the meshes of its own tree. That is an authorized generated tree or, in
    transfer scope, the files of ``inputs``, whose bytes are compared with the receipt.
    ``provenance`` is stored in every partition, so each can be checked without the others.
    """

    for view in inventory:
        plan.require_category(view.category)
    symmetries = category_symmetries(plan, geometry=geometry, specification=specification)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise IntegrityError(f"refusing to overwrite label store {output_dir}")
    if plan.reserved:
        if meshes is not None:
            raise ScopeError("reserved categories take their mesh from the fixture")
        if plan.scope != TRANSFER:
            verify_synthetic_tree(root, plan)
        elif inputs is None or inputs.receipt.scope != TRANSFER:
            raise ScopeError("transfer labels need verified inputs")
    loaded_meshes = dict(meshes or {})
    annotation_cache: dict[tuple[str, int], list[np.ndarray]] = {}
    rows: list[dict[str, object]] = []
    admitted = set(admitted_keys)
    for view in inventory:
        if view.view_key not in admitted:
            continue
        paths = layout_view_paths(root, view)
        if inputs is not None:
            _require_verified_labels_input(inputs, root, paths)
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
            _label_rows(
                mesh=mesh,
                predictions=predictions,
                annotations=annotation_cache[scene_key],
                category=view.category,
                scene=view.scene,
                view_key=view.view_key,
                symmetries=symmetries[view.category],
            )
        )
    categories = list(dict.fromkeys(view.category for view in inventory))
    return write_label_partitions(
        output_dir, rows, categories=categories, plan=plan, provenance=provenance
    )


def _require_verified_labels_input(inputs: VerifiedInputs, root: Path, paths: ViewPaths) -> None:
    """Compare the three files that a label depends on with the input receipt."""

    files = {name: getattr(paths, name) for name in ("cad", "annotations", "predictions")}
    inputs.authorize(root, list(files.values()))
    inputs.check(root, files, {name: sha256_file(path) for name, path in files.items()})


def write_label_partitions(
    store_dir: Path,
    rows: Sequence[Mapping[str, object]],
    *,
    categories: Sequence[str],
    plan: CategoryPlan = DEVELOPMENT_PLAN,
    provenance: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Publish keyed label rows as one folder per category."""

    store_dir = Path(store_dir)
    staging = store_dir.with_name(store_dir.name + ".staging")
    for path in (store_dir, staging):
        if path.exists():
            raise IntegrityError(f"refusing to overwrite label store {path}")
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for category in categories:
        grouped[plan.require_category(category)] = []
    for row in rows:
        if row["category"] not in grouped:
            raise IntegrityError(f"label row outside the requested categories: {row['candidate_key']}")
        grouped[str(row["category"])].append(row)
    try:
        for category, members in grouped.items():
            keys = _checked_keys(members, category)
            folder = staging / category
            write_csv(folder / OPERATIONAL_FILE, [row for row in members if _is_operational(row)])
            write_csv(folder / DIAGNOSTIC_FILE, [row for row in members if not _is_operational(row)])
            index = {
                "schema": LABEL_SCHEMA,
                **plan.record,
                "category": category,
                "keys": keys,
                "files": {
                    name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                    for name in (OPERATIONAL_FILE, DIAGNOSTIC_FILE)
                },
                "tolerances": [tolerance.name for tolerance in TOLERANCES],
                **({} if provenance is None else {"provenance": dict(provenance)}),
            }
            (folder / INDEX_FILE).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        staging.rename(store_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"schema": LABEL_SCHEMA, "n_rows": len(rows), "categories": list(grouped)}


def require_partitioned_labels(store_dir: Path) -> None:
    """Reject a store whose categories share one file. An absent store is allowed."""

    if (Path(store_dir) / SHARED_LABEL_FILE).exists():
        raise IntegrityError(
            f"{store_dir} keeps all categories in one label file and is preserved as historical "
            "evidence; use a new output directory"
        )


def load_fitting_labels(
    store_dir: Path,
    *,
    allowed_categories: Sequence[str],
    keys: Sequence[str],
    tolerance: str = PRIMARY_TOLERANCE,
    plan: CategoryPlan = DEVELOPMENT_PLAN,
) -> dict[str, bool]:
    """Return labels for exactly ``keys``, opening only allowed category folders.

    Requests are checked before any file access. Diagnostic rows are never opened.
    """

    allowed = {plan.require_category(category) for category in allowed_categories}
    if tolerance not in {item.name for item in TOLERANCES}:
        raise ValueError(f"unknown label tolerance: {tolerance}")
    keys = list(keys)
    if len(set(keys)) != len(keys):
        raise IntegrityError("requested label keys must be unique")
    needed = list(dict.fromkeys(key.split("|", 1)[0] for key in keys))
    disallowed = [category for category in needed if category not in allowed]
    if disallowed:
        raise ScopeError(f"labels requested outside the allowed categories: {disallowed}")

    labels: dict[str, bool] = {}
    for category in needed:
        index = _partition_index(store_dir, category, plan)
        for row in _partition_rows(store_dir, category, index, OPERATIONAL_FILE):
            value = row[f"label_{tolerance}"]
            if value not in ("True", "False"):
                raise IntegrityError(f"undefined operational label for {row['candidate_key']}")
            labels[row["candidate_key"]] = value == "True"
    missing = [key for key in keys if key not in labels]
    if missing:
        raise IntegrityError(f"{len(missing)} fitting labels are missing, first {missing[0]}")
    return {key: labels[key] for key in keys}


def require_label_partition(
    store_dir: Path,
    category: str,
    *,
    keys: Sequence[str],
    provenance: Mapping[str, object],
    plan: CategoryPlan,
) -> str:
    """Check that one partition holds exactly ``keys`` and came from this evidence.

    Only the index of that category is opened. Its hash is returned to identify it.
    """

    index = _partition_index(store_dir, plan.require_category(category), plan)
    if index.get("provenance") != dict(provenance):
        raise IntegrityError(f"labels of {category} were made from other evidence")
    if index["keys"] != list(keys):
        raise IntegrityError(f"labels of {category} cover other proposals")
    return sha256_file(Path(store_dir) / category / INDEX_FILE)


def read_label_rows(
    store_dir: Path, *, plan: CategoryPlan = DEVELOPMENT_PLAN
) -> list[dict[str, str]]:
    """Read every partition, including diagnostics, for evaluation-side checks only."""

    rows: list[dict[str, str]] = []
    for category in plan.categories:
        if not (Path(store_dir) / category).is_dir():
            continue
        index = _partition_index(store_dir, category, plan)
        by_key = {
            row["candidate_key"]: row
            for name in (OPERATIONAL_FILE, DIAGNOSTIC_FILE)
            for row in _partition_rows(store_dir, category, index, name)
        }
        if set(by_key) != set(index["keys"]):
            raise IntegrityError(f"label partition is incomplete for {category}")
        rows.extend(by_key[key] for key in index["keys"])
    return rows


def _partition_index(store_dir: Path, category: str, plan: CategoryPlan) -> dict:
    index = read_json(Path(store_dir) / category / INDEX_FILE)
    if index.get("schema") != LABEL_SCHEMA or index.get("category") != category:
        raise IntegrityError(f"label partition index does not belong to {category}")
    plan.require_record(index)
    return index


def _partition_rows(store_dir: Path, category: str, index: Mapping, name: str) -> list[dict[str, str]]:
    path = Path(store_dir) / category / name
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != index["files"].get(name):
        raise IntegrityError(f"label partition file changed: {category}/{name}")
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"), newline="")))
    keys = _checked_keys(rows, category)
    if not set(keys) <= set(index["keys"]):
        raise IntegrityError(f"label partition has unindexed keys: {category}/{name}")
    if any(_is_operational(row) != (name == OPERATIONAL_FILE) for row in rows):
        raise IntegrityError(f"operational and diagnostic labels are mixed: {category}/{name}")
    return rows


def _checked_keys(rows: Sequence[Mapping[str, object]], category: str) -> list[str]:
    keys = [str(row["candidate_key"]) for row in rows]
    if any(row["category"] != category for row in rows) or any(
        not key.startswith(f"{category}|") for key in keys
    ):
        raise IntegrityError(f"label rows from another category in {category}")
    if len(set(keys)) != len(keys):
        raise IntegrityError(f"duplicate label keys in {category}")
    if any(not _diagnostic_flag_is_consistent(row) for row in rows):
        raise IntegrityError(f"diagnostic flag contradicts transform validity in {category}")
    return keys


def _is_operational(row: Mapping[str, object]) -> bool:
    return _norm(row["valid_transform"]) == "True"


def _diagnostic_flag_is_consistent(row: Mapping[str, object]) -> bool:
    """``diagnostic_label`` marks an invalid transform whose distance is descriptive only."""

    return {_norm(row["valid_transform"]), _norm(row["diagnostic_label"])} == {"True", "False"}


def compare_label_rows(
    fresh: Sequence[Mapping[str, object]],
    historical: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    """Compare every label field and distance after requiring one-to-one keys in order."""

    keys = key_coverage(
        [str(row["candidate_key"]) for row in fresh],
        [row["candidate_key"] for row in historical],
    )
    historical_by_key = {row["candidate_key"]: row for row in historical}
    mismatches = []
    max_abs = 0.0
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
    flag_errors = [
        str(row["candidate_key"])
        for row in (*fresh, *historical)
        if not _diagnostic_flag_is_consistent(row)
    ]
    return {
        "keys": keys,
        "n_invalid_fresh": sum(not _is_operational(row) for row in fresh),
        "n_invalid_historical": sum(not _is_operational(row) for row in historical),
        "n_diagnostic_flag_errors": len(flag_errors),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:50],
        "max_abs_distance_error_mm": max_abs,
        "exact_discrete": not any(item["field"] in discrete_fields for item in mismatches),
        "exact": keys["exact"] and not mismatches and not flag_errors,
    }


def _norm(value: object) -> str:
    if value is True:
        return "True"
    if value is False:
        return "False"
    if value is None:
        return ""
    return str(value)

"""Deterministic proposal sample and exact comparison of two depth renderers.

These functions take rows and arrays supplied by the caller. They open no
files, choose no renderer and cannot authorize a run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from pose_verification.evaluation.evidence_cache import encode_candidate_map
from pose_verification.evaluation.support import evidence_maps
from pose_verification.geometry.camera import DepthMap
from pose_verification.protocol.specification import fingerprint
from pose_verification.rendering.compare import compare_downstream, compare_renders, equivalent
from pose_verification.rendering.depth import RenderResult

SELECTION_FIELDS = (
    "candidate_key",
    "view_key",
    "candidate_index0",
    "valid_transform",
    "transform_reasons",
    "view_status",
)
PARITY_RULE = {
    "timing": (
        "after separate authorization, before any reserved feature is published and "
        "before any model is fitted"
    ),
    "population": "valid proposals on admitted views of every planned reserved scene",
    "order": "view number, then zero-based proposal index, both compared as integers",
    "positions": ["0", "floor((n - 1) / 2)", "n - 1"],
    "repeated_positions": "kept once",
    "selection_inputs": list(SELECTION_FIELDS),
    "binding": "the ordered keys and the ordered valid inventory are hashed before rendering",
    "empty_scene": "recorded with no key",
    "category_without_key": "blocks the run",
    "exact": [
        "shape",
        "dtype",
        "silhouette",
        "background",
        "depth",
        "skipped triangles",
        "native classes",
        "support",
        "neighbouring agreement bands",
        "fractions",
        "eligibility",
        "crop",
        "signed tensor",
    ],
    "undefined_values": "undefined for one renderer only if undefined for both",
    "failure": (
        "a mismatch, a missing comparison or an unresolved boundary stops the run before "
        "publication or training; the evidence is kept and returned for review"
    ),
    "prohibited": [
        "timing comparison",
        "tuning or threshold adjustment",
        "method selection",
        "outcome review",
        "automatic change of renderer",
    ],
    "interpretation": "a passing sample does not prove equivalence for every reserved proposal",
}


def planned_target_scenes(specification: Mapping[str, object]) -> list[tuple[str, int]]:
    """List the planned (category, scene) pairs in fold order, without reading data."""

    targets = [item["target"] for item in specification["folds"]["plan"]]
    return [(target, int(scene)) for target in targets for scene in specification["data"]["scenes"]]


def select_parity_sample(
    rows: Sequence[Mapping[str, object]],
    *,
    planned_scenes: Sequence[tuple[str, int]],
) -> dict[str, object]:
    """Select the first, middle and last valid proposal of each planned scene."""

    if len(set(planned_scenes)) != len(planned_scenes):
        raise ValueError("planned scenes contain duplicates")
    valid: dict[tuple[str, int], list[tuple[tuple, str]]] = {scene: [] for scene in planned_scenes}
    seen: set[str] = set()
    for row in rows:
        scene, order, key = _checked_row(row)
        if key in seen:
            raise ValueError(f"duplicate proposal key {key}")
        seen.add(key)
        if scene not in valid:
            raise ValueError(f"proposal {key} belongs to an unplanned scene")
        if row["view_status"] == "admitted" and row["valid_transform"]:
            valid[scene].append((order, key))

    scenes = []
    ordered_inventory: list[str] = []
    for category, scene in planned_scenes:
        keys = [key for _order, key in sorted(valid[(category, scene)])]
        ordered_inventory.extend(keys)
        n = len(keys)
        positions = sorted({0, (n - 1) // 2, n - 1}) if n else []
        scenes.append(
            {
                "category": category,
                "scene": scene,
                "n_valid": n,
                "positions": positions,
                "candidate_keys": [keys[position] for position in positions],
            }
        )
    categories = list(dict.fromkeys(category for category, _scene in planned_scenes))
    covered = {item["category"] for item in scenes if item["n_valid"]}
    body = {
        "schema": "renderer_parity_selection",
        "scenes": scenes,
        "candidate_keys": [key for item in scenes for key in item["candidate_keys"]],
        "empty_scenes": [
            f"{item['category']}|{item['scene']}" for item in scenes if not item["n_valid"]
        ],
        "blocked_categories": [name for name in categories if name not in covered],
        "valid_inventory_sha256": fingerprint(ordered_inventory),
    }
    return {**body, "selection_sha256": fingerprint(body)}


def compare_proposal(
    candidate_key: str,
    *,
    measured: DepthMap,
    reference: RenderResult,
    candidate: RenderResult,
) -> dict[str, object]:
    """Compare one pair of renders and everything derived from them, without tolerance."""

    render = compare_renders(reference, candidate)
    checks = {
        "shape": render.shape_match,
        "dtype": render.dtype_match
        and reference.depth_mm.dtype == np.float64
        and reference.silhouette.dtype == np.bool_,
    }
    tensor_defined = None
    # Different shapes cannot be scored against the same measured depth.
    if render.shape_match:
        downstream = compare_downstream(measured, reference, candidate)
        tensor_defined = downstream["tensor_equal"] is not None
        checks.update(
            {
                "silhouette": render.silhouette_match,
                "background": render.background_match,
                "depth": render.depth_exact,
                "skipped triangles": render.skipped_match,
                "native classes": not any(downstream["class_mismatch"].values()),
                "support": downstream["support_equal"],
                "neighbouring agreement bands": all(
                    downstream["neighbour_support_equal"].values()
                ),
                "fractions": downstream["native_fractions_equal"] in (True, None),
                "eligibility": downstream["eligibility_equal"],
                "crop": _same_crop(candidate_key, measured, reference, candidate),
                "signed tensor": downstream["tensor_equal"] in (True, None),
            }
        )
        checks["shared comparison rule"] = equivalent(render, downstream)
    checks = {name: bool(value) for name, value in checks.items()}
    matched = all(checks.values()) and render.shape_match
    failed = next((name for name, value in checks.items() if not value), None)
    return {
        "candidate_key": candidate_key,
        "matched": matched,
        "checks": checks,
        "tensor_defined": tensor_defined,
        "first_divergence": (
            None
            if matched
            else {"candidate_key": candidate_key, "check": failed, "pixel": render.first_divergence}
        ),
    }


def summarize_parity(
    selection: Mapping[str, object],
    comparisons: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Reconcile the comparisons with the bound selection and report coverage."""

    body = {name: value for name, value in selection.items() if name != "selection_sha256"}
    if fingerprint(body) != selection.get("selection_sha256"):
        raise ValueError("parity selection differs from its recorded hash")
    expected = list(selection["candidate_keys"])
    compared = [str(item["candidate_key"]) for item in comparisons]
    missing = [key for key in expected if key not in set(compared)]
    failures = [item for item in comparisons if item["matched"] is not True]
    problems = []
    if selection["blocked_categories"]:
        problems.append("a planned category has no checkable proposal")
    if not expected:
        problems.append("no proposal was selected")
    if missing:
        problems.append("selected proposals were not compared")
    if not missing and compared != expected:
        problems.append("compared keys differ from the bound selection")
    if failures:
        problems.append("the renderers differ")
    return {
        "schema": "renderer_parity_result",
        "selection_sha256": selection["selection_sha256"],
        "passed": not problems,
        "problems": problems,
        "n_selected": len(expected),
        "n_compared": len(compared),
        "n_matched": len(compared) - len(failures),
        "n_with_defined_tensor": sum(item["tensor_defined"] is True for item in comparisons),
        "missing_keys": missing,
        "empty_scenes": list(selection["empty_scenes"]),
        "blocked_categories": list(selection["blocked_categories"]),
        "first_divergence": failures[0]["first_divergence"] if failures else None,
        "interpretation": PARITY_RULE["interpretation"],
    }


def _checked_row(row: Mapping[str, object]) -> tuple[tuple[str, int], tuple, str]:
    if set(row) != set(SELECTION_FIELDS):
        differing = sorted(set(row) ^ set(SELECTION_FIELDS))
        raise ValueError(f"selection rows must hold inventory and validity fields only: {differing}")
    key = str(row["candidate_key"])
    parts = key.split("|")
    if len(parts) != 6 or f"{row['view_key']}|{row['candidate_index0']}" != key:
        raise ValueError(f"inconsistent proposal key {key}")
    category, scene, sensor, generator, view, index = parts
    if any(not text.isdigit() or str(int(text)) != text for text in (scene, view, index)):
        raise ValueError(f"scene, view and proposal index must be plain integers: {key}")
    if not isinstance(row["valid_transform"], bool):
        raise ValueError(f"transform validity must be boolean for {key}")
    if row["view_status"] not in ("admitted", "excluded"):
        raise ValueError(f"unresolved view status for {key}")
    return (category, int(scene)), (int(view), int(index), sensor, generator), key


def _same_crop(
    candidate_key: str,
    measured: DepthMap,
    reference: RenderResult,
    candidate: RenderResult,
) -> bool:
    left, right = (
        encode_candidate_map(
            candidate_key=candidate_key,
            evidence=evidence_maps(measured, rendered),
            native_shape=rendered.depth_mm.shape,
            valid_transform=True,
        )
        for rendered in (reference, candidate)
    )
    if (left.status, left.origin_row, left.origin_col) != (
        right.status,
        right.origin_row,
        right.origin_col,
    ):
        return False
    if left.crop is None or right.crop is None:
        return left.crop is right.crop
    return left.crop.dtype == right.crop.dtype and np.array_equal(left.crop, right.crop)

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
from pose_verification.preprocessing.storage import fingerprint
from pose_verification.rendering.compare import compare_downstream, compare_renders, equivalent
from pose_verification.rendering.depth import RenderResult

VIEW_FIELDS = ("view_key", "view_status", "n_proposals")
PROPOSAL_FIELDS = (
    "candidate_key",
    "view_key",
    "candidate_index0",
    "valid_transform",
    "transform_reasons",
)
MAX_CHECKS_PER_SCENE = 3
PARITY_RULE = {
    "timing": (
        "after separate authorization, before any reserved feature is published and "
        "before any model is fitted"
    ),
    "population": "valid proposals on admitted views of every planned reserved scene",
    "order": (
        "canonical inventory order, which is the order of each scene's view list, then "
        "zero-based proposal index; view numbers are never sorted"
    ),
    "positions": ["0", "floor((n - 1) / 2)", "n - 1"],
    "repeated_positions": "kept once",
    "max_checks_per_scene": MAX_CHECKS_PER_SCENE,
    "selection_inputs": {"views": list(VIEW_FIELDS), "proposals": list(PROPOSAL_FIELDS)},
    "binding": "the ordered keys and the ordered valid inventory are hashed before rendering",
    "empty_scene": "recorded with no key only if its admitted views were read and counted",
    "missing_scene": "a planned scene without a listed or admitted view stops the run",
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
# Code that decides a comparison. A stored result is valid only while all of it is unchanged.
COMPARISON_CODE = (
    "datasets/category_plan.py",
    "datasets/extracted_inputs.py",
    "datasets/fixture_root.py",
    "datasets/inference_view.py",
    "datasets/input_receipt.py",
    "datasets/robi_inventory.py",
    "datasets/robi_layout.py",
    "datasets/robi_scene.py",
    "evaluation/alignment.py",
    "evaluation/evidence_cache.py",
    "evaluation/renderer_dispatch.py",
    "evaluation/renderer_parity.py",
    "evaluation/renderer_rehearsal.py",
    "evaluation/support.py",
    "geometry/camera.py",
    "geometry/mesh.py",
    "geometry/transforms.py",
    "models/spatial_maps.py",
    "preprocessing/storage.py",
    "protocol/input_verification.py",
    "rendering/compare.py",
    "rendering/compiled.py",
    "rendering/depth.py",
    "rendering/triangle_depth.cpp",
)
REQUIRED_CHECKS = {*PARITY_RULE["exact"], "shared comparison rule"}


def planned_target_scenes(specification: Mapping[str, object]) -> list[tuple[str, int]]:
    """List the planned (category, scene) pairs in fold order, without reading data."""

    targets = [item["target"] for item in specification["folds"]["plan"]]
    return [(target, int(scene)) for target in targets for scene in specification["data"]["scenes"]]


def select_parity_sample(
    views: Sequence[Mapping[str, object]],
    proposals: Sequence[Mapping[str, object]],
    *,
    planned_scenes: Sequence[tuple[str, int]],
) -> dict[str, object]:
    """Select the first, lower-middle and last valid proposal of each planned scene.

    ``views`` is the canonical inventory in its own order. It also separates a scene
    that was read and is empty from one that is missing.
    """

    if len(set(planned_scenes)) != len(planned_scenes):
        raise ValueError("planned scenes contain duplicates")
    by_scene: dict[tuple[str, int], list[str]] = {scene: [] for scene in planned_scenes}
    admitted: dict[str, int] = {}
    known: set[str] = set()
    for view in views:
        scene, key, count = _checked_view(view)
        if key in known:
            raise ValueError(f"duplicate view key {key}")
        known.add(key)
        if scene not in by_scene:
            raise ValueError(f"view {key} belongs to an unplanned scene")
        by_scene[scene].append(key)
        if count is not None:
            admitted[key] = count
    found: dict[str, dict[int, bool]] = {key: {} for key in admitted}
    for row in proposals:
        view_key, index = _checked_proposal(row)
        if view_key not in found:
            raise ValueError(f"proposal {row['candidate_key']} is not on a listed admitted view")
        if index in found[view_key]:
            raise ValueError(f"duplicate proposal key {row['candidate_key']}")
        found[view_key][index] = row["valid_transform"]
    for key, count in admitted.items():
        if set(found[key]) != set(range(count)):
            raise ValueError(f"proposals do not match the recorded count of {key}")

    scenes = []
    ordered_inventory: list[str] = []
    for category, scene in planned_scenes:
        label = f"{category}|{scene}"
        listed = by_scene[(category, scene)]
        read = [key for key in listed if key in admitted]
        if not listed:
            raise ValueError(f"planned scene is missing from the inventory: {label}")
        if not read:
            raise ValueError(f"planned scene has no admitted view: {label}")
        keys = [f"{key}|{index}" for key in read for index in sorted(found[key]) if found[key][index]]
        ordered_inventory.extend(keys)
        n = len(keys)
        positions = sorted({0, (n - 1) // 2, n - 1}) if n else []
        scenes.append(
            {
                "category": category,
                "scene": scene,
                "n_listed_views": len(listed),
                "n_admitted_views": len(read),
                "n_proposals": sum(admitted[key] for key in read),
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
        "view_inventory_sha256": fingerprint(
            [[view[name] for name in VIEW_FIELDS] for view in views]
        ),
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

    checks, values = _layout_checks(measured, reference, candidate)
    tensor_defined, pixel = None, None
    # Arrays of another shape or type cannot go through the shared scoring and cropping steps.
    if all(checks.values()):
        render = compare_renders(reference, candidate)
        downstream = compare_downstream(measured, reference, candidate)
        tensor_defined = downstream["tensor_equal"] is not None
        pixel = render.first_divergence
        values["skipped triangles"] = (
            int(reference.skipped_nonpositive_triangles),
            int(candidate.skipped_nonpositive_triangles),
        )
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
                "shared comparison rule": equivalent(render, downstream),
            }
        )
    checks = {name: bool(value) for name, value in checks.items()}
    failed = next((name for name, value in checks.items() if not value), None)
    divergence = None
    if failed is not None:
        left, right = values.get(failed, (None, None))
        divergence = {
            "candidate_key": candidate_key,
            "check": failed,
            "pixel": pixel,
            "reference": left,
            "candidate": right,
        }
    return {
        "candidate_key": candidate_key,
        "matched": failed is None,
        "checks": checks,
        "tensor_defined": tensor_defined,
        "first_divergence": divergence,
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
    incomplete = [
        item
        for item in comparisons
        if item["matched"] is True
        and (set(item["checks"]) != REQUIRED_CHECKS or not all(item["checks"].values()))
    ]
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
    if incomplete:
        problems.append("a comparison did not run every declared check")
    return {
        "schema": "renderer_parity_result",
        "selection_sha256": selection["selection_sha256"],
        "passed": not problems,
        "problems": problems,
        "n_selected": len(expected),
        "n_compared": len(compared),
        "n_matched": len(compared) - len(failures) - len(incomplete),
        "n_with_defined_tensor": sum(item["tensor_defined"] is True for item in comparisons),
        "missing_keys": missing,
        "empty_scenes": list(selection["empty_scenes"]),
        "blocked_categories": list(selection["blocked_categories"]),
        "first_divergence": failures[0]["first_divergence"] if failures else None,
        "interpretation": PARITY_RULE["interpretation"],
    }


def _checked_view(view: Mapping[str, object]) -> tuple[tuple[str, int], str, int | None]:
    _require_fields(view, VIEW_FIELDS)
    key, status, count = str(view["view_key"]), view["view_status"], view["n_proposals"]
    parts = key.split("|")
    if len(parts) != 5 or not (_plain_integer(parts[1]) and _plain_integer(parts[4])):
        raise ValueError(f"scene and view must be plain integers: {key}")
    if status not in ("admitted", "excluded"):
        raise ValueError(f"unresolved view status for {key}")
    if status == "excluded" and count is not None:
        raise ValueError(f"excluded view {key} must not count proposals")
    if status == "admitted" and (type(count) is not int or count < 0):
        raise ValueError(f"admitted view {key} needs a proposal count")
    return (parts[0], int(parts[1])), key, count


def _checked_proposal(row: Mapping[str, object]) -> tuple[str, int]:
    _require_fields(row, PROPOSAL_FIELDS)
    key, index = str(row["candidate_key"]), row["candidate_index0"]
    if type(index) is not int or index < 0 or f"{row['view_key']}|{index}" != key:
        raise ValueError(f"inconsistent proposal key {key}")
    if not isinstance(row["valid_transform"], bool):
        raise ValueError(f"transform validity must be boolean for {key}")
    return str(row["view_key"]), index


def _require_fields(row: Mapping[str, object], fields: tuple[str, ...]) -> None:
    if set(row) != set(fields):
        raise ValueError(
            "selection inputs must hold inventory and validity fields only: "
            f"{sorted(set(row) ^ set(fields))}"
        )


def _plain_integer(text: str) -> bool:
    return text.isdigit() and str(int(text)) == text


def _layout_checks(
    measured: DepthMap, reference: RenderResult, candidate: RenderResult
) -> tuple[dict[str, bool], dict[str, tuple]]:
    layouts = [
        (
            {"depth": list(np.shape(item.depth_mm)), "silhouette": list(np.shape(item.silhouette))},
            {
                "depth": str(np.asarray(item.depth_mm).dtype),
                "silhouette": str(np.asarray(item.silhouette).dtype),
            },
        )
        for item in (reference, candidate)
    ]
    native = list(measured.depth_mm.shape)
    shapes, dtypes = zip(*layouts, strict=True)
    checks = {
        "shape": all(shape == {"depth": native, "silhouette": native} for shape in shapes),
        "dtype": all(dtype == {"depth": "float64", "silhouette": "bool"} for dtype in dtypes),
    }
    return checks, {"shape": shapes, "dtype": dtypes}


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

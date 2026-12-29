from __future__ import annotations

import copy
from functools import partial
import os
from pathlib import Path
import random

import numpy as np
import pytest

from pose_verification.datasets.inference_view import load_inference_view
from pose_verification.evaluation.isolated_features import reconstruct_view_features
from pose_verification.evaluation.renderer_parity import (
    PARITY_RULE,
    compare_proposal,
    planned_target_scenes,
    select_parity_sample,
    summarize_parity,
)
from pose_verification.geometry.camera import DepthMap
from pose_verification.protocol.specification import TRANSFER_TARGETS, packaged_specification
from pose_verification.rendering.compiled import CompiledDepthLibrary, render_depth_compiled
from pose_verification.rendering.depth import RenderResult, render_depth
from feature_fixtures import INTRINSICS, box_mesh, object_pose, write_scene

LIBRARY = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")
SCENE = ("gear", 1)


def _row(view: int, index: int, *, scene=SCENE, valid: bool = True, status: str = "admitted"):
    view_key = f"{scene[0]}|{scene[1]}|Ensenso|PPF|{view}"
    return {
        "candidate_key": f"{view_key}|{index}",
        "view_key": view_key,
        "candidate_index0": index,
        "valid_transform": valid,
        "transform_reasons": [] if valid else ["orthogonality"],
        "view_status": status,
    }


def _suffixes(selection) -> list[str]:
    return ["|".join(key.split("|")[4:]) for key in selection["candidate_keys"]]


@pytest.mark.parametrize(
    "n, positions",
    [(0, []), (1, [0]), (2, [0, 1]), (3, [0, 1, 2]), (4, [0, 1, 3]), (5, [0, 2, 4]), (8, [0, 3, 7])],
)
def test_first_middle_and_last_positions_are_kept_once(n, positions) -> None:
    selection = select_parity_sample([_row(3, i) for i in range(n)], planned_scenes=[SCENE])
    assert selection["scenes"][0]["positions"] == positions
    assert _suffixes(selection) == [f"3|{i}" for i in positions]


def test_selection_ignores_input_order_and_sorts_numerically() -> None:
    rows = [_row(view, index) for view in (2, 10) for index in range(11)]
    expected = select_parity_sample(rows, planned_scenes=[SCENE])
    assert _suffixes(expected) == ["2|0", "2|10", "10|10"]
    shuffled = list(rows)
    random.Random(5).shuffle(shuffled)
    assert select_parity_sample(shuffled, planned_scenes=[SCENE]) == expected


def test_repeated_hypotheses_keep_their_distinct_indices() -> None:
    # Identical transforms are invisible here: only the full key identifies a proposal.
    selection = select_parity_sample([_row(4, 0), _row(4, 1), _row(4, 7)], planned_scenes=[SCENE])
    assert _suffixes(selection) == ["4|0", "4|1", "4|7"]
    with pytest.raises(ValueError, match="duplicate proposal key"):
        select_parity_sample([_row(4, 0), _row(4, 0)], planned_scenes=[SCENE])


def test_invalid_proposals_and_excluded_views_are_not_selected() -> None:
    rows = [_row(1, 0, valid=False), _row(1, 1), _row(0, 0, status="excluded"), _row(2, 0)]
    selection = select_parity_sample(rows, planned_scenes=[SCENE])
    assert _suffixes(selection) == ["1|1", "2|0"]
    assert selection["scenes"][0]["n_valid"] == 2


@pytest.mark.parametrize(
    "change, message",
    [
        ({"support": 0.4}, "validity fields only"),
        ({"label_10pct": True}, "validity fields only"),
        ({"view_status": "unreadable"}, "unresolved view status"),
        ({"valid_transform": "True"}, "must be boolean"),
        ({"candidate_index0": 5}, "inconsistent proposal key"),
        ({"candidate_key": "gear|1|Ensenso|PPF|3|00", "candidate_index0": "00"}, "plain integers"),
    ],
)
def test_selection_accepts_inventory_and_validity_only(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        select_parity_sample([{**_row(3, 0), **change}], planned_scenes=[SCENE])


def test_selection_is_limited_to_planned_scenes() -> None:
    with pytest.raises(ValueError, match="unplanned scene"):
        select_parity_sample([_row(1, 0, scene=("gear", 2))], planned_scenes=[SCENE])
    with pytest.raises(ValueError, match="contain duplicates"):
        select_parity_sample([], planned_scenes=[SCENE, SCENE])
    planned = planned_target_scenes(packaged_specification())
    assert len(planned) == 45
    assert list(dict.fromkeys(category for category, _ in planned)) == list(TRANSFER_TARGETS)


def test_empty_scene_is_recorded_and_an_empty_category_blocks() -> None:
    planned = [("gear", 1), ("gear", 2), ("eye_bolt", 1)]
    selection = select_parity_sample([_row(1, 0)], planned_scenes=planned)
    assert selection["empty_scenes"] == ["gear|2", "eye_bolt|1"]
    assert selection["blocked_categories"] == ["eye_bolt"]
    result = summarize_parity(selection, _comparisons(selection))
    assert not result["passed"]
    assert result["problems"] == ["a planned category has no checkable proposal"]
    nothing = select_parity_sample([], planned_scenes=[SCENE])
    assert not summarize_parity(nothing, [])["passed"]


def _render(*, x_mm: float = 0.0) -> tuple[DepthMap, RenderResult]:
    rendered = render_depth(box_mesh(), object_pose(x_mm=x_mm), INTRINSICS)
    depth = np.full((INTRINSICS.height, INTRINSICS.width), 37.0)
    depth[:, :14] = 30.0
    depth[:14, :] = 60.0
    missing = np.zeros(depth.shape, dtype=bool)
    missing[16, 16] = True
    depth[missing] = 0.0
    return DepthMap(depth_mm=depth, missing_mask=missing), rendered


def _altered(rendered: RenderResult, **changes) -> RenderResult:
    values = {
        "depth_mm": rendered.depth_mm.copy(),
        "silhouette": rendered.silhouette.copy(),
        "skipped_nonpositive_triangles": rendered.skipped_nonpositive_triangles,
        **changes,
    }
    return RenderResult(**values)


def _comparisons(selection, altered_key: str | None = None) -> list[dict[str, object]]:
    measured, reference = _render()
    depth = reference.depth_mm.copy()
    depth[16, 16] += 1e-9
    return [
        compare_proposal(
            key,
            measured=measured,
            reference=reference,
            candidate=_altered(reference, depth_mm=depth) if key == altered_key else reference,
        )
        for key in selection["candidate_keys"]
    ]


def test_identical_renders_match_on_every_declared_quantity() -> None:
    measured, reference = _render()
    result = compare_proposal(
        "k", measured=measured, reference=reference, candidate=_altered(reference)
    )
    assert result["matched"] and result["tensor_defined"] and result["first_divergence"] is None
    assert set(result["checks"]) - {"shared comparison rule"} == set(PARITY_RULE["exact"])


def test_deliberate_differences_are_detected() -> None:
    measured, reference = _render()
    tiny = reference.depth_mm.copy()
    tiny[16, 16] += 1e-9
    uncovered = reference.silhouette.copy()
    uncovered[16, 16] = False
    cleared = reference.depth_mm.copy()
    cleared[16, 16] = 0.0
    cases = {
        "depth": _altered(reference, depth_mm=tiny),
        "silhouette": _altered(reference, depth_mm=cleared, silhouette=uncovered),
        "dtype": _altered(reference, depth_mm=reference.depth_mm.astype(np.float32)),
        "shape": _altered(
            reference, depth_mm=reference.depth_mm[:-1], silhouette=reference.silhouette[:-1]
        ),
        "skipped triangles": _altered(reference, skipped_nonpositive_triangles=1),
    }
    for check, candidate in cases.items():
        result = compare_proposal(
            "k", measured=measured, reference=reference, candidate=candidate
        )
        assert not result["matched"]
        assert result["checks"][check] is False
        assert result["first_divergence"]["check"] == check


def test_undefined_values_must_be_undefined_for_both() -> None:
    measured, visible = _render()
    _measured, off_image = _render(x_mm=500.0)
    assert not off_image.silhouette.any()
    both = compare_proposal(
        "k", measured=measured, reference=off_image, candidate=_altered(off_image)
    )
    assert both["matched"] and both["tensor_defined"] is False
    one = compare_proposal("k", measured=measured, reference=visible, candidate=off_image)
    assert not one["matched"]
    assert one["checks"]["eligibility"] is False and one["checks"]["crop"] is False


def test_result_requires_every_bound_key_and_no_mismatch() -> None:
    selection = select_parity_sample([_row(1, i) for i in range(5)], planned_scenes=[SCENE])
    keys = selection["candidate_keys"]
    comparisons = _comparisons(selection)
    result = summarize_parity(selection, comparisons)
    assert result["passed"] and result["n_compared"] == result["n_with_defined_tensor"] == 3
    assert "does not prove equivalence" in result["interpretation"]

    missing = summarize_parity(selection, comparisons[:-1])
    assert not missing["passed"] and missing["missing_keys"] == [keys[-1]]
    assert not summarize_parity(selection, comparisons[::-1])["passed"]
    assert not summarize_parity(selection, [*comparisons, comparisons[0]])["passed"]

    mismatch = summarize_parity(selection, _comparisons(selection, altered_key=keys[1]))
    assert not mismatch["passed"] and mismatch["n_matched"] == 2
    assert mismatch["first_divergence"]["candidate_key"] == keys[1]
    assert mismatch["first_divergence"]["check"] == "depth"

    changed = copy.deepcopy(selection)
    changed["candidate_keys"][1] = "gear|1|Ensenso|PPF|1|1"
    with pytest.raises(ValueError, match="recorded hash"):
        summarize_parity(changed, comparisons)


@pytest.mark.skipif(not LIBRARY, reason="compiled rasterizer library is not configured")
def test_compiled_renderer_matches_at_the_reconstruction_dispatch_point(tmp_path: Path) -> None:
    improper = object_pose()
    improper[0, 0] = -1.0
    poses = [object_pose(), object_pose(x_mm=3.0), object_pose(x_mm=500.0), improper, object_pose()]
    files = write_scene(
        tmp_path,
        predictions={f"Object_{i}": pose.reshape(-1).tolist() for i, pose in enumerate(poses, 1)},
    )
    scene = load_inference_view(
        cad_path=files["cad"],
        depth_path=files["depth"],
        depth_meta_path=files["depth_meta"],
        camera_path=files["camera"],
        prediction_path=files["predictions"],
        view_list_path=files["view_list"],
        category="zigzag",
        scene=1,
        sensor="Ensenso",
        generator="PPF",
        view=10,
    )
    library = CompiledDepthLibrary(Path(LIBRARY))
    reference = reconstruct_view_features(scene).candidates
    candidate = reconstruct_view_features(
        scene, render_fn=partial(render_depth_compiled, library=library)
    ).candidates
    assert [item.ledger_row() for item in candidate] == [item.ledger_row() for item in reference]
    assert [item.valid_transform for item in reference] == [True, True, True, False, True]
    for left, right in zip(reference, candidate, strict=True):
        if left.evidence is None:
            assert right.evidence is None
            continue
        for name, values in left.evidence.items():
            np.testing.assert_array_equal(values, right.evidence[name])

from __future__ import annotations

import ast
import copy
from functools import partial
from importlib import resources
import os
from pathlib import Path
import random

import numpy as np
import pytest

from pose_verification.datasets.inference_view import load_inference_view
from pose_verification.datasets.robi_inventory import parse_listed_view_ids
from pose_verification.evaluation.isolated_features import reconstruct_view_features
from pose_verification.evaluation import renderer_parity
from pose_verification.evaluation.renderer_parity import (
    COMPARISON_CODE,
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


def _view(view: int, count: int | None, *, scene=SCENE) -> dict[str, object]:
    return {
        "view_key": f"{scene[0]}|{scene[1]}|Ensenso|PPF|{view}",
        "view_status": "excluded" if count is None else "admitted",
        "n_proposals": count,
    }


def _rows(view: dict[str, object], invalid=()) -> list[dict[str, object]]:
    return [
        {
            "candidate_key": f"{view['view_key']}|{index}",
            "view_key": view["view_key"],
            "candidate_index0": index,
            "valid_transform": index not in invalid,
            "transform_reasons": ["orthogonality"] if index in invalid else [],
        }
        for index in range(view["n_proposals"] or 0)
    ]


def _select(*views, planned=(SCENE,)) -> dict[str, object]:
    rows = [row for view in views for row in _rows(view)]
    return select_parity_sample(views, rows, planned_scenes=planned)


def _suffixes(selection) -> list[str]:
    return ["|".join(key.split("|")[4:]) for key in selection["candidate_keys"]]


@pytest.mark.parametrize(
    "n, positions",
    [(0, []), (1, [0]), (2, [0, 1]), (3, [0, 1, 2]), (4, [0, 1, 3]), (5, [0, 2, 4]), (8, [0, 3, 7])],
)
def test_first_lower_middle_and_last_positions_are_kept_once(n, positions) -> None:
    selection = _select(_view(3, n))
    assert selection["scenes"][0]["positions"] == positions
    assert _suffixes(selection) == [f"3|{i}" for i in positions]


def test_selection_follows_the_listed_view_order_and_not_the_numeric_one(tmp_path) -> None:
    listing = tmp_path / "list.txt"
    listing.write_text("view_12\nview_3\nview_10\n", encoding="utf-8")
    listed = parse_listed_view_ids(listing)
    assert listed == [12, 3, 10]
    selection = _select(*(_view(view, 2) for view in listed))
    numeric = _select(*(_view(view, 2) for view in sorted(listed)))
    assert _suffixes(selection) == ["12|0", "3|0", "10|1"]
    assert _suffixes(numeric) == ["3|0", "10|0", "12|1"]
    assert selection["valid_inventory_sha256"] != numeric["valid_inventory_sha256"]


def test_proposal_rows_may_arrive_in_any_order() -> None:
    views = [_view(2, 11), _view(10, 11)]
    rows = [row for view in views for row in _rows(view)]
    shuffled = list(rows)
    random.Random(5).shuffle(shuffled)
    expected = select_parity_sample(views, rows, planned_scenes=[SCENE])
    assert _suffixes(expected) == ["2|0", "2|10", "10|10"]
    assert select_parity_sample(views, shuffled, planned_scenes=[SCENE]) == expected


def test_invalid_proposals_and_excluded_views_are_not_selected() -> None:
    views = [_view(0, None), _view(1, 2), _view(2, 1)]
    rows = [*_rows(views[1], invalid={0}), *_rows(views[2])]
    selection = select_parity_sample(views, rows, planned_scenes=[SCENE])
    assert _suffixes(selection) == ["1|1", "2|0"]
    assert selection["scenes"][0]["n_valid"] == 2


def test_missing_scene_is_an_error_and_a_read_empty_scene_is_recorded() -> None:
    planned = [("gear", 1), ("gear", 2)]
    with pytest.raises(ValueError, match=r"missing from the inventory: gear\|2"):
        _select(_view(1, 1), planned=planned)
    with pytest.raises(ValueError, match=r"no admitted view: gear\|2"):
        _select(_view(1, 1), _view(1, None, scene=("gear", 2)), planned=planned)
    selection = _select(_view(1, 1), _view(1, 0, scene=("gear", 2)), planned=planned)
    assert selection["empty_scenes"] == ["gear|2"]
    assert selection["scenes"][1]["n_admitted_views"] == 1


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda views, rows: rows.pop(), "recorded count"),
        (lambda views, rows: rows.append(rows[0]), "duplicate proposal key"),
        (lambda views, rows: views.append(views[0]), "duplicate view key"),
        (lambda views, rows: views[0].update(n_proposals=4), "recorded count"),
        (lambda views, rows: views[0].update(n_proposals=None), "needs a proposal count"),
        (lambda views, rows: views[0].update(view_status="unreadable"), "unresolved view status"),
        (lambda views, rows: views[0].update(n_labels=1), "validity fields only"),
        (lambda views, rows: rows[0].update(support=0.4), "validity fields only"),
        (lambda views, rows: rows[0].update(label_10pct=True), "validity fields only"),
        (lambda views, rows: rows[0].update(valid_transform="True"), "must be boolean"),
        (lambda views, rows: rows[0].update(candidate_index0=5), "inconsistent proposal key"),
        (lambda views, rows: rows.extend(_rows(_view(9, 1))), "not on a listed admitted view"),
        (lambda views, rows: views.append(_view(1, 0, scene=("gear", 2))), "unplanned scene"),
    ],
)
def test_incomplete_or_unexpected_inventory_is_rejected(change, message) -> None:
    views = [_view(3, 3)]
    rows = _rows(views[0])
    change(views, rows)
    with pytest.raises(ValueError, match=message):
        select_parity_sample(views, rows, planned_scenes=[SCENE])


def test_plan_covers_every_target_scene_once() -> None:
    planned = planned_target_scenes(packaged_specification())
    assert len(planned) == 45
    assert list(dict.fromkeys(category for category, _ in planned)) == list(TRANSFER_TARGETS)
    selection = _select(*(_view(1, 9, scene=scene) for scene in planned), planned=planned)
    assert len(selection["candidate_keys"]) == 135
    with pytest.raises(ValueError, match="contain duplicates"):
        select_parity_sample([], [], planned_scenes=[SCENE, SCENE])


def test_category_without_a_checkable_proposal_blocks() -> None:
    planned = [("gear", 1), ("eye_bolt", 1)]
    selection = _select(_view(1, 1), _view(1, 0, scene=("eye_bolt", 1)), planned=planned)
    assert selection["blocked_categories"] == ["eye_bolt"]
    result = summarize_parity(selection, _comparisons(selection))
    assert result["problems"] == ["a planned category has no checkable proposal"]
    assert not summarize_parity(_select(_view(1, 0)), [])["passed"]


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


def test_layout_mismatch_is_reported_before_any_downstream_step(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("incompatible arrays reached a downstream step")

    for name in ("compare_renders", "compare_downstream", "_same_crop"):
        monkeypatch.setattr(renderer_parity, name, refuse)
    measured, reference = _render()
    cropped = _altered(
        reference, depth_mm=reference.depth_mm[:-1], silhouette=reference.silhouette[:-1]
    )
    narrow = _altered(reference, depth_mm=reference.depth_mm.astype(np.float32))
    for candidate, check, values in (
        (cropped, "shape", ([32, 32], [31, 32])),
        (narrow, "dtype", ("float64", "float32")),
    ):
        result = compare_proposal(
            "k", measured=measured, reference=reference, candidate=candidate
        )
        first = result["first_divergence"]
        assert not result["matched"] and first["check"] == check
        assert (first["reference"]["depth"], first["candidate"]["depth"]) == values


def test_comparison_that_skipped_a_check_cannot_pass() -> None:
    selection = _select(_view(1, 1))
    comparisons = _comparisons(selection)
    del comparisons[0]["checks"]["signed tensor"]
    result = summarize_parity(selection, comparisons)
    assert not result["passed"] and result["n_matched"] == 0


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
    selection = _select(_view(1, 5))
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


def test_comparison_code_covers_every_module_that_supplies_or_compares_a_value() -> None:
    """A parity pass is reused only with this code, so an import must not escape the list."""

    package = resources.files("pose_verification")
    guards = {
        "evaluation/feature_store.py",
        "evaluation/run_guard.py",
        "rendering/qualification.py",
    }
    imported = set()
    for name in ("evaluation/renderer_parity.py", "evaluation/renderer_rehearsal.py"):
        for node in ast.walk(ast.parse(package.joinpath(name).read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("pose_verification."):
                imported.add(node.module.removeprefix("pose_verification.").replace(".", "/") + ".py")
    assert imported - guards <= set(COMPARISON_CODE)

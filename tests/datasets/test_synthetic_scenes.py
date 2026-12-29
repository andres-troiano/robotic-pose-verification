from __future__ import annotations

import json

import pytest

from pose_verification.datasets.inference_view import (
    camera_is_admitted,
    listed_feature_inventory,
    load_view_inference,
)
from pose_verification.datasets.robi_inventory import listed_development_inventory
from pose_verification.datasets.synthetic_scenes import (
    INVENTORY_FILE,
    SyntheticInputError,
    synthetic_census,
    synthetic_hashes,
    verify_synthetic_tree,
    write_synthetic_tree,
)


@pytest.fixture
def root(tmp_path):
    write_synthetic_tree(tmp_path / "root")
    return tmp_path / "root"


def test_written_tree_is_accepted_and_never_overwritten(root) -> None:
    verify_synthetic_tree(root)
    with pytest.raises(SyntheticInputError, match="refusing to overwrite"):
        write_synthetic_tree(root)


def test_every_changed_or_missing_file_is_refused(root) -> None:
    for name in synthetic_hashes():
        path = root / name
        payload = path.read_bytes()
        path.write_bytes(payload + b" ")
        with pytest.raises(SyntheticInputError, match="not the generated synthetic tree"):
            verify_synthetic_tree(root)
        path.unlink()
        with pytest.raises(SyntheticInputError):
            verify_synthetic_tree(root)
        path.write_bytes(payload)
    verify_synthetic_tree(root)


def test_relabeled_inventory_does_not_make_a_tree_synthetic(tmp_path) -> None:
    root = tmp_path / "real"
    root.mkdir()
    keys = [f"zigzag|1|Ensenso|PPF|{view}" for view in (1, 2)]
    (root / INVENTORY_FILE).write_text(json.dumps({"ordered_view_keys": keys}), encoding="utf-8")
    with pytest.raises(SyntheticInputError, match=INVENTORY_FILE):
        verify_synthetic_tree(root)


def test_listed_order_is_kept_and_differs_from_numeric_order(root) -> None:
    inventory = listed_feature_inventory(root, scope="synthetic")
    assert inventory == listed_development_inventory(root)
    first = [view.view for view in inventory if (view.category, view.scene) == ("tube_fitting", 1)]
    assert first == [12, 3, 10] != sorted(first)


def test_declared_census_matches_the_files(root) -> None:
    scenes = [
        load_view_inference(root, view, view_listed=True)
        for view in listed_feature_inventory(root, scope="synthetic")
    ]
    kept = [scene for scene in scenes if camera_is_admitted(scene)]
    proposals = [item for scene in kept for item in scene.predictions_world]
    census = synthetic_census()
    assert census["listed_views"] == len(scenes) and census["admitted_views"] == len(kept)
    assert census["excluded_views"] == 1 and census["empty_lists"] == 3
    assert census["source_entries"] == sum(len(scene.predictions_world) for scene in scenes)
    assert census["valid_keys"] == sum(item.check.valid for item in proposals)
    assert census["invalid_admitted"] == sum(not item.check.valid for item in proposals) > 0

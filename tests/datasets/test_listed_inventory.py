from pathlib import Path

import pytest

from pose_verification.datasets.robi_inventory import (
    parse_listed_view_ids,
    smoke_additional_views,
    listed_development_inventory,
    ViewSpec,
)


def test_parse_listed_view_ids_preserves_source_order(tmp_path: Path) -> None:
    path = tmp_path / "list.txt"
    path.write_text("view_0\nview_2\nview_10\n", encoding="utf-8")
    assert parse_listed_view_ids(path) == [0, 2, 10]


def test_parse_listed_view_ids_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "list.txt"
    path.write_text("view_1\nview_1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        parse_listed_view_ids(path)


def test_listed_inventory_reads_scene_lists_not_predictions(tmp_path: Path) -> None:
    for category, folder in (("tube_fitting", "Tube_fitting"), ("zigzag", "Zigzag")):
        for scene in range(1, 10):
            path = tmp_path / folder / f"Scene_{scene}" / "Ensenso" / "list.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("view_0\nview_10\nview_12\n", encoding="utf-8")
    inventory = listed_development_inventory(tmp_path)
    assert len(inventory) == 54
    assert inventory[0].view_key == "tube_fitting|1|Ensenso|PPF|0"
    assert all(view.view in {0, 10, 12} for view in inventory)


def test_smoke_additional_views_cycle_low_middle_high() -> None:
    inventory = []
    for category in ("tube_fitting", "zigzag"):
        for scene in range(1, 10):
            for view in (0, 4, 8, 10, 12):
                inventory.append(ViewSpec(category, scene, "Ensenso", "PPF", view))
    selected = smoke_additional_views(inventory)
    assert [view.view for view in selected[:3]] == [0, 8, 12]
    assert selected[0].view_key == "tube_fitting|1|Ensenso|PPF|0"
    assert len(selected) == 18
    assert all(view.view != 10 for view in selected)

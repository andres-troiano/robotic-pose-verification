from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    development_view_inventory,
)


def test_development_inventory_has_unique_multi_scene_keys() -> None:
    inventory = development_view_inventory()
    keys = [view.view_key for view in inventory]
    assert len(inventory) == 18
    assert len(set(keys)) == 18
    assert keys[0] == "tube_fitting|1|Ensenso|PPF|10"
    assert keys[9] == "zigzag|1|Ensenso|PPF|10"
    assert {view.scene for view in inventory} == set(range(1, 10))


def test_category_specific_symmetry_and_diameter() -> None:
    assert CATEGORIES["tube_fitting"].symmetry == "sixfold_local_y"
    assert CATEGORIES["tube_fitting"].diameter_mm == 24.5
    assert CATEGORIES["zigzag"].symmetry == "identity"
    assert CATEGORIES["zigzag"].diameter_mm == 76.2

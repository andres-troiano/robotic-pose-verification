"""ROBI category layout for development and reserved transfer inputs."""

from __future__ import annotations

from pathlib import Path

from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    PILOT_GENERATOR,
    PILOT_SCENES,
    PILOT_SENSOR,
    CategorySpec,
    ViewPaths,
    ViewSpec,
    parse_listed_view_ids,
)

TRANSFER_LAYOUTS = {
    "chrome_screw": CategorySpec(
        key="chrome_screw",
        folder="Chrome_screw",
        cad_name="Chrome_screw.stl",
        diameter_mm=29.1,
        symmetry="axial_shaft_local_z",
    ),
    "din_connector": CategorySpec(
        key="din_connector",
        folder="DIN_connector",
        cad_name="DIN_connector.stl",
        diameter_mm=32.5,
        symmetry="identity",
    ),
    "d_sub_connector": CategorySpec(
        key="d_sub_connector",
        folder="DSub_connector",
        cad_name="DSub_connector.stl",
        diameter_mm=30.2,
        symmetry="identity",
    ),
    "eye_bolt": CategorySpec(
        key="eye_bolt",
        folder="Eye_bolt",
        cad_name="Eye_bolt.stl",
        diameter_mm=47.2,
        symmetry="twofold_local_y",
    ),
    "gear": CategorySpec(
        key="gear",
        folder="Gear",
        cad_name="Gear.stl",
        diameter_mm=36.8,
        symmetry="identity",
    ),
}

ROBI_LAYOUTS = {**CATEGORIES, **TRANSFER_LAYOUTS}

# Ensenso PPF members keep the scene-folder spelling except DIN connector,
# which the official Baseline_results archive stores as DIN_Connector.
BASELINE_FOLDERS = {
    **{key: spec.folder for key, spec in ROBI_LAYOUTS.items()},
    "din_connector": "DIN_Connector",
}


def category_layout(category: str) -> CategorySpec:
    if category not in ROBI_LAYOUTS:
        raise ValueError(f"unsupported category: {category}")
    return ROBI_LAYOUTS[category]


def baseline_folder(category: str) -> str:
    """Return the Ensenso PPF folder name used inside Baseline_results."""

    category_layout(category)
    return BASELINE_FOLDERS[category]


def listed_layout_inventory(root: Path, categories: list[str] | tuple[str, ...]) -> list[ViewSpec]:
    """Enumerate listed views for the named categories from local scene lists."""

    views: list[ViewSpec] = []
    for category in categories:
        spec = category_layout(category)
        for scene in PILOT_SCENES:
            list_path = root / spec.folder / f"Scene_{scene}" / PILOT_SENSOR / "list.txt"
            for view_id in parse_listed_view_ids(list_path):
                views.append(
                    ViewSpec(
                        category=category,
                        scene=scene,
                        sensor=PILOT_SENSOR,
                        generator=PILOT_GENERATOR,
                        view=view_id,
                    )
                )
    keys = [view.view_key for view in views]
    if len(keys) != len(set(keys)):
        raise ValueError("listed inventory contains duplicate view keys")
    return views


def layout_view_paths(root: Path, view: ViewSpec) -> ViewPaths:
    spec = category_layout(view.category)
    scene_root = root / spec.folder / f"Scene_{view.scene}"
    return ViewPaths(
        cad=root / "cad" / spec.cad_name,
        depth=scene_root / view.sensor / "Depth" / f"DEPTH_view_{view.view}.png",
        depth_meta=scene_root / view.sensor / "Depth" / f"DEPTH_view_{view.view}.json",
        camera=root / "toolkit" / "cam" / "Ensenso_DEPTH.yml",
        annotations=scene_root / "GT_world2obj.json",
        predictions=(
            root
            / "baseline"
            / view.sensor
            / spec.folder
            / view.generator
            / f"Scene{view.scene}"
            / f"view_{view.view}.json"
        ),
        view_list=scene_root / view.sensor / "list.txt",
    )

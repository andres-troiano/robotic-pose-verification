"""Explicit ROBI view inventory and local path layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PILOT_SENSOR = "Ensenso"
PILOT_GENERATOR = "PPF"
PILOT_VIEW = 10
PILOT_SCENES = tuple(range(1, 10))


@dataclass(frozen=True)
class CategorySpec:
    key: str
    folder: str
    cad_name: str
    diameter_mm: float
    symmetry: str


CATEGORIES = {
    "tube_fitting": CategorySpec(
        key="tube_fitting",
        folder="Tube_fitting",
        cad_name="Tube_fitting.stl",
        diameter_mm=24.5,
        symmetry="sixfold_local_y",
    ),
    "zigzag": CategorySpec(
        key="zigzag",
        folder="Zigzag",
        cad_name="Zigzag.stl",
        diameter_mm=76.2,
        symmetry="identity",
    ),
}


@dataclass(frozen=True)
class ViewSpec:
    category: str
    scene: int
    sensor: str
    generator: str
    view: int

    @property
    def view_key(self) -> str:
        return "|".join(
            (
                self.category,
                str(self.scene),
                self.sensor,
                self.generator,
                str(self.view),
            )
        )

    @property
    def spec(self) -> CategorySpec:
        return CATEGORIES[self.category]


@dataclass(frozen=True)
class ViewPaths:
    cad: Path
    depth: Path
    depth_meta: Path
    camera: Path
    annotations: Path
    predictions: Path
    view_list: Path


def development_view_inventory() -> list[ViewSpec]:
    """Return the 18 development observations, independent of any fixture."""

    views: list[ViewSpec] = []
    for category in ("tube_fitting", "zigzag"):
        for scene in PILOT_SCENES:
            views.append(
                ViewSpec(
                    category=category,
                    scene=scene,
                    sensor=PILOT_SENSOR,
                    generator=PILOT_GENERATOR,
                    view=PILOT_VIEW,
                )
            )
    return views


def view_paths(root: Path, view: ViewSpec) -> ViewPaths:
    spec = view.spec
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


def scene_archive_members(view: ViewSpec) -> dict[str, str]:
    spec = view.spec
    prefix = f"{spec.folder}/Scene_{view.scene}"
    return {
        "annotations": f"{prefix}/GT_world2obj.json",
        "view_list": f"{prefix}/{view.sensor}/list.txt",
        "depth": f"{prefix}/{view.sensor}/Depth/DEPTH_view_{view.view}.png",
        "depth_meta": f"{prefix}/{view.sensor}/Depth/DEPTH_view_{view.view}.json",
        "predictions": (
            f"Baseline_results/{view.sensor}/{spec.folder}/{view.generator}/"
            f"Scene{view.scene}/view_{view.view}.json"
        ),
    }

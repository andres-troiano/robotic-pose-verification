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


def parse_view_key(view_key: str) -> ViewSpec:
    """Parse a complete development view key."""

    parts = view_key.split("|")
    if len(parts) != 5:
        raise ValueError(f"view key must have five fields: {view_key}")
    category, scene, sensor, generator, view = parts
    if category not in CATEGORIES:
        raise ValueError(f"unsupported category in view key: {view_key}")
    if not scene.isdigit() or not view.isdigit():
        raise ValueError(f"scene and view must be integers: {view_key}")
    return ViewSpec(
        category=category,
        scene=int(scene),
        sensor=sensor,
        generator=generator,
        view=int(view),
    )


def parse_listed_view_ids(path: Path) -> list[int]:
    """Read source view identifiers from a scene list, independent of predictions."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable view list: {path}") from exc
    view_ids: list[int] = []
    seen: set[int] = set()
    for raw in lines:
        label = raw.strip()
        if not label:
            continue
        if not label.startswith("view_"):
            raise ValueError(f"unrecognized view label {label!r} in {path}")
        suffix = label.split("_", 1)[1]
        if not suffix.isdigit():
            raise ValueError(f"unrecognized view label {label!r} in {path}")
        view_id = int(suffix)
        if view_id in seen:
            raise ValueError(f"duplicate view {view_id} in {path}")
        seen.add(view_id)
        view_ids.append(view_id)
    if not view_ids:
        raise ValueError(f"view list is empty: {path}")
    return view_ids


def listed_development_inventory(root: Path) -> list[ViewSpec]:
    """Enumerate all listed development views from local scene lists."""

    views: list[ViewSpec] = []
    for category in ("tube_fitting", "zigzag"):
        spec = CATEGORIES[category]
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
        raise ValueError("listed development inventory contains duplicate view keys")
    return views


def smoke_additional_views(inventory: list[ViewSpec]) -> list[ViewSpec]:
    """Select one non-10 view per scene by cycling low, middle and high positions."""

    selected: list[ViewSpec] = []
    positions = ("low", "middle", "high")
    grouped: dict[tuple[str, int], list[ViewSpec]] = {}
    for view in inventory:
        grouped.setdefault((view.category, view.scene), []).append(view)
    scene_order = [
        (category, scene)
        for category in ("tube_fitting", "zigzag")
        for scene in PILOT_SCENES
    ]
    for index, key in enumerate(scene_order):
        scene_views = grouped.get(key, [])
        candidates = sorted(
            (view for view in scene_views if view.view != PILOT_VIEW),
            key=lambda item: item.view,
        )
        if not candidates:
            raise ValueError(f"no additional listed view for {key}")
        position = positions[index % 3]
        if position == "low":
            chosen = candidates[0]
        elif position == "high":
            chosen = candidates[-1]
        else:
            chosen = candidates[len(candidates) // 2]
        selected.append(chosen)
    return selected


def shard_dir(output_dir: Path, view: ViewSpec) -> Path:
    return output_dir / view.category / f"scene_{view.scene}" / f"view_{view.view}"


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

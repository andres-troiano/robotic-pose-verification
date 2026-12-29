"""Inference-time ROBI inputs without annotations, visibility or labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pose_verification.datasets.robi_inventory import (
    CATEGORIES,
    ViewPaths,
    ViewSpec,
    listed_development_inventory,
    parse_listed_view_ids,
    view_paths,
)
from pose_verification.datasets.robi_scene import (
    LoadedPose,
    load_camera_pose_only,
    load_pose_table,
    pose_names_follow_numeric_order,
)
from pose_verification.geometry.camera import CameraIntrinsics, DepthMap, load_camera_yaml, load_depth_png
from pose_verification.geometry.mesh import TriangleMesh, load_stl_mm
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    PPF_POLICY_ORIENTED,
    TransformCheck,
    check_camera_transform,
    check_ppf_transform,
)

DEVELOPMENT_CATEGORIES = ("tube_fitting", "zigzag")
RESERVED_CATEGORIES = (
    "chrome_screw",
    "din_connector",
    "d_sub_connector",
    "eye_bolt",
    "gear",
)
ALLOWED_SCOPES = ("development", "synthetic")
INFERENCE_INPUT_NAMES = (
    "cad",
    "depth",
    "depth_meta",
    "camera",
    "predictions",
    "view_list",
)
FORBIDDEN_FEATURE_INPUTS = ("annotations", "visibility", "labels", "references")


class ScopeError(ValueError):
    """Raised when a reconstruction request is outside the allowed scope."""


def require_development_scope(scope: str) -> str:
    """Accept only explicit development or synthetic scope."""

    if scope == "transfer":
        raise ScopeError("transfer scope is rejected before scene access")
    if scope not in ALLOWED_SCOPES:
        raise ScopeError(f"unsupported reconstruction scope: {scope}")
    return scope


def require_development_category(category: str) -> str:
    if category in RESERVED_CATEGORIES:
        raise ScopeError(f"reserved category is outside this reconstruction: {category}")
    if category not in DEVELOPMENT_CATEGORIES:
        raise ScopeError(f"unsupported development category: {category}")
    return category


def listed_feature_inventory(root: Path, *, scope: str) -> list[ViewSpec]:
    """Enumerate listed development views after the scope check."""

    require_development_scope(scope)
    if scope == "synthetic":
        return listed_synthetic_inventory(root)
    if scope != "development":
        raise ScopeError("listed ROBI inventory requires development scope")
    inventory = listed_development_inventory(root)
    for view in inventory:
        require_development_category(view.category)
    return inventory


def listed_synthetic_inventory(root: Path) -> list[ViewSpec]:
    """Load an explicit synthetic inventory used only by offline fixtures."""

    from pose_verification.datasets.robi_inventory import parse_view_key
    import json

    path = Path(root) / "synthetic_inventory.json"
    if not path.is_file():
        raise ScopeError(f"synthetic inventory is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    keys = payload.get("ordered_view_keys")
    if not isinstance(keys, list) or not keys:
        raise ScopeError("synthetic inventory must list ordered_view_keys")
    inventory = [parse_view_key(str(key)) for key in keys]
    for view in inventory:
        require_development_category(view.category)
    if len({view.view_key for view in inventory}) != len(inventory):
        raise ScopeError("synthetic inventory contains duplicate view keys")
    return inventory


def inference_paths(root: Path, view: ViewSpec) -> dict[str, Path]:
    require_development_category(view.category)
    paths = view_paths(root, view)
    return {name: getattr(paths, name) for name in INFERENCE_INPUT_NAMES}


def annotation_path(root: Path, view: ViewSpec) -> Path:
    """Return the annotation path for the separate label step."""

    require_development_category(view.category)
    return view_paths(root, view).annotations


@dataclass(frozen=True)
class InferenceView:
    category: str
    scene: int
    sensor: str
    generator: str
    view: int
    camera_pose_world: np.ndarray
    camera_check: TransformCheck
    depth: DepthMap
    intrinsics: CameraIntrinsics
    mesh: TriangleMesh
    predictions_world: list[LoadedPose]
    view_listed: bool
    ppf_policy: str
    camera_policy: str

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


def load_inference_view(
    *,
    cad_path: Path,
    depth_path: Path,
    depth_meta_path: Path,
    camera_path: Path,
    prediction_path: Path,
    view_list_path: Path,
    category: str,
    scene: int,
    sensor: str,
    generator: str,
    view: int,
    mesh: TriangleMesh | None = None,
    intrinsics: CameraIntrinsics | None = None,
    view_listed: bool | None = None,
    ppf_policy: str = PPF_POLICY_ORIENTED,
    camera_policy: str = CAMERA_POLICY_GRAM,
) -> InferenceView:
    """Load CAD, depth, camera pose and predictions. Do not open annotations."""

    require_development_category(category)
    loaded_intrinsics = load_camera_yaml(camera_path) if intrinsics is None else intrinsics
    if loaded_intrinsics.depth_unit_mm <= 0.0:
        raise ValueError(f"nonpositive depth unit in {camera_path}")
    camera_pose = load_camera_pose_only(depth_meta_path)
    listed = True if view_listed is None else view_listed
    if view_listed is None:
        listed = f"view_{view}" in {
            line.strip()
            for line in view_list_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    depth = load_depth_png(depth_path, loaded_intrinsics)
    if not np.isfinite(depth.depth_mm).all():
        raise ValueError(f"nonfinite depth values in {depth_path}")
    loaded_mesh = load_stl_mm(cad_path) if mesh is None else mesh
    predictions = load_pose_table(
        prediction_path,
        checker=lambda matrix: check_ppf_transform(matrix, ppf_policy),
    )
    if not pose_names_follow_numeric_order(predictions) and predictions:
        raise ValueError("prediction identifiers are not in numeric order")
    return InferenceView(
        category=category,
        scene=scene,
        sensor=sensor,
        generator=generator,
        view=view,
        camera_pose_world=camera_pose,
        camera_check=check_camera_transform(camera_pose, camera_policy),
        depth=depth,
        intrinsics=loaded_intrinsics,
        mesh=loaded_mesh,
        predictions_world=predictions,
        view_listed=listed,
        ppf_policy=ppf_policy,
        camera_policy=camera_policy,
    )


def load_view_inference(
    root: Path,
    view: ViewSpec,
    *,
    mesh: TriangleMesh | None = None,
    intrinsics: CameraIntrinsics | None = None,
    view_listed: bool | None = None,
) -> InferenceView:
    require_development_category(view.category)
    paths = view_paths(root, view)
    return load_inference_view(
        cad_path=paths.cad,
        depth_path=paths.depth,
        depth_meta_path=paths.depth_meta,
        camera_path=paths.camera,
        prediction_path=paths.predictions,
        view_list_path=paths.view_list,
        category=view.category,
        scene=view.scene,
        sensor=view.sensor,
        generator=view.generator,
        view=view.view,
        mesh=mesh,
        intrinsics=intrinsics,
        view_listed=view_listed,
    )


def camera_is_admitted(view: InferenceView) -> bool:
    return bool(view.camera_check.valid)


def listed_ids_for_scene(root: Path, category: str, scene: int) -> list[int]:
    require_development_category(category)
    spec = CATEGORIES[category]
    list_path = root / spec.folder / f"Scene_{scene}" / "Ensenso" / "list.txt"
    return parse_listed_view_ids(list_path)


def feature_input_record(paths: ViewPaths) -> dict[str, Path]:
    return {name: getattr(paths, name) for name in INFERENCE_INPUT_NAMES}

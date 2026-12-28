"""Load original ROBI scene, CAD, calibration and PPF inputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import numpy as np

from pose_verification.geometry.camera import CameraIntrinsics, DepthMap, load_camera_yaml, load_depth_png
from pose_verification.geometry.mesh import TriangleMesh, load_stl_mm
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_STRICT,
    PPF_POLICY_ORIENTED,
    TransformCheck,
    as_matrix,
    check_camera_transform,
    check_ppf_transform,
    check_rigid_transform,
)


PoseChecker = Callable[[np.ndarray], TransformCheck]


@dataclass(frozen=True)
class LoadedPose:
    index0: int
    name: str
    matrix: np.ndarray
    check: TransformCheck


@dataclass(frozen=True)
class SceneView:
    category: str
    scene: int
    sensor: str
    view: int
    camera_pose_world: np.ndarray
    camera_check: TransformCheck
    depth: DepthMap
    intrinsics: CameraIntrinsics
    mesh: TriangleMesh
    annotations_world: list[LoadedPose]
    predictions_world: list[LoadedPose]
    view_listed: bool
    ppf_policy: str
    camera_policy: str = CAMERA_POLICY_STRICT


def load_pose_table(
    path: Path,
    *,
    checker: PoseChecker = check_rigid_transform,
) -> list[LoadedPose]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable pose table: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"pose table must be a JSON object: {path}")
    poses: list[LoadedPose] = []
    for index, name in enumerate(payload):
        try:
            matrix = as_matrix(payload[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid transform shape for {name} in {path}") from exc
        poses.append(
            LoadedPose(
                index0=index,
                name=name,
                matrix=matrix,
                check=checker(matrix),
            )
        )
    return poses


def load_camera_pose_only(path: Path) -> np.ndarray:
    """Read the camera transform and ignore visibility records."""

    try:
        first = path.read_text(encoding="utf-8").splitlines()[0]
        payload = json.loads(first)
    except (OSError, UnicodeDecodeError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable camera metadata: {path}") from exc
    if "cam_pose" not in payload:
        raise ValueError(f"camera pose missing from {path}")
    try:
        return as_matrix(payload["cam_pose"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid camera pose shape in {path}") from exc


def load_scene_view(
    *,
    cad_path: Path,
    depth_path: Path,
    depth_meta_path: Path,
    camera_path: Path,
    annotation_path: Path,
    prediction_path: Path,
    view_list_path: Path | None,
    category: str,
    scene: int,
    sensor: str,
    view: int,
    ppf_policy: str = PPF_POLICY_ORIENTED,
    mesh: TriangleMesh | None = None,
    intrinsics: CameraIntrinsics | None = None,
    annotations_world: list[LoadedPose] | None = None,
    view_listed: bool | None = None,
    camera_policy: str = CAMERA_POLICY_STRICT,
) -> SceneView:
    loaded_intrinsics = load_camera_yaml(camera_path) if intrinsics is None else intrinsics
    if loaded_intrinsics.depth_unit_mm <= 0.0:
        raise ValueError(f"nonpositive depth unit in {camera_path}")
    camera_pose = load_camera_pose_only(depth_meta_path)
    listed = True if view_list_path is None else _view_is_listed(view_list_path, view)
    if view_listed is not None:
        listed = view_listed
    depth = load_depth_png(depth_path, loaded_intrinsics)
    if not np.isfinite(depth.depth_mm).all():
        raise ValueError(f"nonfinite depth values in {depth_path}")
    loaded_mesh = load_stl_mm(cad_path) if mesh is None else mesh
    loaded_annotations = (
        load_pose_table(annotation_path)
        if annotations_world is None
        else annotations_world
    )
    predictions = load_pose_table(
        prediction_path,
        checker=lambda matrix: check_ppf_transform(matrix, ppf_policy),
    )
    return SceneView(
        category=category,
        scene=scene,
        sensor=sensor,
        view=view,
        camera_pose_world=camera_pose,
        camera_check=check_camera_transform(camera_pose, camera_policy),
        depth=depth,
        intrinsics=loaded_intrinsics,
        mesh=loaded_mesh,
        annotations_world=loaded_annotations,
        predictions_world=predictions,
        view_listed=listed,
        ppf_policy=ppf_policy,
        camera_policy=camera_policy,
    )


def pose_names_follow_numeric_order(poses: list[LoadedPose]) -> bool:
    names = [pose.name for pose in poses]
    return names == sorted(names, key=_object_sort_key)


def view_list_labels(path: Path) -> set[str]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"unreadable view list: {path}") from exc
    return {line.strip() for line in text.splitlines() if line.strip()}


def _view_is_listed(path: Path, view: int) -> bool:
    return f"view_{view}" in view_list_labels(path)


def _object_sort_key(name: str) -> tuple[int, str]:
    if "_" in name:
        suffix = name.rsplit("_", 1)[-1]
        if suffix.isdigit():
            return int(suffix), name
    return 10**9, name

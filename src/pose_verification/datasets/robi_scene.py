"""Load original ROBI scene, CAD, calibration and PPF inputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from pose_verification.geometry.camera import CameraIntrinsics, DepthMap, load_camera_yaml, load_depth_png
from pose_verification.geometry.mesh import TriangleMesh, load_stl_mm
from pose_verification.geometry.transforms import TransformCheck, as_matrix, check_rigid_transform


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


def load_pose_table(path: Path) -> list[LoadedPose]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"pose table must be a JSON object: {path}")
    poses: list[LoadedPose] = []
    for index, name in enumerate(payload):
        matrix = as_matrix(payload[name])
        poses.append(
            LoadedPose(
                index0=index,
                name=name,
                matrix=matrix,
                check=check_rigid_transform(matrix),
            )
        )
    return poses


def load_camera_pose_only(path: Path) -> np.ndarray:
    """Read the camera transform and ignore visibility records."""

    first = path.read_text(encoding="utf-8").splitlines()[0]
    payload = json.loads(first)
    if "cam_pose" not in payload:
        raise ValueError(f"camera pose missing from {path}")
    return as_matrix(payload["cam_pose"])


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
) -> SceneView:
    intrinsics = load_camera_yaml(camera_path)
    camera_pose = load_camera_pose_only(depth_meta_path)
    listed = True
    if view_list_path is not None:
        labels = {
            line.strip()
            for line in view_list_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        listed = f"view_{view}" in labels
    return SceneView(
        category=category,
        scene=scene,
        sensor=sensor,
        view=view,
        camera_pose_world=camera_pose,
        camera_check=check_rigid_transform(camera_pose),
        depth=load_depth_png(depth_path, intrinsics),
        intrinsics=intrinsics,
        mesh=load_stl_mm(cad_path),
        annotations_world=load_pose_table(annotation_path),
        predictions_world=load_pose_table(prediction_path),
        view_listed=listed,
    )


def pose_names_follow_numeric_order(poses: list[LoadedPose]) -> bool:
    names = [pose.name for pose in poses]
    return names == sorted(names, key=_object_sort_key)


def _object_sort_key(name: str) -> tuple[int, str]:
    if "_" in name:
        suffix = name.rsplit("_", 1)[-1]
        if suffix.isdigit():
            return int(suffix), name
    return 10**9, name

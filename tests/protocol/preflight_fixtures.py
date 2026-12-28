"""Synthetic ROBI-like trees for structural preflight tests."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.robi_inventory import PILOT_SCENES
from pose_verification.datasets.robi_layout import ROBI_LAYOUTS
from pose_verification.geometry.camera import CameraIntrinsics
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import invert_rigid, object_to_camera
from pose_verification.rendering.depth import render_depth

INTRINSICS = CameraIntrinsics(
    fx=40.0,
    fy=40.0,
    cx=16.0,
    cy=16.0,
    width=32,
    height=32,
    depth_unit_mm=1.0,
)


def write_synthetic_root(
    root: Path,
    categories: tuple[str, ...],
    *,
    views: tuple[int, ...] = (1,),
    empty_views: tuple[tuple[str, int, int], ...] = (),
    invalid_camera_views: tuple[tuple[str, int, int], ...] = (),
    invalid_prediction_views: tuple[tuple[str, int, int], ...] = (),
    inverted_annotation_scenes: tuple[tuple[str, int], ...] = (),
    visibility_value: float = 0.5,
    omit_visibility: bool = False,
    shared_annotation: tuple[tuple[str, int], tuple[str, int]] | None = None,
    duplicate_prediction: bool = False,
) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    camera = root / "toolkit" / "cam" / "Ensenso_DEPTH.yml"
    camera.parent.mkdir(parents=True, exist_ok=True)
    camera.write_text(
        "\n".join(
            [
                f"fx: {INTRINSICS.fx}",
                f"fy: {INTRINSICS.fy}",
                f"cx: {INTRINSICS.cx}",
                f"cy: {INTRINSICS.cy}",
                f"width: {INTRINSICS.width}",
                f"height: {INTRINSICS.height}",
                f"depth_unit: {INTRINSICS.depth_unit_mm}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cad_hashes = {}
    mesh = _box_mesh()
    shared_payload = None
    if shared_annotation is not None:
        shared_pose = _scene_pose(shared_annotation[0][0], shared_annotation[0][1])
        shared_payload = json.dumps({"Object_1": shared_pose.reshape(-1).tolist()})

    for category_index, category in enumerate(categories):
        spec = ROBI_LAYOUTS[category]
        cad = root / "cad" / spec.cad_name
        cad.parent.mkdir(parents=True, exist_ok=True)
        _write_stl(cad, mesh)
        cad_hashes[category] = {
            "member": f"_CAD_models/{spec.cad_name}",
            "sha256": sha256_file(cad),
        }
        for scene in PILOT_SCENES:
            pose = _scene_pose(category, scene, category_index)
            rendered = render_depth(mesh, object_to_camera(np.eye(4), pose), INTRINSICS)
            depth = np.zeros((INTRINSICS.height, INTRINSICS.width), dtype=np.uint16)
            depth[rendered.silhouette] = np.clip(
                np.rint(rendered.depth_mm[rendered.silhouette] / INTRINSICS.depth_unit_mm),
                1,
                65535,
            ).astype(np.uint16)
            scene_root = root / spec.folder / f"Scene_{scene}"
            annotation = (
                invert_rigid(pose) if (category, scene) in inverted_annotation_scenes else pose
            )
            annotation_payload = {"Object_1": annotation.reshape(-1).tolist()}
            if shared_annotation is not None and (category, scene) in shared_annotation:
                scene_root.mkdir(parents=True, exist_ok=True)
                (scene_root / "GT_world2obj.json").write_text(shared_payload, encoding="utf-8")
            else:
                scene_root.mkdir(parents=True, exist_ok=True)
                (scene_root / "GT_world2obj.json").write_text(
                    json.dumps(annotation_payload), encoding="utf-8"
                )
            sensor_root = scene_root / "Ensenso"
            sensor_root.mkdir(parents=True, exist_ok=True)
            (sensor_root / "list.txt").write_text(
                "".join(f"view_{view}\n" for view in views),
                encoding="utf-8",
            )
            depth_dir = sensor_root / "Depth"
            depth_dir.mkdir(parents=True, exist_ok=True)
            prediction_dir = (
                root / "baseline" / "Ensenso" / spec.folder / "PPF" / f"Scene{scene}"
            )
            prediction_dir.mkdir(parents=True, exist_ok=True)
            for view in views:
                Image.fromarray(depth).save(depth_dir / f"DEPTH_view_{view}.png")
                camera_pose = np.eye(4)
                if (category, scene, view) in invalid_camera_views:
                    camera_pose = camera_pose.copy()
                    camera_pose[0, 0] = 1.1
                lines = [json.dumps({"cam_pose": camera_pose.reshape(-1).tolist()})]
                if not omit_visibility:
                    lines.append(json.dumps({"object_1_visibility": visibility_value}))
                (depth_dir / f"DEPTH_view_{view}.json").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8"
                )
                prediction_path = prediction_dir / f"view_{view}.json"
                if (category, scene, view) in empty_views:
                    prediction_path.write_text("{}", encoding="utf-8")
                else:
                    payload = {"Object_1": pose.reshape(-1).tolist()}
                    if duplicate_prediction:
                        payload["Object_2"] = pose.reshape(-1).tolist()
                    if (category, scene, view) in invalid_prediction_views:
                        bad = pose.copy()
                        bad[3] = (0.0, 0.0, 0.0, 2.0)
                        payload = {"Object_1": bad.reshape(-1).tolist()}
                    prediction_path.write_text(json.dumps(payload), encoding="utf-8")
    return cad_hashes


def _pose() -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[2, 3] = 40.0
    return matrix


def _scene_pose(category: str, scene: int, category_index: int = 0) -> np.ndarray:
    matrix = _pose()
    matrix[0, 3] = float(scene)
    matrix[1, 3] = float(category_index + 1)
    if category:
        matrix[0, 3] += 0.1 * (sum(ord(char) for char in category) % 7)
    return matrix


def _box_mesh() -> TriangleMesh:
    vertices = np.array(
        [
            [-4.0, -4.0, -4.0],
            [4.0, -4.0, -4.0],
            [4.0, 4.0, -4.0],
            [-4.0, 4.0, -4.0],
            [-4.0, -4.0, 4.0],
            [4.0, -4.0, 4.0],
            [4.0, 4.0, 4.0],
            [-4.0, 4.0, 4.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ],
        dtype=np.int32,
    )
    return TriangleMesh(vertices_mm=vertices, faces=faces)


def _write_stl(path: Path, mesh: TriangleMesh) -> None:
    triangles = mesh.vertices_mm[mesh.faces]
    payload = bytearray(80)
    payload.extend(struct.pack("<I", len(triangles)))
    for triangle in triangles:
        payload.extend(struct.pack("<3f", 0.0, 0.0, 0.0))
        for vertex in triangle:
            payload.extend(struct.pack("<3f", *vertex.astype(np.float32)))
        payload.extend(struct.pack("<H", 0))
    path.write_bytes(payload)

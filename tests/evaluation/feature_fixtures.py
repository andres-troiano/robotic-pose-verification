"""Synthetic scenes for isolated feature reconstruction tests."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import category_plan
from pose_verification.datasets.fixture_root import FIXTURE_RECORD, record_fixture_root
from pose_verification.geometry.camera import CameraIntrinsics
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import object_to_camera
from pose_verification.evaluation import renderer_dispatch
from pose_verification.protocol.specification import fingerprint, packaged_specification
from pose_verification.rendering import qualification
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


_RECORDERS: list[list[str]] = []
_HOOK_INSTALLED = False


def _record_open(event: str, arguments: tuple) -> None:
    if event == "open" and _RECORDERS and isinstance(arguments[0], (str, bytes, os.PathLike)):
        for paths in _RECORDERS:
            paths.append(os.fsdecode(arguments[0]))


@contextmanager
def recorded_opens():
    """Collect every path this process tries to open, including attempts that fail."""

    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        sys.addaudithook(_record_open)
        _HOOK_INSTALLED = True
    paths: list[str] = []
    _RECORDERS.append(paths)
    try:
        yield paths
    finally:
        _RECORDERS.remove(paths)


def locked_identity_record(**_paths) -> dict[str, object]:
    """Stand in for the check of unpublished design and lock files, which a clean clone lacks."""

    return {
        "design_sha256": "d" * 64,
        "specification_fingerprint": fingerprint(packaged_specification()),
        "lock_sha256": "e" * 64,
        "depth_sha256": qualification.DEPTH_SHA256,
        "locked_sources_match": True,
        "unlisted_sources": [],
    }


def write_scene(
    root: Path,
    *,
    predictions: dict | None = None,
    annotations: dict | None = None,
    visibility_line: str | None = None,
    missing_depth: bool = False,
    off_image: bool = False,
) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    mesh = box_mesh()
    cad = root / "mesh.stl"
    write_stl(cad, mesh)
    camera = root / "camera.yml"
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
    pose = object_pose(z_mm=40.0, x_mm=80.0 if off_image else 0.0)
    rendered = render_depth(mesh, object_to_camera(np.eye(4), pose), INTRINSICS)
    depth = np.zeros((INTRINSICS.height, INTRINSICS.width), dtype=np.uint16)
    if not missing_depth:
        depth[rendered.silhouette] = np.clip(
            np.rint(rendered.depth_mm[rendered.silhouette] / INTRINSICS.depth_unit_mm),
            1,
            65535,
        ).astype(np.uint16)
    depth_path = root / "depth.png"
    Image.fromarray(depth).save(depth_path)
    depth_meta = root / "depth.json"
    lines = [json.dumps({"cam_pose": np.eye(4).reshape(-1).tolist()})]
    if visibility_line is not None:
        lines.append(visibility_line)
    depth_meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    annotation_path = root / "annotations.json"
    annotation_path.write_text(
        json.dumps(annotations or {"Object_1": pose.reshape(-1).tolist()}),
        encoding="utf-8",
    )
    prediction_path = root / "predictions.json"
    prediction_path.write_text(
        json.dumps(predictions or {"Object_1": pose.reshape(-1).tolist()}),
        encoding="utf-8",
    )
    view_list = root / "list.txt"
    view_list.write_text("view_10\n", encoding="utf-8")
    return {
        "cad": cad,
        "depth": depth_path,
        "depth_meta": depth_meta,
        "camera": camera,
        "annotations": annotation_path,
        "predictions": prediction_path,
        "view_list": view_list,
    }


def object_pose(*, x_mm: float = 0.0, z_mm: float = 40.0) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 3] = x_mm
    matrix[2, 3] = z_mm
    return matrix


def box_mesh() -> TriangleMesh:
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


def write_development_fixture(
    root: Path,
    views: list[dict[str, object]],
) -> list[str]:
    """Write a tiny ROBI-like tree that the isolated reconstruction CLI can read."""

    root.mkdir(parents=True, exist_ok=True)
    mesh = box_mesh()
    cad_dir = root / "cad"
    cad_dir.mkdir(exist_ok=True)
    write_stl(cad_dir / "Tube_fitting.stl", mesh)
    write_stl(cad_dir / "Zigzag.stl", mesh)
    camera_dir = root / "toolkit" / "cam"
    camera_dir.mkdir(parents=True, exist_ok=True)
    (camera_dir / "Ensenso_DEPTH.yml").write_text(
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
    folders = {"tube_fitting": "Tube_fitting", "zigzag": "Zigzag"}
    keys: list[str] = []
    lists: dict[tuple[str, int], list[int]] = {}
    for spec in views:
        category = str(spec["category"])
        scene = int(spec["scene"])
        view = int(spec["view"])
        folder = folders[category]
        scene_root = root / folder / f"Scene_{scene}"
        depth_dir = scene_root / "Ensenso" / "Depth"
        depth_dir.mkdir(parents=True, exist_ok=True)
        lists.setdefault((category, scene), []).append(view)
        key = f"{category}|{scene}|Ensenso|PPF|{view}"
        keys.append(key)
        pose = object_pose()
        rendered = render_depth(mesh, object_to_camera(np.eye(4), pose), INTRINSICS)
        depth = np.zeros((INTRINSICS.height, INTRINSICS.width), dtype=np.uint16)
        depth[rendered.silhouette] = np.clip(
            np.rint(rendered.depth_mm[rendered.silhouette] / INTRINSICS.depth_unit_mm),
            1,
            65535,
        ).astype(np.uint16)
        Image.fromarray(depth).save(depth_dir / f"DEPTH_view_{view}.png")
        camera_pose = np.eye(4)
        if spec.get("excluded"):
            camera_pose = np.eye(4)
            camera_pose[0, 0] = -1.0
        (depth_dir / f"DEPTH_view_{view}.json").write_text(
            json.dumps({"cam_pose": camera_pose.reshape(-1).tolist()}) + "\n",
            encoding="utf-8",
        )
        poses = [] if spec.get("empty") else spec.get("poses", [pose])
        predictions = {
            f"Object_{index}": np.asarray(item).reshape(-1).tolist()
            for index, item in enumerate(poses, start=1)
        }
        pred_dir = root / "baseline" / "Ensenso" / folder / "PPF" / f"Scene{scene}"
        pred_dir.mkdir(parents=True, exist_ok=True)
        (pred_dir / f"view_{view}.json").write_text(json.dumps(predictions), encoding="utf-8")
        (scene_root / "GT_world2obj.json").write_text(
            json.dumps({"Object_1": pose.reshape(-1).tolist()}),
            encoding="utf-8",
        )
    for (category, scene), view_ids in lists.items():
        list_path = root / folders[category] / f"Scene_{scene}" / "Ensenso" / "list.txt"
        list_path.write_text("".join(f"view_{view_id}\n" for view_id in view_ids), encoding="utf-8")
    (root / "synthetic_inventory.json").write_text(
        json.dumps({"ordered_view_keys": keys}, indent=2) + "\n",
        encoding="utf-8",
    )
    (root / FIXTURE_RECORD).unlink(missing_ok=True)
    record_fixture_root(root, category_plan("synthetic"))
    return keys


def every_scene_views() -> list[dict[str, object]]:
    """Two views in each development scene, with an exclusion, an empty list and an invalid pose."""

    improper = object_pose()
    improper[0, 0] = -1.0
    views: list[dict[str, object]] = [
        {"category": category, "scene": scene, "view": view}
        for category in ("tube_fitting", "zigzag")
        for scene in range(1, 10)
        for view in (10, 11)
    ]
    views[1]["excluded"] = True
    views[2]["poses"] = [object_pose(), object_pose(z_mm=46.0), object_pose(x_mm=3.0)]
    views[19]["empty"] = True
    views[20]["poses"] = [improper, object_pose(z_mm=34.0), object_pose()]
    return views


def write_stl(path: Path, mesh: TriangleMesh) -> None:
    triangles = mesh.vertices_mm[mesh.faces]
    payload = bytearray(80)
    payload.extend(struct.pack("<I", len(triangles)))
    for triangle in triangles:
        payload.extend(struct.pack("<3f", 0.0, 0.0, 0.0))
        for vertex in triangle:
            payload.extend(struct.pack("<3f", *vertex.astype(np.float32)))
        payload.extend(struct.pack("<H", 0))
    path.write_bytes(payload)


STAND_IN_HOST = {
    "system": "Darwin",
    "machine": "arm64",
    "translated": False,
    "chip": "Apple M4",
    "platform": "macOS-27.2.1-arm64-arm-64bit",
    "os_build": "synthetic",
    "python": "3.12.12",
    "numpy": "synthetic",
}


def install_stand_in_build(
    folder: Path, monkeypatch, *, attested_by: str | None = None
) -> dict[str, Path]:
    """Qualify an unloadable file on a pretended host, for checks that need no real binary."""

    library = folder / "library.bin"
    library.write_bytes(b"not a loadable library")
    qualified = copy.deepcopy(qualification.QUALIFICATION)
    qualified["library_sha256"] = sha256_file(library)
    build = folder / "build.json"
    build.write_text(
        json.dumps(
            {
                "architecture": "arm64",
                "candidate": {
                    name: qualified["build"][name]
                    for name in ("compiler", "compiler_version", "flags")
                },
                "candidate_library_sha256": qualified["library_sha256"],
            }
        ),
        encoding="utf-8",
    )
    qualified["build_record_sha256"] = sha256_file(build)
    monkeypatch.setattr(qualification, "QUALIFICATION", qualified)
    monkeypatch.setattr(qualification, "observe_host", lambda: dict(STAND_IN_HOST))
    local = folder / "local.json"
    attestation = (
        None
        if attested_by is None
        else {"statement": qualification.ATTESTATION, "by": attested_by}
    )
    local.write_text(
        json.dumps(
            {**qualification.expected_record(STAND_IN_HOST), "operator_attestation": attestation}
        ),
        encoding="utf-8",
    )
    return {"library": library, "build_record": build, "local_record": local}


def install_stand_in_renderer(monkeypatch, render=render_depth) -> None:
    """Replace the native call in this process. It proves orchestration, not native execution."""

    monkeypatch.setattr(renderer_dispatch, "CompiledDepthLibrary", lambda path: path)
    monkeypatch.setattr(renderer_dispatch, "_image_path", lambda library: library)
    monkeypatch.setattr(
        renderer_dispatch,
        "render_depth_compiled",
        lambda mesh, pose, intrinsics, _library: render(mesh, pose, intrinsics),
    )

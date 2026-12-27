from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest

from pose_verification.cli.reconstruct_view import reconstruct_observation
from pose_verification.geometry.camera import CameraIntrinsics
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import object_to_camera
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


def test_oriented_policy_admits_determinant_flagged_pose(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "flagged")
    flagged = _pose(z_mm=40.0)
    flagged[:3, :3] *= 1.000004
    _write_predictions(scene["predictions"], {"Object_1": flagged.reshape(-1).tolist()})
    lean_kwargs = _kwargs(scene, tmp_path / "out_flagged")
    full_kwargs = _kwargs(scene, tmp_path / "out_flagged_full")
    full_kwargs["diagnostics"] = "full"
    result = reconstruct_observation(**lean_kwargs)
    full = reconstruct_observation(**full_kwargs)
    row = result["candidates"][0]
    assert row["valid_transform"] is True
    assert row["unit_determinant_flag"] is True
    assert row["score_defined"] is True
    assert row["eligible"] is True
    assert result["manifest"]["ppf_policy"]["name"] == "oriented"
    assert result["decisions"]["always_forward"]["winner_key"].endswith("|0")
    assert full["decisions"]["always_forward"] == result["decisions"]["always_forward"]
    assert full["candidates"][0]["support"] == row["support"]


def test_strict_policy_keeps_historical_admission(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "strict")
    flagged = _pose(z_mm=40.0)
    flagged[:3, :3] *= 1.000004
    _write_predictions(scene["predictions"], {"Object_1": flagged.reshape(-1).tolist()})
    result = reconstruct_observation(
        **_kwargs(scene, tmp_path / "out_strict"),
        ppf_policy="strict",
    )
    row = result["candidates"][0]
    assert row["valid_transform"] is False
    assert row["score_defined"] is False
    assert row["support"] == ""
    assert row["eligible"] is False
    assert result["decisions"]["always_forward"]["forwarded"] is False
    assert result["references"][0]["diagnostic_label"] is True
    assert result["references"][0]["label_10pct"] is True
    assert result["outcomes"]["10pct"]["always_forward"].available is False


def test_invalid_reference_positive_row_is_excluded(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "invalid")
    mismatched = _pose(x_mm=12.0, z_mm=40.0)
    invalid = _pose(z_mm=40.0)
    invalid[3] = (0.0, 0.0, 0.0, 2.0)
    _write_predictions(
        scene["predictions"],
        {
            "Object_1": mismatched.reshape(-1).tolist(),
            "Object_2": invalid.reshape(-1).tolist(),
        },
    )
    result = reconstruct_observation(**_kwargs(scene, tmp_path / "out_invalid"))
    by_index = {row["candidate_index0"]: row for row in result["candidates"]}
    assert by_index[0]["valid_transform"] is True
    assert by_index[1]["valid_transform"] is False
    assert by_index[1]["support"] == ""
    assert by_index[1]["eligible"] is False
    assert result["references"][0]["label_10pct"] is False
    assert result["references"][1]["label_10pct"] is True
    assert result["references"][1]["diagnostic_label"] is True
    ranked = result["decisions"]["always_forward"]["ranked_eligible_keys"]
    assert all(not key.endswith("|1") for key in ranked)
    assert result["outcomes"]["10pct"]["always_forward"].available is False
    assert (
        result["outcomes"]["10pct"]["always_forward"].outcome
        == "incorrect_handoff_no_valid_option"
    )


def test_valid_off_image_proposal_keeps_zero_score(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "off_image")
    visible = _pose(z_mm=40.0)
    off_image = _pose(x_mm=400.0, z_mm=40.0)
    _write_predictions(
        scene["predictions"],
        {
            "Object_1": visible.reshape(-1).tolist(),
            "Object_2": off_image.reshape(-1).tolist(),
        },
    )
    result = reconstruct_observation(**_kwargs(scene, tmp_path / "out_off"))
    row = next(item for item in result["candidates"] if item["candidate_index0"] == 1)
    assert row["valid_transform"] is True
    assert row["off_image"] is True
    assert row["support"] == 0.0
    assert row["eligible"] is False
    assert row["score_defined"] is True
    assert result["references"][1]["valid_transform"] is True


def test_zero_returns_are_distinct_from_off_image(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "zero", missing_depth=True)
    result = reconstruct_observation(**_kwargs(scene, tmp_path / "out_zero"))
    row = result["candidates"][0]
    assert row["off_image"] is False
    assert row["zero_valid_returns"] is True
    assert row["silhouette_pixels"] > 0
    assert row["support"] == 0.0
    assert row["agreement_given_valid"] == ""
    assert row["eligible"] is True
    assert result["decisions"]["agreement_given_valid"]["all_ineligible"] is True


def test_empty_view_abstains(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "empty")
    _write_predictions(scene["predictions"], {})
    result = reconstruct_observation(**_kwargs(scene, tmp_path / "out_empty"))
    assert result["candidates"] == []
    assert result["decisions"]["always_forward"]["empty"] is True
    assert result["decisions"]["always_forward"]["forwarded"] is False
    assert result["manifest"]["empty_predictions"] is True


def test_unreadable_predictions_are_data_failures(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "corrupt")
    scene["predictions"].write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable pose table"):
        reconstruct_observation(**_kwargs(scene, tmp_path / "out_corrupt"))


def test_diagnostics_mode_does_not_change_selection(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "modes")
    lean_kwargs = _kwargs(scene, tmp_path / "out_lean")
    full_kwargs = _kwargs(scene, tmp_path / "out_full")
    full_kwargs["diagnostics"] = "full"
    lean = reconstruct_observation(**lean_kwargs)
    full = reconstruct_observation(**full_kwargs)
    assert lean["decisions"]["always_forward"] == full["decisions"]["always_forward"]
    assert lean["decisions"]["support_ge_0.70"] == full["decisions"]["support_ge_0.70"]
    assert lean["candidates"][0]["support"] == full["candidates"][0]["support"]
    assert lean["manifest"]["alignment"] == []
    assert full["manifest"]["alignment"]
    assert lean["manifest"]["diagnostics"] == "lean"
    assert full["manifest"]["diagnostics"] == "full"


def test_existing_outputs_are_not_overwritten(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "keep")
    output = tmp_path / "out_keep"
    reconstruct_observation(**_kwargs(scene, output))
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        reconstruct_observation(**_kwargs(scene, output))


def _kwargs(scene: dict[str, Path], output_dir: Path) -> dict:
    return {
        "cad_path": scene["cad"],
        "depth_path": scene["depth"],
        "depth_meta_path": scene["depth_meta"],
        "camera_path": scene["camera"],
        "annotation_path": scene["annotations"],
        "prediction_path": scene["predictions"],
        "view_list_path": scene["view_list"],
        "output_dir": output_dir,
        "category": "tube_fitting",
        "scene": 1,
        "sensor": "Ensenso",
        "generator": "PPF",
        "view": 10,
        "diagnostics": "lean",
    }


def _write_scene(root: Path, *, missing_depth: bool = False) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    mesh = _box_mesh()
    cad = root / "part.stl"
    _write_stl(cad, mesh)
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
    pose = _pose(z_mm=40.0)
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
    depth_meta.write_text(
        json.dumps({"cam_pose": np.eye(4).reshape(-1).tolist()}) + "\n",
        encoding="utf-8",
    )
    annotations = root / "annotations.json"
    annotations.write_text(
        json.dumps({"Object_1": pose.reshape(-1).tolist()}),
        encoding="utf-8",
    )
    predictions = root / "predictions.json"
    _write_predictions(predictions, {"Object_1": pose.reshape(-1).tolist()})
    view_list = root / "list.txt"
    view_list.write_text("view_10\n", encoding="utf-8")
    return {
        "cad": cad,
        "depth": depth_path,
        "depth_meta": depth_meta,
        "camera": camera,
        "annotations": annotations,
        "predictions": predictions,
        "view_list": view_list,
    }


def _write_predictions(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _pose(*, x_mm: float = 0.0, z_mm: float = 40.0) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 3] = x_mm
    matrix[2, 3] = z_mm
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

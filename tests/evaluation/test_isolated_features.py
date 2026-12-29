from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from pose_verification.datasets.inference_view import (
    load_inference_view,
    require_development_category,
    require_development_scope,
)
from pose_verification.datasets.robi_inventory import parse_view_key, shard_dir
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.evidence_cache import read_view_cache, restore_native_maps
from pose_verification.evaluation.feature_store import (
    FAULT_PARTIAL,
    FAULT_UNACKNOWLEDGED,
    feature_input_hashes,
    require_verified_unit,
    shard_is_complete,
    write_feature_shard,
)
from pose_verification.evaluation.feature_worker import init_worker, process_view, view_task
from pose_verification.evaluation.isolated_features import (
    iter_view_candidates,
    reconstruct_view_features,
)
from pose_verification.evaluation.label_store import label_view, load_strict_annotations
from pose_verification.evaluation.run_guard import require_matching_manifest
from pose_verification.geometry.symmetry import AxisLine, axial_sample_count, max_axis_radius_mm
from pose_verification.evaluation.axial_labels import discrete_axial_symmetries, label_axial_candidate
from pose_verification.models.spatial_maps import (
    native_channel_fractions,
    pooled_signed_tensor,
    signed_channels_from_maps,
)
from feature_fixtures import (
    INTRINSICS,
    object_pose,
    recorded_opens,
    write_development_fixture,
    write_scene,
)


def _load(scene: dict[str, Path], category: str = "tube_fitting"):
    return load_inference_view(
        cad_path=scene["cad"],
        depth_path=scene["depth"],
        depth_meta_path=scene["depth_meta"],
        camera_path=scene["camera"],
        prediction_path=scene["predictions"],
        view_list_path=scene["view_list"],
        category=category,
        scene=1,
        sensor="Ensenso",
        generator="PPF",
        view=10,
        intrinsics=INTRINSICS,
        view_listed=True,
    )


def test_transfer_scope_and_reserved_category_are_rejected() -> None:
    with pytest.raises(ValueError, match="transfer scope"):
        require_development_scope("transfer")
    with pytest.raises(ValueError, match="reserved category"):
        require_development_category("gear")


def test_feature_construction_does_not_open_annotations(tmp_path: Path, monkeypatch) -> None:
    scene = write_scene(tmp_path / "scene")
    scene["annotations"].unlink()
    loaded = _load(scene)
    features = reconstruct_view_features(loaded)
    assert features.admitted
    assert features.n_valid == 1
    assert features.candidates[0].fitting_eligible is True


def test_visibility_and_placement_changes_leave_features_unchanged(tmp_path: Path) -> None:
    first = write_scene(tmp_path / "a", visibility_line='{"Object_1": 0.2}')
    second = write_scene(
        tmp_path / "b",
        visibility_line='{"Object_1": 0.9}',
        annotations={"Object_1": object_pose(z_mm=55.0).reshape(-1).tolist()},
    )
    left = reconstruct_view_features(_load(first)).candidates[0]
    right = reconstruct_view_features(_load(second)).candidates[0]
    assert left.support == right.support
    assert left.silhouette_pixels == right.silhouette_pixels
    assert left.fitting_eligible == right.fitting_eligible


def _scientific_payload(root: Path, shards: Path, keys: list[str]) -> tuple[dict, dict]:
    """Decode every stored feature by candidate key, apart from input provenance."""

    init_worker({}, None, None, None)
    payload, provenance = {}, {}
    for view_key in keys:
        view = parse_view_key(view_key)
        process_view(view_task(root=root, shards_dir=shards, view=view, resume=False))
        shard = shard_dir(shards, view)
        provenance[view_key] = json.loads((shard / "COMPLETE.json").read_text(encoding="utf-8"))["inputs"]
        ledger = {row["candidate_key"]: row for row in read_csv(shard / "candidates.csv")}
        for item in read_view_cache(shard / "evidence.npz"):
            record = {
                "ledger": ledger[item.candidate_key],
                "status": item.status,
                "native_shape": (item.native_height, item.native_width),
                "origin": (item.origin_row, item.origin_col),
            }
            if item.crop is not None and item.status == "scored":
                native = restore_native_maps(item)
                signed = pooled_signed_tensor(native)
                assert signed.dtype == np.float32 and signed.shape == (4, 64, 64)
                record["crop"] = (item.crop.shape, item.crop.dtype.str, item.crop.tobytes())
                record["native"] = {
                    name: (values.shape, values.dtype.str, values.tobytes())
                    for name, values in native.items()
                }
                record["fractions"] = native_channel_fractions(signed_channels_from_maps(native))
                record["signed"] = signed.tobytes()
            payload[item.candidate_key] = record
    return payload, provenance


def test_complete_features_ignore_placements_visibility_and_missing_annotations(tmp_path: Path) -> None:
    improper = object_pose()
    improper[0, 0] = -1.0
    poses = [
        object_pose(),
        object_pose(z_mm=46.0),
        object_pose(z_mm=34.0),
        object_pose(x_mm=3.0),
        object_pose(x_mm=80.0),
        improper,
        object_pose(),
    ]
    views = [
        {"category": category, "scene": 1, "view": 10, "poses": poses}
        for category in ("tube_fitting", "zigzag")
    ]
    roots = {name: tmp_path / name for name in ("base", "edited", "unlabelled", "other_depth")}
    for root in roots.values():
        keys = write_development_fixture(root, views)
    for path in roots["edited"].rglob("GT_world2obj.json"):
        path.write_text(json.dumps({"Object_1": object_pose(z_mm=80.0).reshape(-1).tolist()}))
    for path in roots["edited"].rglob("DEPTH_view_10.json"):
        path.write_text(path.read_text() + json.dumps({"Object_1": 0.1}) + "\n")
    for path in roots["unlabelled"].rglob("GT_world2obj.json"):
        path.unlink()
    for path in roots["other_depth"].rglob("DEPTH_view_10.png"):
        Image.fromarray(np.where(np.asarray(Image.open(path)) > 0, 44, 0).astype(np.uint16)).save(path)

    with recorded_opens() as opened:
        results = {
            name: _scientific_payload(root, tmp_path / f"{name}_shards", keys)
            for name, root in roots.items()
        }
    base, base_inputs = results["base"]
    assert len(base) == 2 * len(poses)
    ledgers = [record["ledger"] for record in base.values()]
    for name in ("agreement", "nearer", "farther", "missing"):
        assert any(int(row[name] or 0) > 0 for row in ledgers)
    assert {record["status"] for record in base.values()} == {"scored", "off_image", "invalid_transform"}
    assert results["edited"][0] == base
    assert results["unlabelled"][0] == base
    assert results["other_depth"][0] != base
    assert all(results["edited"][1][key]["depth_meta"] != base_inputs[key]["depth_meta"] for key in keys)
    assert not [path for path in opened if "GT_world2obj" in path or "label" in Path(path).name]


def test_off_image_is_distinct_from_zero_measured_returns(tmp_path: Path) -> None:
    off = reconstruct_view_features(_load(write_scene(tmp_path / "off", off_image=True)))
    missing = reconstruct_view_features(_load(write_scene(tmp_path / "missing", missing_depth=True)))
    assert off.candidates[0].off_image is True
    assert off.candidates[0].eligible is False
    assert off.candidates[0].fitting_eligible is False
    assert missing.candidates[0].off_image is False
    assert missing.candidates[0].zero_valid_returns is True
    assert missing.candidates[0].eligible is True
    assert missing.candidates[0].fitting_eligible is True
    assert missing.candidates[0].support == 0.0


def test_streaming_candidates_match_collected_ledger(tmp_path: Path) -> None:
    loaded = _load(write_scene(tmp_path / "scene"))
    collected = reconstruct_view_features(loaded)
    streamed = list(iter_view_candidates(loaded))
    assert [item.ledger_row() for item in streamed] == [
        item.ledger_row() for item in collected.candidates
    ]
    assert all(item.rendered is not None for item in streamed)


def test_duplicate_hypotheses_keep_distinct_indices(tmp_path: Path) -> None:
    pose = object_pose().reshape(-1).tolist()
    scene = write_scene(
        tmp_path / "dup",
        predictions={"Object_1": pose, "Object_2": pose},
    )
    features = reconstruct_view_features(_load(scene))
    keys = [item.candidate_key for item in features.candidates]
    assert keys == [
        "tube_fitting|1|Ensenso|PPF|10|0",
        "tube_fitting|1|Ensenso|PPF|10|1",
    ]


def test_invalid_placeholder_keeps_undefined_scores(tmp_path: Path) -> None:
    bad = np.eye(4)
    bad[0, 0] = -1.0
    scene = write_scene(
        tmp_path / "invalid",
        predictions={"Object_1": bad.reshape(-1).tolist()},
    )
    row = reconstruct_view_features(_load(scene)).candidates[0].ledger_row()
    assert row["valid_transform"] is False
    assert row["support"] == ""
    assert row["fitting_eligible"] is False


def test_partial_write_and_lost_acknowledgment_recover(tmp_path: Path) -> None:
    scene = write_scene(tmp_path / "scene")
    loaded = _load(scene)
    features = reconstruct_view_features(loaded)
    inputs = feature_input_hashes(
        {
            "cad": scene["cad"],
            "depth": scene["depth"],
            "depth_meta": scene["depth_meta"],
            "camera": scene["camera"],
            "predictions": scene["predictions"],
            "view_list": scene["view_list"],
        }
    )
    shard = tmp_path / "shard"
    with pytest.raises(InterruptedError):
        write_feature_shard(shard, features, inputs=inputs, fault=FAULT_PARTIAL)
    assert not (shard / "COMPLETE.json").is_file()
    with pytest.raises(InterruptedError):
        write_feature_shard(shard, reconstruct_view_features(_load(scene)), inputs=inputs, fault=FAULT_UNACKNOWLEDGED)
    assert shard_is_complete(shard, view_key=features.view_key, inputs=inputs)
    assert require_verified_unit(shard, view_key=features.view_key, inputs=inputs) == "complete"
    clean = tmp_path / "clean"
    write_feature_shard(clean, reconstruct_view_features(_load(scene)), inputs=inputs)
    assert (clean / "candidates.csv").read_text(encoding="utf-8") == (
        shard / "candidates.csv"
    ).read_text(encoding="utf-8")


def test_mismatched_manifest_is_rejected() -> None:
    stored = {
        "identity": {
            "scientific": {"src/a.py": "1"},
            "candidate": {
                "code": {"src/b.py": "2"},
                "library_sha256": None,
                "source_sha256": "s",
                "binding_sha256": "b",
                "qualified": False,
            },
            "inputs": {
                "scope": "development",
                "specification_fingerprint": "a",
                "lock_sha256": "b",
                "design_sha256": "d",
                "depth_sha256": "e",
                "ordered_view_keys": ["tube_fitting|1|Ensenso|PPF|10"],
                "camera_policy": "gram",
                "renderer": "python",
                "smoke_only": False,
                "skip_candidate": True,
                "preflight_sha256": None,
            },
        }
    }
    current = json.loads(json.dumps(stored))
    current["identity"]["inputs"]["ordered_view_keys"] = ["zigzag|1|Ensenso|PPF|10"]
    with pytest.raises(ValueError, match="ordered_view_keys"):
        require_matching_manifest(stored, current)


def test_label_path_uses_strict_annotations_and_is_independent_of_rendering(tmp_path: Path) -> None:
    scene = write_scene(tmp_path / "scene")
    loaded = _load(scene)
    features = reconstruct_view_features(loaded)
    annotations = load_strict_annotations(scene["annotations"])
    rows = label_view(
        mesh=loaded.mesh,
        predictions=loaded.predictions_world,
        annotations=annotations,
        category="tube_fitting",
        scene=1,
        view_key=loaded.view_key,
    )
    assert rows[0]["label_2mm"] is True
    assert features.candidates[0].support is not None
    moved = write_scene(
        tmp_path / "moved",
        annotations={"Object_1": object_pose(z_mm=80.0).reshape(-1).tolist()},
    )
    moved_rows = label_view(
        mesh=loaded.mesh,
        predictions=loaded.predictions_world,
        annotations=load_strict_annotations(moved["annotations"]),
        category="tube_fitting",
        scene=1,
        view_key=loaded.view_key,
    )
    assert moved_rows[0]["label_2mm"] is False
    again = reconstruct_view_features(_load(moved))
    assert again.candidates[0].support == features.candidates[0].support


def test_offset_axis_and_frozen_screw_grids_on_synthetic_inputs() -> None:
    radius = None
    for candidate in np.linspace(6.5, 6.6, 2001):
        if axial_sample_count(float(candidate), 0.05) == 410:
            radius = float(candidate)
            break
    assert radius is not None
    axis = AxisLine(np.array([1.25, -0.75, 0.0]), np.array([0.0, 0.0, 1.0]))
    theta = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    vertices = np.column_stack(
        [
            radius * np.cos(theta) + 1.25,
            radius * np.sin(theta) - 0.75,
            np.zeros_like(theta),
        ]
    )
    assert axial_sample_count(max_axis_radius_mm(vertices, axis), 0.05) == 410
    coarse = discrete_axial_symmetries(axis, 410)
    refined = discrete_axial_symmetries(axis, 4100)
    assert len(coarse) == 410
    assert len(refined) == 4100
    result = label_axial_candidate(
        vertices,
        np.eye(4),
        [np.eye(4)],
        axis,
        diameter_mm=29.1,
        r_max_mm=radius,
    )
    assert result.n == 410
    assert result.coarse_error_mm < 1e-9

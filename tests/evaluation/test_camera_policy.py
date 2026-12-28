import json
from pathlib import Path

import numpy as np
import pytest

from pose_verification.cli.summarize_development import _camera_policy
from pose_verification.datasets.cohort import load_cohort_manifest
from pose_verification.datasets.robi_scene import load_scene_view
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    CAMERA_POLICY_STRICT,
    check_camera_transform,
    require_compatible_camera_policy,
)
from pose_verification.cli.reconstruct_view import reconstruct_observation

from test_reconstruct_observation import _kwargs, _write_scene


def test_gram_only_camera_follows_the_named_policy(tmp_path: Path) -> None:
    scene = _write_scene(tmp_path / "gram_only")
    camera = np.eye(4)
    camera[:3, :3] *= 1.000004
    camera[:3, 3] = (0.0, 0.0, 400.0)
    payload = json.loads(scene["depth_meta"].read_text(encoding="utf-8").splitlines()[0])
    payload["cam_pose"] = camera.reshape(-1).tolist()
    visibility = scene["depth_meta"].read_text(encoding="utf-8").splitlines()[1:]
    scene["depth_meta"].write_text(
        json.dumps(payload) + "\n" + "\n".join(visibility) + ("\n" if visibility else ""),
        encoding="utf-8",
    )
    assert check_camera_transform(camera, CAMERA_POLICY_STRICT).valid is False
    assert check_camera_transform(camera, CAMERA_POLICY_GRAM).valid is True
    with pytest.raises(ValueError, match="invalid camera"):
        reconstruct_observation(**_kwargs(scene, tmp_path / "strict_out"))
    result = reconstruct_observation(
        **_kwargs(scene, tmp_path / "gram_out"),
        camera_policy=CAMERA_POLICY_GRAM,
    )
    assert result["manifest"]["camera_policy"]["name"] == CAMERA_POLICY_GRAM
    loaded = load_scene_view(
        cad_path=scene["cad"],
        depth_path=scene["depth"],
        depth_meta_path=scene["depth_meta"],
        camera_path=scene["camera"],
        annotation_path=scene["annotations"],
        prediction_path=scene["predictions"],
        view_list_path=scene["view_list"],
        category="tube_fitting",
        scene=1,
        sensor="Ensenso",
        view=10,
        camera_policy=CAMERA_POLICY_GRAM,
    )
    assert loaded.camera_check.valid is True


def test_incompatible_manifest_cannot_fall_back_to_strict(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"camera_policy": {"name": "gram"}}) + "\n",
        encoding="utf-8",
    )
    assert _camera_policy(run_dir, None) == CAMERA_POLICY_GRAM
    with pytest.raises(ValueError, match="does not match"):
        _camera_policy(run_dir, CAMERA_POLICY_STRICT)

    cohort = tmp_path / "cohort"
    cohort.mkdir()
    (cohort / "cohort_manifest.json").write_text(
        json.dumps({"schema": "development_cohort_v1"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="camera_policy is required"):
        load_cohort_manifest(cohort, camera_policy=CAMERA_POLICY_GRAM)
    (cohort / "cohort_manifest.json").write_text(
        json.dumps(
            {
                "schema": "development_cohort_v1",
                "camera_policy": {"name": "gram"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match"):
        load_cohort_manifest(cohort, camera_policy=CAMERA_POLICY_STRICT)
    loaded = load_cohort_manifest(cohort, camera_policy=CAMERA_POLICY_GRAM)
    assert loaded["camera_policy"]["name"] == "gram"


def test_historical_manifest_without_policy_stays_strict(tmp_path: Path) -> None:
    run_dir = tmp_path / "historical"
    run_dir.mkdir()
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"schema": "development_run_v1"}) + "\n",
        encoding="utf-8",
    )
    assert _camera_policy(run_dir, None) == CAMERA_POLICY_STRICT
    with pytest.raises(ValueError, match="does not match"):
        require_compatible_camera_policy(None, CAMERA_POLICY_GRAM, default=CAMERA_POLICY_STRICT)

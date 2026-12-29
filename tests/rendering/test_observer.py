from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from pose_verification.geometry.camera import CameraIntrinsics, DepthMap
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.rendering.compiled import CompiledDepthLibrary
from pose_verification.rendering.depth import render_depth
from pose_verification.rendering.observer import CandidateObserver, assert_observer_isolated


LIBRARY = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")
INTRINSICS = CameraIntrinsics(40.0, 40.0, 8.0, 8.0, 16, 16, 1.0)


def test_observer_does_not_write_reference_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "index.json").write_text("{}", encoding="utf-8")
    observer = CandidateObserver(None)
    mesh = TriangleMesh(
        vertices_mm=np.array([[-2.0, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
    )
    reference = render_depth(mesh, np.eye(4), INTRINSICS)
    measured = DepthMap(
        depth_mm=np.full((16, 16), 20.0),
        missing_mask=np.zeros((16, 16), dtype=bool),
    )
    assert observer.observe(
        candidate_key="k",
        mesh=mesh,
        object_to_camera=np.eye(4),
        intrinsics=INTRINSICS,
        measured=measured,
        reference=reference,
    ) is None
    assert [path.name for path in cache.iterdir()] == ["index.json"]
    with pytest.raises(RuntimeError, match="reference cache"):
        assert_observer_isolated({"signed_tensors.npy"})


@pytest.mark.skipif(not LIBRARY, reason="compiled rasterizer library is not configured")
def test_observer_matches_python_on_synthetic_triangle() -> None:
    observer = CandidateObserver(CompiledDepthLibrary(Path(LIBRARY)))
    mesh = TriangleMesh(
        vertices_mm=np.array([[-2.0, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]]),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
    )
    reference = render_depth(mesh, np.eye(4), INTRINSICS)
    measured = DepthMap(
        depth_mm=np.full((16, 16), 20.0),
        missing_mask=np.zeros((16, 16), dtype=bool),
    )
    observation = observer.observe(
        candidate_key="k",
        mesh=mesh,
        object_to_camera=np.eye(4),
        intrinsics=INTRINSICS,
        measured=measured,
        reference=reference,
    )
    assert observation is not None
    assert observation.equivalent

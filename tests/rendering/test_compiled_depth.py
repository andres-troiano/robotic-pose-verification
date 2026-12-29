import os
from pathlib import Path

import numpy as np
import pytest

from pose_verification.geometry.camera import CameraIntrinsics, DepthMap
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.rendering.compare import compare_downstream, compare_renders, equivalent
from pose_verification.rendering.compiled import CompiledDepthLibrary, render_depth_compiled
from pose_verification.rendering.depth import render_depth


LIBRARY = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")
INTRINSICS = CameraIntrinsics(
    fx=40.0,
    fy=40.0,
    cx=8.0,
    cy=8.0,
    width=16,
    height=16,
    depth_unit_mm=1.0,
)


def _library() -> CompiledDepthLibrary:
    if not LIBRARY:
        pytest.skip("compiled rasterizer library is not configured")
    return CompiledDepthLibrary(Path(LIBRARY))


def _mesh(vertices, faces) -> TriangleMesh:
    return TriangleMesh(
        vertices_mm=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int32),
    )


def test_compiled_module_import_does_not_require_a_binary() -> None:
    import pose_verification.rendering.compiled as compiled

    assert compiled.candidate_source_path().name == "triangle_depth.cpp"


def test_reference_import_does_not_load_compiled_backend() -> None:
    import pose_verification.rendering.depth as depth

    assert depth.render_depth.__module__ == "pose_verification.rendering.depth"


@pytest.mark.parametrize(
    "vertices,faces",
    [
        (
            [[-2.0, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[-4.0, -4.0, 20.0], [4.0, -4.0, 40.0], [0.0, 4.0, 30.0]],
            [[0, 1, 2]],
        ),
        (
            [[-2.0, -2.0, 20.0], [0.0, 2.0, 20.0], [2.0, -2.0, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[-2.0, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0], [-2.0, -2.0, 40.0], [2.0, -2.0, 40.0], [0.0, 2.0, 40.0]],
            [[0, 1, 2], [3, 4, 5]],
        ),
        (
            [[-2.0, -2.0, 40.0], [2.0, -2.0, 40.0], [0.0, 2.0, 40.0], [-2.0, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]],
            [[0, 1, 2], [3, 4, 5]],
        ),
        (
            [[-20.0, -20.0, 20.0], [20.0, -20.0, 20.0], [0.0, 20.0, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[40.0, 40.0, 20.0], [44.0, 40.0, 20.0], [42.0, 44.0, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[-2.0, -2.0, -5.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[0.0, 0.0, 20.0], [0.0, 0.0, 20.0], [0.0, 0.0, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[-3.0, -3.0, 20.0], [3.0, -3.0, 20.0], [3.0, 3.0, 20.0], [-3.0, 3.0, 20.0]],
            [[0, 1, 2], [0, 2, 3]],
        ),
        (
            [[-8.1, -1.0, 20.0], [-7.9, -1.0, 20.0], [-8.0, 1.0, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[-0.4, -0.4, 20.0], [0.4, -0.4, 20.0], [0.0, 0.4, 20.0]],
            [[0, 1, 2]],
        ),
        (
            [[np.nan, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]],
            [[0, 1, 2]],
        ),
    ],
)
def test_compiled_candidate_matches_reference(vertices, faces) -> None:
    library = _library()
    mesh = _mesh(vertices, faces)
    reference = render_depth(mesh, np.eye(4), INTRINSICS)
    candidate = render_depth_compiled(mesh, np.eye(4), INTRINSICS, library)
    comparison = compare_renders(reference, candidate)
    measured = DepthMap(
        depth_mm=np.full((16, 16), 25.0),
        missing_mask=np.zeros((16, 16), dtype=bool),
    )
    measured.missing_mask[0, 0] = True
    downstream = compare_downstream(measured, reference, candidate)
    assert equivalent(comparison, downstream)


def test_deliberate_depth_change_is_detected() -> None:
    mesh = _mesh(
        [[-2.0, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]],
        [[0, 1, 2]],
    )
    reference = render_depth(mesh, np.eye(4), INTRINSICS)
    altered_depth = reference.depth_mm.copy()
    altered_depth[reference.silhouette] += 0.5
    altered = type(reference)(
        depth_mm=altered_depth,
        silhouette=reference.silhouette.copy(),
        skipped_nonpositive_triangles=reference.skipped_nonpositive_triangles,
    )
    comparison = compare_renders(reference, altered)
    assert comparison.depth_exact is False
    assert comparison.first_divergence is not None


def test_deliberate_coverage_change_is_detected() -> None:
    mesh = _mesh(
        [[-2.0, -2.0, 20.0], [2.0, -2.0, 20.0], [0.0, 2.0, 20.0]],
        [[0, 1, 2]],
    )
    reference = render_depth(mesh, np.eye(4), INTRINSICS)
    altered_mask = reference.silhouette.copy()
    altered_mask[8, 8] = False
    altered_depth = reference.depth_mm.copy()
    altered_depth[8, 8] = 0.0
    altered = type(reference)(
        depth_mm=altered_depth,
        silhouette=altered_mask,
        skipped_nonpositive_triangles=reference.skipped_nonpositive_triangles,
    )
    comparison = compare_renders(reference, altered)
    assert comparison.silhouette_match is False

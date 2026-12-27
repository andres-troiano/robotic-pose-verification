import numpy as np

from pose_verification.geometry.camera import CameraIntrinsics, project_camera_points
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.rendering.depth import render_depth


INTRINSICS = CameraIntrinsics(
    fx=100.0,
    fy=100.0,
    cx=8.0,
    cy=8.0,
    width=16,
    height=16,
    depth_unit_mm=1.0,
)


def test_optical_axis_point_projects_to_principal_point() -> None:
    u, v, z = project_camera_points(np.array([[0.0, 0.0, 50.0]]), INTRINSICS)
    assert u[0] == INTRINSICS.cx
    assert v[0] == INTRINSICS.cy
    assert z[0] == 50.0


def test_nearer_triangle_occludes_farther_triangle() -> None:
    vertices = np.array(
        [
            [-2.0, -2.0, 20.0],
            [2.0, -2.0, 20.0],
            [0.0, 2.0, 20.0],
            [-2.0, -2.0, 40.0],
            [2.0, -2.0, 40.0],
            [0.0, 2.0, 40.0],
        ]
    )
    mesh = TriangleMesh(vertices_mm=vertices, faces=np.array([[0, 1, 2], [3, 4, 5]]))
    rendered = render_depth(mesh, np.eye(4), INTRINSICS)
    assert rendered.silhouette[8, 8]
    assert rendered.depth_mm[8, 8] == 20.0


def test_nonconstant_triangle_depth_is_perspective_correct() -> None:
    vertices = np.array(
        [
            [-4.0, -4.0, 20.0],
            [4.0, -4.0, 40.0],
            [0.0, 4.0, 30.0],
        ]
    )
    mesh = TriangleMesh(vertices_mm=vertices, faces=np.array([[0, 1, 2]]))
    rendered = render_depth(mesh, np.eye(4), INTRINSICS)
    covered = rendered.depth_mm[rendered.silhouette]
    assert covered.min() < covered.max()
    assert np.all(covered >= 20.0 - 1e-6)
    assert np.all(covered <= 40.0 + 1e-6)

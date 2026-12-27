import numpy as np

from pose_verification.evaluation.displacement import match_candidate, maximum_displacement_mm
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.symmetry import rotation_about_axis, sixfold_local_y, AxisLine


def test_offset_axis_rotation_includes_translation() -> None:
    axis = AxisLine(point_mm=np.array([2.0, 0.0, 0.0]), direction=np.array([0.0, 1.0, 0.0]))
    transform = rotation_about_axis(axis, np.pi)
    point = np.array([[2.0, 0.0, 0.0]])
    moved = (transform[:3, :3] @ point.T).T + transform[:3, 3]
    assert np.allclose(moved, point)
    origin = np.array([[0.0, 0.0, 0.0]])
    moved_origin = (transform[:3, :3] @ origin.T).T + transform[:3, 3]
    assert np.allclose(moved_origin, [[4.0, 0.0, 0.0]])


def test_max_before_min_differs_from_per_vertex_matching() -> None:
    vertices = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    mesh = TriangleMesh(vertices_mm=vertices, faces=np.array([[0, 1, 0]]))
    candidate = np.eye(4)
    # 180 deg about Z through the first vertex: first vertex fixed, second moves.
    gt_a = np.array(
        [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    # 180 deg about Z through the second vertex: second vertex fixed, first moves.
    gt_b = np.array(
        [
            [-1.0, 0.0, 0.0, 20.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    identity = (np.eye(4),)
    matched = match_candidate(mesh, candidate, [gt_a, gt_b], identity)
    per_vertex = []
    for vertex in vertices:
        best = min(
            np.linalg.norm(vertex - (gt[:3, :3] @ vertex + gt[:3, 3]))
            for gt in (gt_a, gt_b)
        )
        per_vertex.append(best)
    assert max(per_vertex) < 1e-9
    assert matched.error_mm == 20.0


def test_symmetry_can_reduce_maximum_displacement() -> None:
    vertices = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    mesh = TriangleMesh(vertices_mm=vertices, faces=np.array([[0, 1, 0]]))
    candidate = np.eye(4)
    reference = sixfold_local_y()[1]
    identity_error = maximum_displacement_mm(
        vertices, candidate, reference, np.eye(4)
    )
    matched = match_candidate(mesh, candidate, [reference], sixfold_local_y())
    assert matched.error_mm < identity_error

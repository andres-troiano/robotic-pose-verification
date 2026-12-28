import numpy as np

from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.surface import (
    batched_point_to_mesh_distances_mm,
    point_to_mesh_distances_mm,
    rotational_surface_report,
    section_centres,
)
from pose_verification.geometry.symmetry import AxisLine, sixfold_local_y
from pose_verification.evaluation.displacement import identity_symmetry, match_candidate


def _hex_prism(offset_x: float = 0.0, offset_z: float = 0.0) -> TriangleMesh:
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    bottom = np.column_stack(
        [ring[:, 0] + offset_x, np.full(6, -1.0), ring[:, 1] + offset_z]
    )
    top = np.column_stack(
        [ring[:, 0] + offset_x, np.full(6, 1.0), ring[:, 1] + offset_z]
    )
    vertices = np.vstack([bottom, top])
    faces = []
    for index in range(6):
        nxt = (index + 1) % 6
        faces.append([index, nxt, 6 + index])
        faces.append([nxt, 6 + nxt, 6 + index])
    return TriangleMesh(vertices_mm=vertices, faces=np.asarray(faces, dtype=np.int32))


def test_offset_axis_sections_recover_known_centre() -> None:
    mesh = _hex_prism(offset_x=2.0, offset_z=3.0)
    centres = section_centres(mesh, axis="y", n_sections=3)
    assert centres
    for centre in centres:
        assert centre.n_points >= 6
        assert abs(centre.centre_a_mm - 2.0) < 1e-6
        assert abs(centre.centre_b_mm - 3.0) < 1e-6
    report = rotational_surface_report(
        mesh,
        AxisLine(point_mm=np.array([2.0, 0.0, 3.0]), direction=np.array([0.0, 1.0, 0.0])),
    )
    origin = rotational_surface_report(
        mesh,
        AxisLine(point_mm=np.array([0.0, 0.0, 0.0]), direction=np.array([0.0, 1.0, 0.0])),
    )
    assert report["forward"]["sampled_max_mm"] < 1e-6
    assert origin["forward"]["sampled_max_mm"] > 1.0


def test_batched_surface_distances_match_the_reference_loop() -> None:
    mesh = _hex_prism(offset_x=0.4, offset_z=-0.2)
    points = mesh.vertices_mm + np.array([0.1, 0.0, -0.05])
    reference = point_to_mesh_distances_mm(points, mesh)
    batched = batched_point_to_mesh_distances_mm(points, mesh)
    assert np.allclose(batched, reference, atol=1e-12, rtol=0.0)


def test_category_symmetry_changes_identity_match() -> None:
    mesh = _hex_prism()
    candidate = np.eye(4)
    reference = sixfold_local_y()[1]
    identity_error = match_candidate(mesh, candidate, [reference], identity_symmetry())
    symmetry_error = match_candidate(mesh, candidate, [reference], sixfold_local_y())
    assert identity_error.error_mm > 0.5
    assert symmetry_error.error_mm < identity_error.error_mm

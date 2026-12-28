"""Synthetic triangle meshes for reserved-symmetry tests."""

from __future__ import annotations

import numpy as np

from pose_verification.geometry.mesh import TriangleMesh


def prism_mesh(
    *,
    radius: float = 5.0,
    z0: float = -4.0,
    z1: float = 4.0,
    n: int = 24,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    angles: np.ndarray | None = None,
    caps: bool = True,
) -> TriangleMesh:
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) if angles is None else np.asarray(angles)
    ring = np.stack([np.cos(theta), np.sin(theta)], axis=1) * radius
    bottom = np.column_stack([ring[:, 0] + offset_x, ring[:, 1] + offset_y, np.full(n, z0)])
    top = np.column_stack([ring[:, 0] + offset_x, ring[:, 1] + offset_y, np.full(n, z1)])
    vertices = [bottom, top]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + i])
        faces.append([j, n + j, n + i])
    next_index = 2 * n
    if caps:
        centre_bottom = np.array([[offset_x, offset_y, z0]])
        centre_top = np.array([[offset_x, offset_y, z1]])
        vertices.extend([centre_bottom, centre_top])
        for i in range(n):
            j = (i + 1) % n
            faces.append([next_index, j, i])
            faces.append([next_index + 1, n + i, n + j])
    return TriangleMesh(
        vertices_mm=np.vstack(vertices).astype(np.float64),
        faces=np.asarray(faces, dtype=np.int32),
    )


def stacked_screw_mesh(
    *,
    shaft_radius: float = 3.0,
    head_radius: float = 6.0,
    shaft_z: tuple[float, float] = (0.0, 12.0),
    head_z: tuple[float, float] = (12.0, 16.0),
    tip_radius: float | None = 1.0,
    tip_z: tuple[float, float] | None = ( -1.5, 0.0),
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    n: int = 32,
    taper: bool = False,
) -> TriangleMesh:
    parts = []
    if tip_radius is not None and tip_z is not None:
        parts.append(
            prism_mesh(
                radius=tip_radius,
                z0=tip_z[0],
                z1=tip_z[1],
                n=n,
                offset_x=offset_x,
                offset_y=offset_y,
            )
        )
    if taper:
        parts.append(
            _tapered_shaft(
                r0=shaft_radius * 0.7,
                r1=shaft_radius,
                z0=shaft_z[0],
                z1=shaft_z[0] + 2.0,
                n=n,
                offset_x=offset_x,
                offset_y=offset_y,
            )
        )
        parts.append(
            prism_mesh(
                radius=shaft_radius,
                z0=shaft_z[0] + 2.0,
                z1=shaft_z[1],
                n=n,
                offset_x=offset_x,
                offset_y=offset_y,
            )
        )
    else:
        parts.append(
            prism_mesh(
                radius=shaft_radius,
                z0=shaft_z[0],
                z1=shaft_z[1],
                n=n,
                offset_x=offset_x,
                offset_y=offset_y,
            )
        )
    parts.append(
        prism_mesh(
            radius=head_radius,
            z0=head_z[0],
            z1=head_z[1],
            n=n,
            offset_x=offset_x,
            offset_y=offset_y,
        )
    )
    return _merge(parts)


def headed_shaft_mesh(
    *,
    shaft_radius: float = 3.6,
    head_radius: float = 6.5,
    shaft_z: tuple[float, float] = (-4.0, 10.0),
    head_z: tuple[float, float] = (-10.0, -4.0),
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    n: int = 32,
    shaft_offset_x: float | None = None,
    shaft_offset_y: float | None = None,
) -> TriangleMesh:
    shaft_x = offset_x if shaft_offset_x is None else shaft_offset_x
    shaft_y = offset_y if shaft_offset_y is None else shaft_offset_y
    return _merge(
        [
            prism_mesh(
                radius=head_radius,
                z0=head_z[0],
                z1=head_z[1],
                n=n,
                offset_x=offset_x,
                offset_y=offset_y,
            ),
            prism_mesh(
                radius=shaft_radius,
                z0=shaft_z[0],
                z1=shaft_z[1],
                n=n,
                offset_x=shaft_x,
                offset_y=shaft_y,
            ),
        ]
    )


def reverse_axial_mesh(mesh: TriangleMesh) -> TriangleMesh:
    vertices = mesh.vertices_mm.copy()
    vertices[:, 2] *= -1.0
    faces = np.asarray(mesh.faces, dtype=np.int32)[:, ::-1]
    return TriangleMesh(vertices_mm=vertices, faces=faces)


def tilted_shaft_mesh(*, slope: float = 0.02, **kwargs) -> TriangleMesh:
    mesh = prism_mesh(**kwargs)
    vertices = mesh.vertices_mm.copy()
    vertices[:, 0] = vertices[:, 0] + slope * vertices[:, 2]
    return TriangleMesh(vertices_mm=vertices, faces=mesh.faces.copy())


def hole_prism_mesh(*, outer: float = 6.0, inner: float = 2.0, **kwargs) -> TriangleMesh:
    outer_mesh = prism_mesh(radius=outer, caps=False, **kwargs)
    inner_mesh = prism_mesh(radius=inner, caps=False, **kwargs)
    return _merge([outer_mesh, inner_mesh])


def two_component_mesh(offset: float = 8.0) -> TriangleMesh:
    left = prism_mesh(radius=2.0, offset_x=-offset, n=16)
    right = prism_mesh(radius=2.0, offset_x=offset, n=16)
    return _merge([left, right])


def box_mesh(*, extents=(4.0, 10.0, 3.0), offset=(0.0, 0.0, 0.0)) -> TriangleMesh:
    dx, dy, dz = extents
    ox, oy, oz = offset
    corners = np.array(
        [
            [ox, oy, oz],
            [ox + dx, oy, oz],
            [ox + dx, oy + dy, oz],
            [ox, oy + dy, oz],
            [ox, oy, oz + dz],
            [ox + dx, oy, oz + dz],
            [ox + dx, oy + dy, oz + dz],
            [ox, oy + dy, oz + dz],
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
    return TriangleMesh(vertices_mm=corners, faces=faces)


def gear_like_mesh() -> TriangleMesh:
    """Mostly 12-fold plate with one extra tooth that breaks exact C12."""

    teeth = []
    for k in range(12):
        angle = 2.0 * np.pi * k / 12.0
        teeth.append(
            box_mesh(
                extents=(1.2, 2.4, 2.0),
                offset=(6.0 * np.cos(angle) - 0.6, 6.0 * np.sin(angle) - 1.2, -1.0),
            )
        )
    hub = prism_mesh(radius=4.0, z0=-1.0, z1=1.0, n=36)
    mark = box_mesh(extents=(1.5, 0.6, 2.0), offset=(3.2, -0.3, -1.0))
    return _merge([hub, mark, *teeth])


def _tapered_shaft(*, r0, r1, z0, z1, n, offset_x, offset_y) -> TriangleMesh:
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    bottom = np.column_stack(
        [r0 * np.cos(theta) + offset_x, r0 * np.sin(theta) + offset_y, np.full(n, z0)]
    )
    top = np.column_stack(
        [r1 * np.cos(theta) + offset_x, r1 * np.sin(theta) + offset_y, np.full(n, z1)]
    )
    vertices = np.vstack([bottom, top])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + i])
        faces.append([j, n + j, n + i])
    return TriangleMesh(vertices_mm=vertices, faces=np.asarray(faces, dtype=np.int32))


def _merge(meshes: list[TriangleMesh]) -> TriangleMesh:
    vertices = []
    faces = []
    offset = 0
    for mesh in meshes:
        vertices.append(mesh.vertices_mm)
        faces.append(mesh.faces + offset)
        offset += mesh.n_vertices
    return TriangleMesh(vertices_mm=np.vstack(vertices), faces=np.vstack(faces))

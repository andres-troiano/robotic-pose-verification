"""CAD mesh loading in millimetres."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np


@dataclass(frozen=True)
class TriangleMesh:
    vertices_mm: np.ndarray
    faces: np.ndarray

    @property
    def n_vertices(self) -> int:
        return int(self.vertices_mm.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])


def load_stl_mm(path: Path) -> TriangleMesh:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL too small: {path}")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + triangle_count * 50
    if expected != len(data):
        raise ValueError(f"binary STL size mismatch for {path}")
    triangles = np.empty((triangle_count, 3, 3), dtype=np.float64)
    offset = 84
    for index in range(triangle_count):
        values = struct.unpack_from("<12fH", data, offset)
        triangles[index, 0] = values[3:6]
        triangles[index, 1] = values[6:9]
        triangles[index, 2] = values[9:12]
        offset += 50
    vertices, faces = _unique_mesh(triangles)
    return TriangleMesh(vertices_mm=vertices, faces=faces)


def _unique_mesh(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = triangles.reshape(-1, 3)
    rounded = np.round(flat, decimals=6)
    unique, inverse = np.unique(rounded, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int32)
    # Restore original float64 coordinates from the first occurrence.
    first = np.full(unique.shape[0], -1, dtype=np.int32)
    for src, dst in enumerate(inverse):
        if first[dst] < 0:
            first[dst] = src
    vertices = flat[first]
    return vertices.astype(np.float64), faces


def mesh_bounds(mesh: TriangleMesh) -> tuple[np.ndarray, np.ndarray]:
    return mesh.vertices_mm.min(axis=0), mesh.vertices_mm.max(axis=0)

"""CPU triangle depth renderer.

Pixel centres sit at integer coordinates `(column, row)`. A pixel is covered
when that centre lies inside the projected triangle. Depth is perspective-correct
camera `Z` in millimetres. The nearest positive surface wins. A triangle is
skipped entirely when any vertex has non-positive depth or a non-finite
projection. Covered samples with non-positive interpolated `Z` are also ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.camera import CameraIntrinsics, project_camera_points
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import transform_points


NEAR_Z_MM = 1e-6


@dataclass(frozen=True)
class RenderResult:
    depth_mm: np.ndarray
    silhouette: np.ndarray
    skipped_nonpositive_triangles: int = 0

    @property
    def projected_pixels(self) -> int:
        return int(self.silhouette.sum())


def render_depth(
    mesh: TriangleMesh,
    object_to_camera: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> RenderResult:
    points_cam = transform_points(object_to_camera, mesh.vertices_mm)
    u, v, z = project_camera_points(points_cam, intrinsics)
    depth = np.full((intrinsics.height, intrinsics.width), np.inf, dtype=np.float64)
    skipped = 0
    for face in mesh.faces:
        skipped += int(
            _rasterize_triangle(
                depth,
                points_cam[face],
                np.stack([u[face], v[face]], axis=1),
                z[face],
                intrinsics,
            )
        )
    silhouette = np.isfinite(depth)
    rendered = np.where(silhouette, depth, 0.0)
    return RenderResult(
        depth_mm=rendered,
        silhouette=silhouette,
        skipped_nonpositive_triangles=skipped,
    )


def render_instances(
    mesh: TriangleMesh,
    object_to_camera_list: list[np.ndarray],
    intrinsics: CameraIntrinsics,
) -> RenderResult:
    depth = np.full((intrinsics.height, intrinsics.width), np.inf, dtype=np.float64)
    for pose in object_to_camera_list:
        rendered = render_depth(mesh, pose, intrinsics)
        closer = rendered.silhouette & (
            (depth == np.inf) | (rendered.depth_mm < depth)
        )
        depth = np.where(closer, rendered.depth_mm, depth)
    silhouette = np.isfinite(depth)
    return RenderResult(
        depth_mm=np.where(silhouette, depth, 0.0),
        silhouette=silhouette,
    )


def _rasterize_triangle(
    depth: np.ndarray,
    points_cam: np.ndarray,
    uv: np.ndarray,
    z: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> bool:
    if np.any(z <= NEAR_Z_MM) or np.any(~np.isfinite(uv)):
        return True
    skipped = False
    min_u = int(np.floor(np.min(uv[:, 0])))
    max_u = int(np.ceil(np.max(uv[:, 0])))
    min_v = int(np.floor(np.min(uv[:, 1])))
    max_v = int(np.ceil(np.max(uv[:, 1])))
    min_u = max(min_u, 0)
    min_v = max(min_v, 0)
    max_u = min(max_u, intrinsics.width - 1)
    max_v = min(max_v, intrinsics.height - 1)
    if min_u > max_u or min_v > max_v:
        return False
    xs = np.arange(min_u, max_u + 1, dtype=np.float64)
    ys = np.arange(min_v, max_v + 1, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    w0, w1, w2, area = _barycentric(uv, grid_x, grid_y)
    if abs(area) < 1e-12:
        return False
    inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
    if not np.any(inside):
        return False
    inv_z = 1.0 / z
    interp_inv_z = w0 * inv_z[0] + w1 * inv_z[1] + w2 * inv_z[2]
    interp_z = np.where(interp_inv_z > 0.0, 1.0 / interp_inv_z, np.inf)
    rows = grid_y.astype(np.int32)
    cols = grid_x.astype(np.int32)
    update = inside & np.isfinite(interp_z) & (interp_z > NEAR_Z_MM)
    current = depth[rows[update], cols[update]]
    candidate = interp_z[update]
    write = candidate < current
    depth[rows[update][write], cols[update][write]] = candidate[write]
    return skipped


def _barycentric(
    uv: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    x0, y0 = uv[0]
    x1, y1 = uv[1]
    x2, y2 = uv[2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    w0 = ((y1 - y2) * (grid_x - x2) + (x2 - x1) * (grid_y - y2)) / denom
    w1 = ((y2 - y0) * (grid_x - x2) + (x0 - x2) * (grid_y - y2)) / denom
    w2 = 1.0 - w0 - w1
    return w0, w1, w2, float(denom)

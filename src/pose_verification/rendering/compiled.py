"""Optional compiled triangle rasterizer.

Importing this module does not compile code, load a binary or change the
locked scientific renderer. Callers must supply an explicit library path.
"""

from __future__ import annotations

from ctypes import (
    CDLL,
    POINTER,
    c_double,
    c_float,
    c_int,
    c_int32,
)
from pathlib import Path
import subprocess

import numpy as np

from pose_verification.geometry.camera import CameraIntrinsics, project_camera_points
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import transform_points
from pose_verification.rendering.depth import RenderResult


COMPILE_FLAGS = (
    "-std=c++17",
    "-O2",
    "-fPIC",
    "-fno-fast-math",
    "-ffp-contract=off",
)


def candidate_source_path() -> Path:
    return Path(__file__).with_name("triangle_depth.cpp")


def historical_guard_source_path() -> Path:
    return Path(__file__).with_name("historical_zbuffer_guard.cpp")


def compile_shared_library(
    sources: list[Path],
    output: Path,
    *,
    compiler: str = "clang++",
) -> dict[str, object]:
    """Compile one shared library. This is never invoked by package import."""

    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        *COMPILE_FLAGS,
        "-dynamiclib",
        *[str(path) for path in sources],
        "-o",
        str(output),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            "compiled rasterizer build failed:\n"
            + completed.stdout
            + completed.stderr
        )
    version = subprocess.run(
        [compiler, "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "compiler": compiler,
        "compiler_version": (version.stdout or version.stderr).splitlines()[:3],
        "flags": list(COMPILE_FLAGS) + ["-dynamiclib"],
        "sources": [str(path) for path in sources],
        "output": str(output),
        "command": command,
    }


class CompiledDepthLibrary:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"compiled rasterizer missing: {self.path}")
        self._lib = CDLL(str(self.path))
        self._lib.render_projected_depth.argtypes = [
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_int,
            POINTER(c_int32),
            c_int,
            c_int,
            c_int,
            POINTER(c_double),
            POINTER(c_int),
        ]
        self._lib.render_projected_depth.restype = c_int

    def render_projected(
        self,
        u: np.ndarray,
        v: np.ndarray,
        z: np.ndarray,
        faces: np.ndarray,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, int]:
        u_arr = _require_vector(u, np.float64, "u")
        v_arr = _require_vector(v, np.float64, "v")
        z_arr = _require_vector(z, np.float64, "z")
        if not (u_arr.shape == v_arr.shape == z_arr.shape):
            raise ValueError("projected coordinate arrays must share one shape")
        faces_arr = np.ascontiguousarray(faces, dtype=np.int32)
        if faces_arr.ndim != 2 or faces_arr.shape[1] != 3:
            raise ValueError("faces must have shape (n_faces, 3)")
        if width <= 0 or height <= 0:
            raise ValueError("image size must be positive")
        if faces_arr.size and (
            int(faces_arr.min()) < 0 or int(faces_arr.max()) >= u_arr.shape[0]
        ):
            raise ValueError("face indices are out of range")
        depth = np.empty((height, width), dtype=np.float64)
        if not depth.flags.writeable or not depth.flags.c_contiguous:
            raise ValueError("depth output must be writable and C-contiguous")
        skipped = c_int(0)
        status = self._lib.render_projected_depth(
            u_arr.ctypes.data_as(POINTER(c_double)),
            v_arr.ctypes.data_as(POINTER(c_double)),
            z_arr.ctypes.data_as(POINTER(c_double)),
            c_int(u_arr.shape[0]),
            faces_arr.ctypes.data_as(POINTER(c_int32)),
            c_int(faces_arr.shape[0]),
            c_int(width),
            c_int(height),
            depth.ctypes.data_as(POINTER(c_double)),
            skipped,
        )
        if status != 0:
            raise RuntimeError(f"compiled rasterizer failed with status {status}")
        return depth, int(skipped.value)


class HistoricalZBufferLibrary:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"historical rasterizer missing: {self.path}")
        self._lib = CDLL(str(self.path))
        self._lib.historical_zbuffer_guarded.argtypes = [
            POINTER(c_double),
            c_int,
            c_int,
            c_int,
            POINTER(c_float),
        ]
        self._lib.historical_zbuffer_guarded.restype = c_int

    def render_triangles(
        self,
        triangles: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        packed = np.ascontiguousarray(triangles, dtype=np.float64)
        if packed.ndim != 2 or packed.shape[1] != 9:
            raise ValueError("historical triangles must have shape (n, 9)")
        if width <= 0 or height <= 0:
            raise ValueError("image size must be positive")
        depth = np.zeros((height, width), dtype=np.float32)
        status = self._lib.historical_zbuffer_guarded(
            packed.ctypes.data_as(POINTER(c_double)),
            c_int(packed.shape[0]),
            c_int(width),
            c_int(height),
            depth.ctypes.data_as(POINTER(c_float)),
        )
        if status != 0:
            raise RuntimeError(f"historical rasterizer refused input with status {status}")
        return depth


def render_depth_compiled(
    mesh: TriangleMesh,
    object_to_camera: np.ndarray,
    intrinsics: CameraIntrinsics,
    library: CompiledDepthLibrary,
) -> RenderResult:
    """Render one pose with the compiled candidate and the reference projection."""

    points_cam = transform_points(object_to_camera, mesh.vertices_mm)
    u, v, z = project_camera_points(points_cam, intrinsics)
    depth, skipped = library.render_projected(
        u, v, z, mesh.faces, intrinsics.width, intrinsics.height
    )
    silhouette = np.isfinite(depth)
    rendered = np.where(silhouette, depth, 0.0)
    return RenderResult(
        depth_mm=rendered,
        silhouette=silhouette,
        skipped_nonpositive_triangles=skipped,
    )


def pack_historical_triangles(
    mesh: TriangleMesh,
    object_to_camera: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Pack projected faces in mesh order for the historical kernel."""

    points_cam = transform_points(object_to_camera, mesh.vertices_mm)
    u, v, z = project_camera_points(points_cam, intrinsics)
    rows = []
    for face in mesh.faces:
        rows.append(
            [
                u[face[0]],
                v[face[0]],
                z[face[0]],
                u[face[1]],
                v[face[1]],
                z[face[1]],
                u[face[2]],
                v[face[2]],
                z[face[2]],
            ]
        )
    if not rows:
        return np.zeros((0, 9), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def historical_depth_to_reference_layout(depth_f32: np.ndarray) -> RenderResult:
    depth = np.asarray(depth_f32, dtype=np.float32)
    silhouette = depth != 0
    rendered = np.where(silhouette, depth.astype(np.float64), 0.0)
    return RenderResult(
        depth_mm=rendered,
        silhouette=silhouette,
        skipped_nonpositive_triangles=0,
    )


def _require_vector(values: np.ndarray, dtype: np.dtype, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if array.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array, dtype=dtype)
    return array

"""Choose and open the renderer used by the reconstruction worker.

The Python renderer is the only choice for real data. The compiled renderer can
be selected for the generated synthetic tree alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import ctypes
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import tempfile

from pose_verification.datasets.inference_view import ScopeError
from pose_verification.datasets.synthetic_scenes import require_synthetic_inputs
from pose_verification.evaluation.run_guard import DEPTH_SHA256, IdentityError
from pose_verification.rendering.compiled import CompiledDepthLibrary, render_depth_compiled
from pose_verification.rendering.depth import render_depth
from pose_verification.rendering.qualification import require_qualified_build

PYTHON_IDENTITY = {
    "implementation": "pose_verification.rendering.depth.render_depth",
    "source_sha256": DEPTH_SHA256,
}


@dataclass(frozen=True)
class RendererSelection:
    """A renderer identity and, for the compiled one, the file to open. Safe to pickle."""

    identity: Mapping[str, str] = field(default_factory=lambda: dict(PYTHON_IDENTITY))
    library_path: str | None = None

    @property
    def compiled(self) -> bool:
        return self.library_path is not None


@dataclass(frozen=True)
class Rehearsal:
    """A run over the generated synthetic tree, with the counts that tree must produce."""

    selection: RendererSelection
    census: Mapping[str, int]


def select_compiled_renderer(
    *,
    scope: str,
    library: Path | None,
    build_record: Path | None,
    local_record: Path | None,
) -> RendererSelection:
    """Check scope, build and host before any library is loaded or output is created."""

    if scope != "synthetic":
        raise ScopeError(f"the compiled renderer cannot produce features in {scope} scope")
    identity = require_qualified_build(
        library=library, build_record=build_record, local_record=local_record
    )
    return RendererSelection(identity=identity, library_path=str(library))


class ActiveRenderer:
    """An opened renderer that counts completed native calls and guards its inputs."""

    def __init__(self, selection: RendererSelection) -> None:
        self.identity = dict(selection.identity)
        self.compiled = selection.compiled
        self.native_calls = 0
        self.render: Callable = render_depth
        if selection.compiled:
            self._library = load_verified_library(
                Path(selection.library_path), selection.identity["library_sha256"]
            )
            self.render = self._render_compiled

    def check_inputs(
        self, root: Path, paths: Mapping[str, Path], hashes: Mapping[str, str]
    ) -> None:
        """Refuse compiled rendering of anything but the generated synthetic files."""

        if self.compiled:
            require_synthetic_inputs(root, paths, hashes)

    def _render_compiled(self, mesh, object_to_camera, intrinsics):
        rendered = render_depth_compiled(mesh, object_to_camera, intrinsics, self._library)
        self.native_calls += 1
        return rendered


def load_verified_library(path: Path, expected_sha256: str) -> CompiledDepthLibrary:
    """Load exactly the bytes that were hashed.

    The verified bytes are loaded from a private copy. A file replaced after the
    check, or an image already loaded from the same path, therefore cannot be used.
    """

    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise IdentityError("compiled library differs from the qualified library")
    with tempfile.TemporaryDirectory(prefix="verified-renderer-") as folder:
        private = Path(folder).resolve() / "library.dylib"
        private.write_bytes(payload)
        library = CompiledDepthLibrary(private)
        if _image_path(library) != private:
            raise IdentityError("loaded library is not the verified file")
    return library


class _ImageInfo(ctypes.Structure):
    _fields_ = [
        ("file_name", ctypes.c_char_p),
        ("file_base", ctypes.c_void_p),
        ("symbol_name", ctypes.c_char_p),
        ("symbol_address", ctypes.c_void_p),
    ]


def _image_path(library: CompiledDepthLibrary) -> Path | None:
    """Ask the loader which file provides the native entry point."""

    info = _ImageInfo()
    lookup = ctypes.CDLL(None).dladdr
    lookup.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ImageInfo)]
    address = ctypes.cast(library._lib.render_projected_depth, ctypes.c_void_p)
    if lookup(address, ctypes.byref(info)) == 0 or info.file_name is None:
        return None
    return Path(info.file_name.decode()).resolve()

"""Choose and open the renderer used by the reconstruction worker.

The Python renderer is the default for synthetic fixtures. The compiled renderer is
selected for the generated synthetic tree, or for development data after the frozen
specification, its issued lock and an attested local qualification were verified.
The generated seven-category scope accepts either renderer. Reserved data accepts only the
attested compiled renderer, and only for files that a receipt and a preparation record
of the issued version allow.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import ctypes
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import tempfile

from pose_verification.datasets.category_plan import (
    SYNTHETIC_TRANSFER,
    TRANSFER,
    ScopeError,
    category_plan,
)
from pose_verification.datasets.fixture_root import authorize_fixture_root
from pose_verification.datasets.synthetic_scenes import require_synthetic_inputs
from pose_verification.evaluation.run_guard import DEPTH_SHA256, IdentityError
from pose_verification.protocol.input_verification import PreparedInputs, VerifiedInputs
from pose_verification.protocol.specification import fingerprint, packaged_specification
from pose_verification.rendering.compiled import CompiledDepthLibrary, render_depth_compiled
from pose_verification.rendering.depth import render_depth
from pose_verification.rendering.qualification import require_qualified_build

PYTHON_IDENTITY = {
    "implementation": "pose_verification.rendering.depth.render_depth",
    "source_sha256": DEPTH_SHA256,
}


@dataclass(frozen=True)
class RendererSelection:
    """A renderer identity and, for the compiled one, the file to open. Safe to pickle.

    ``inputs`` names the records that allow reserved files. A selection without them can
    describe a renderer for transfer scope but cannot open anything there.
    """

    identity: Mapping[str, str] = field(default_factory=lambda: dict(PYTHON_IDENTITY))
    library_path: str | None = None
    scope: str = "synthetic"
    inputs: PreparedInputs | None = None
    # Set only after the operator attestation was checked together with the build and host.
    attested: bool = False

    @property
    def compiled(self) -> bool:
        return self.library_path is not None


@dataclass(frozen=True)
class Rehearsal:
    """A run over the generated synthetic tree, with the counts that tree must produce.

    A seven-category run also needs ``preparation``, the ``PreparationEvidence`` that is
    checked before its first scene is read.
    """

    selection: RendererSelection
    census: Mapping[str, int]
    preparation: object = None


def select_compiled_renderer(
    *,
    scope: str,
    library: Path | None,
    build_record: Path | None,
    local_record: Path | None,
) -> RendererSelection:
    """Check scope, build and host before any library is loaded or output is created."""

    if scope not in ("synthetic", SYNTHETIC_TRANSFER):
        raise ScopeError(f"this entry point cannot produce compiled features in {scope} scope")
    identity = require_qualified_build(
        library=library, build_record=build_record, local_record=local_record
    )
    return RendererSelection(identity=identity, library_path=str(library), scope=scope)


def activate_development_renderer(
    *,
    scope: str,
    identities: Mapping[str, object],
    library: Path | None,
    build_record: Path | None,
    local_record: Path | None,
) -> RendererSelection:
    """Select the compiled renderer for development data, or stop.

    ``identities`` is the result of ``verify_locked_identities``. The library is hashed
    here and loaded only by the worker.
    """

    if scope != "development":
        raise ScopeError(f"the frozen renderer is not enabled in {scope} scope")
    return _activate(scope, identities, library, build_record, local_record)


def activate_transfer_renderer(
    *,
    identities: Mapping[str, object],
    library: Path | None,
    build_record: Path | None,
    local_record: Path | None,
) -> RendererSelection:
    """Select the attested compiled renderer for reserved data. This opens no scene.

    The result still needs ``inputs`` from an accepted preparation before any use.
    """

    return _activate(TRANSFER, identities, library, build_record, local_record)


def _activate(
    scope: str,
    identities: Mapping[str, object],
    library: Path | None,
    build_record: Path | None,
    local_record: Path | None,
) -> RendererSelection:
    if (
        identities.get("locked_sources_match") is not True
        or identities.get("specification_fingerprint") != fingerprint(packaged_specification())
    ):
        raise IdentityError("the compiled renderer needs the verified frozen specification")
    identity = require_qualified_build(
        library=library,
        build_record=build_record,
        local_record=local_record,
        require_attestation=True,
    )
    return RendererSelection(
        identity=identity, library_path=str(library), scope=scope, attested=True
    )


class ActiveRenderer:
    """An opened renderer that counts completed native calls and guards its inputs."""

    def __init__(self, selection: RendererSelection) -> None:
        self.identity = dict(selection.identity)
        self.compiled = selection.compiled
        self.scope = selection.scope
        self.plan = category_plan(self.scope)
        self.native_calls = 0
        self.render: Callable = render_depth
        self.inputs: VerifiedInputs | None = None
        if self.scope == TRANSFER and not (selection.compiled and selection.attested):
            raise ScopeError("transfer features require the attested compiled renderer")
        if self.scope == TRANSFER or selection.inputs is not None:
            self.inputs = VerifiedInputs(
                selection.inputs, scope=self.scope, renderer_identity=selection.identity
            )
        if selection.compiled:
            self._library = load_verified_library(
                Path(selection.library_path), selection.identity["library_sha256"]
            )
            self.render = self._render_compiled

    @property
    def generated_only(self) -> bool:
        return self.scope == SYNTHETIC_TRANSFER or (self.compiled and self.scope == "synthetic")

    def authorize_inputs(self, root: Path, paths: Mapping[str, Path]) -> None:
        """Call before the inputs are hashed, because hashing opens them."""

        if self.generated_only:
            authorize_fixture_root(root, self.plan, paths.values())
        if self.inputs is not None:
            self.inputs.authorize(root, list(paths.values()))

    def check_inputs(
        self, root: Path, paths: Mapping[str, Path], hashes: Mapping[str, str]
    ) -> None:
        """Refuse files that differ from the generated tree or from the input receipt."""

        if self.generated_only:
            require_synthetic_inputs(root, paths, hashes, self.plan)
        if self.inputs is not None:
            self.inputs.check(root, paths, hashes)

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

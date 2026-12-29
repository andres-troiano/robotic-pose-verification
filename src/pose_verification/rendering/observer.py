"""Opt-in development observer that compares a candidate render to Python.

The observer never writes the reference cache, never selects scientific
outputs and never mutates reference inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.camera import DepthMap
from pose_verification.models.spatial_maps import pooled_signed_tensor
from pose_verification.rendering.compare import compare_downstream, compare_renders, equivalent
from pose_verification.rendering.compiled import CompiledDepthLibrary, render_depth_compiled
from pose_verification.rendering.depth import RenderResult, render_depth


FORBIDDEN_CACHE_WRITES = (
    "signed_tensors.npy",
    "index.json",
    "evidence.npz",
    "evidence.json",
)


@dataclass(frozen=True)
class PairObservation:
    candidate_key: str
    equivalent: bool
    render: dict[str, object]
    downstream: dict[str, object] | None
    first_divergence: dict[str, object] | None


class CandidateObserver:
    """Compare each live Python render with an optional compiled candidate."""

    def __init__(self, library: CompiledDepthLibrary | None) -> None:
        self.library = library
        self.enabled = library is not None

    def observe(
        self,
        *,
        candidate_key: str,
        mesh,
        object_to_camera: np.ndarray,
        intrinsics,
        measured: DepthMap,
        reference: RenderResult,
        reference_support=None,
        reference_maps=None,
        reference_neighbour_support=None,
    ) -> PairObservation | None:
        if not self.enabled or self.library is None:
            return None
        candidate = render_depth_compiled(mesh, object_to_camera, intrinsics, self.library)
        comparison = compare_renders(reference, candidate)
        downstream = compare_downstream(
            measured,
            reference,
            candidate,
            reference_support=reference_support,
            reference_maps=reference_maps,
            reference_neighbour_support=reference_neighbour_support,
        )
        matched = equivalent(comparison, downstream)
        first = comparison.first_divergence
        if first is not None:
            first = {**first, "candidate_key": candidate_key, "stage": "render"}
        elif not matched:
            first = {
                "candidate_key": candidate_key,
                "stage": "downstream",
                "reason": "native evidence, support or tensor mismatch",
            }
        render_payload = {
            "shape_match": comparison.shape_match,
            "dtype_match": comparison.dtype_match,
            "silhouette_match": comparison.silhouette_match,
            "background_match": comparison.background_match,
            "depth_exact": comparison.depth_exact,
            "max_abs_finite_error_mm": comparison.max_abs_finite_error_mm,
            "n_depth_mismatches": comparison.n_depth_mismatches,
            "n_silhouette_mismatches": comparison.n_silhouette_mismatches,
            "skipped_match": comparison.skipped_match,
            "reference_dtype": str(reference.depth_mm.dtype),
            "candidate_dtype": str(candidate.depth_mm.dtype),
            "reference_shape": list(reference.depth_mm.shape),
            "candidate_shape": list(candidate.depth_mm.shape),
        }
        return PairObservation(
            candidate_key=candidate_key,
            equivalent=matched,
            render=render_payload,
            downstream=_jsonable_downstream(downstream),
            first_divergence=first,
        )


def candidate_tensor_from_own_render(
    measured: DepthMap,
    candidate: RenderResult,
) -> np.ndarray | None:
    from pose_verification.evaluation.support import evidence_maps, score_rendered_support

    support = score_rendered_support(measured, candidate)
    if not support.eligible:
        return None
    return pooled_signed_tensor(evidence_maps(measured, candidate))


def assert_observer_isolated(path_names: Mapping[str, object] | set[str]) -> None:
    names = set(path_names)
    leaked = names & set(FORBIDDEN_CACHE_WRITES)
    if leaked:
        raise RuntimeError(f"candidate observer wrote reference cache files: {sorted(leaked)}")


def default_renderer_is_python() -> bool:
    return render_depth.__module__ == "pose_verification.rendering.depth"


def _jsonable_downstream(payload: dict[str, object] | None) -> dict[str, object] | None:
    if payload is None:
        return None
    converted = dict(payload)
    fractions = converted.get("native_fractions_equal")
    if isinstance(fractions, (np.bool_, bool)):
        converted["native_fractions_equal"] = bool(fractions)
    return converted

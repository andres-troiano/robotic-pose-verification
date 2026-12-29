"""Compare a candidate depth render against the locked Python reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.evaluation.support import evidence_maps, score_rendered_support
from pose_verification.geometry.camera import DepthMap
from pose_verification.models.spatial_maps import (
    native_channel_fractions,
    pooled_signed_tensor,
    signed_channels_from_maps,
)
from pose_verification.rendering.depth import RenderResult


AGREEMENT_NEIGHBOURS_MM = (1.999, 2.0, 2.001)


@dataclass(frozen=True)
class RenderComparison:
    shape_match: bool
    dtype_match: bool
    silhouette_match: bool
    background_match: bool
    depth_exact: bool
    max_abs_finite_error_mm: float | None
    n_depth_mismatches: int
    n_silhouette_mismatches: int
    first_divergence: dict[str, object] | None
    skipped_match: bool


def compare_renders(reference: RenderResult, candidate: RenderResult) -> RenderComparison:
    shape_match = (
        reference.depth_mm.shape == candidate.depth_mm.shape
        and reference.silhouette.shape == candidate.silhouette.shape
    )
    dtype_match = (
        reference.depth_mm.dtype == candidate.depth_mm.dtype
        and reference.silhouette.dtype == candidate.silhouette.dtype
    )
    if not shape_match:
        return RenderComparison(
            shape_match=False,
            dtype_match=dtype_match,
            silhouette_match=False,
            background_match=False,
            depth_exact=False,
            max_abs_finite_error_mm=None,
            n_depth_mismatches=-1,
            n_silhouette_mismatches=-1,
            first_divergence={"reason": "shape"},
            skipped_match=reference.skipped_nonpositive_triangles
            == candidate.skipped_nonpositive_triangles,
        )

    silhouette_diff = reference.silhouette != candidate.silhouette
    n_silhouette = int(silhouette_diff.sum())
    background_match = bool(
        np.all(reference.depth_mm[~reference.silhouette] == 0.0)
        and np.all(candidate.depth_mm[~candidate.silhouette] == 0.0)
    )
    finite = reference.silhouette & candidate.silhouette
    abs_err = np.abs(reference.depth_mm - candidate.depth_mm)
    n_depth = int(np.count_nonzero(reference.depth_mm != candidate.depth_mm))
    max_err = float(abs_err[finite].max()) if np.any(finite) else 0.0
    first = None
    if n_silhouette or n_depth:
        rows, cols = np.nonzero(
            silhouette_diff | (reference.depth_mm != candidate.depth_mm)
        )
        index = int(np.argmin(rows * reference.depth_mm.shape[1] + cols))
        row = int(rows[index])
        col = int(cols[index])
        first = {
            "row": row,
            "col": col,
            "reference_depth": float(reference.depth_mm[row, col]),
            "candidate_depth": float(candidate.depth_mm[row, col]),
            "reference_silhouette": bool(reference.silhouette[row, col]),
            "candidate_silhouette": bool(candidate.silhouette[row, col]),
        }
    return RenderComparison(
        shape_match=True,
        dtype_match=dtype_match,
        silhouette_match=n_silhouette == 0,
        background_match=background_match,
        depth_exact=n_depth == 0,
        max_abs_finite_error_mm=max_err,
        n_depth_mismatches=n_depth,
        n_silhouette_mismatches=n_silhouette,
        first_divergence=first,
        skipped_match=reference.skipped_nonpositive_triangles
        == candidate.skipped_nonpositive_triangles,
    )


def neighbour_support_scores(
    measured: DepthMap,
    rendered: RenderResult,
) -> dict[str, object]:
    return {
        str(band): score_rendered_support(measured, rendered, band_mm=band)
        for band in AGREEMENT_NEIGHBOURS_MM
    }


def compare_downstream(
    measured: DepthMap,
    reference: RenderResult,
    candidate: RenderResult,
    *,
    reference_support=None,
    reference_maps: dict[str, np.ndarray] | None = None,
    reference_neighbour_support: dict[str, object] | None = None,
) -> dict[str, object]:
    if reference_support is None:
        reference_support = score_rendered_support(measured, reference)
    candidate_support = score_rendered_support(measured, candidate)
    if reference_maps is None:
        reference_maps = evidence_maps(measured, reference)
    candidate_maps = evidence_maps(measured, candidate)
    class_mismatch = {
        name: int(np.count_nonzero(reference_maps[name] != candidate_maps[name]))
        for name in ("silhouette", "agreement", "nearer", "farther", "missing")
    }
    tensors_equal = None
    fractions_equal = None
    tensor_max_abs = None
    if reference_support.eligible and candidate_support.eligible:
        reference_tensor = pooled_signed_tensor(reference_maps)
        candidate_tensor = pooled_signed_tensor(candidate_maps)
        tensors_equal = bool(np.array_equal(reference_tensor, candidate_tensor))
        tensor_max_abs = float(np.max(np.abs(reference_tensor - candidate_tensor)))
        reference_fractions = native_channel_fractions(
            signed_channels_from_maps(reference_maps)
        )
        candidate_fractions = native_channel_fractions(
            signed_channels_from_maps(candidate_maps)
        )
        fractions_equal = reference_fractions == candidate_fractions
    neighbour_equal = {}
    for band in AGREEMENT_NEIGHBOURS_MM:
        key = str(band)
        left = (
            reference_neighbour_support[key]
            if reference_neighbour_support is not None
            else score_rendered_support(measured, reference, band_mm=band)
        )
        neighbour_equal[key] = left == score_rendered_support(
            measured, candidate, band_mm=band
        )
    return {
        "support_equal": reference_support == candidate_support,
        "eligibility_equal": reference_support.eligible == candidate_support.eligible,
        "class_mismatch": class_mismatch,
        "native_fractions_equal": fractions_equal,
        "tensor_equal": tensors_equal,
        "tensor_max_abs": tensor_max_abs,
        "neighbour_support_equal": neighbour_equal,
        "reference_support": reference_support.score,
        "candidate_support": candidate_support.score,
    }


def equivalent(comparison: RenderComparison, downstream: dict[str, object] | None = None) -> bool:
    ok = (
        comparison.shape_match
        and comparison.dtype_match
        and comparison.silhouette_match
        and comparison.background_match
        and comparison.depth_exact
        and comparison.skipped_match
    )
    if downstream is None:
        return ok
    class_mismatch = downstream["class_mismatch"]
    return (
        ok
        and bool(downstream["support_equal"])
        and bool(downstream["eligibility_equal"])
        and all(count == 0 for count in class_mismatch.values())
        and downstream["tensor_equal"] in (True, None)
        and downstream["native_fractions_equal"] in (True, None)
        and all(downstream["neighbour_support_equal"].values())
    )

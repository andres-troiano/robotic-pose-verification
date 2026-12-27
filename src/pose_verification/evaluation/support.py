"""Signed depth-support scores on a rendered silhouette."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pose_verification.geometry.camera import DepthMap
from pose_verification.rendering.depth import RenderResult

AGREEMENT_BAND_MM = 2.0


@dataclass(frozen=True)
class SupportScore:
    silhouette_pixels: int
    agreement: int
    nearer: int
    farther: int
    missing: int
    score: float
    eligible: bool

    @property
    def valid_returns(self) -> int:
        return self.agreement + self.nearer + self.farther

    @property
    def coverage(self) -> float | None:
        if self.silhouette_pixels == 0:
            return None
        return self.valid_returns / self.silhouette_pixels

    @property
    def agreement_given_valid(self) -> float | None:
        if self.valid_returns == 0:
            return None
        return self.agreement / self.valid_returns

    @property
    def farther_given_valid(self) -> float | None:
        if self.valid_returns == 0:
            return None
        return self.farther / self.valid_returns

    def partitions(self) -> bool:
        return (
            self.agreement + self.nearer + self.farther + self.missing
            == self.silhouette_pixels
        )


def empty_support() -> SupportScore:
    return SupportScore(0, 0, 0, 0, 0, 0.0, False)


def score_rendered_support(
    measured: DepthMap,
    rendered: RenderResult,
    *,
    band_mm: float = AGREEMENT_BAND_MM,
) -> SupportScore:
    silhouette = rendered.silhouette
    count = int(silhouette.sum())
    if count == 0:
        return SupportScore(0, 0, 0, 0, 0, 0.0, False)
    measured_depth = measured.depth_mm[silhouette]
    rendered_depth = rendered.depth_mm[silhouette]
    missing_mask = measured.missing_mask[silhouette]
    residual = measured_depth - rendered_depth
    missing = int(missing_mask.sum())
    valid = ~missing_mask
    agreement = int(np.sum(valid & (np.abs(residual) <= band_mm)))
    nearer = int(np.sum(valid & (residual < -band_mm)))
    farther = int(np.sum(valid & (residual > band_mm)))
    score = agreement / count
    result = SupportScore(
        silhouette_pixels=count,
        agreement=agreement,
        nearer=nearer,
        farther=farther,
        missing=missing,
        score=score,
        eligible=True,
    )
    if not result.partitions():
        raise RuntimeError("support counts do not partition the silhouette")
    return result


def evidence_maps(
    measured: DepthMap,
    rendered: RenderResult,
    *,
    band_mm: float = AGREEMENT_BAND_MM,
) -> dict[str, np.ndarray]:
    residual = measured.depth_mm - rendered.depth_mm
    silhouette = rendered.silhouette
    valid = silhouette & ~measured.missing_mask
    return {
        "agreement": valid & (np.abs(residual) <= band_mm),
        "nearer": valid & (residual < -band_mm),
        "farther": valid & (residual > band_mm),
        "missing": silhouette & measured.missing_mask,
        "silhouette": silhouette,
    }

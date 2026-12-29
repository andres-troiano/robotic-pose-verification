"""Isolated proposal reconstruction without labels or outcome summaries."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pose_verification.datasets.inference_view import InferenceView, camera_is_admitted
from pose_verification.evaluation.alignment import VERIFIED_OBJECT_TO_WORLD, as_object_to_world
from pose_verification.evaluation.eligibility import candidate_is_fitting_eligible
from pose_verification.evaluation.evidence_cache import (
    STATUS_INVALID,
    STATUS_OFF_IMAGE,
    STATUS_SCORED,
    encode_candidate_map,
    verify_cached_candidate,
)
from pose_verification.evaluation.support import evidence_maps, score_rendered_support
from pose_verification.geometry.transforms import object_to_camera
from pose_verification.rendering.depth import RenderResult, render_depth


UNDEFINED = ""


@dataclass
class CandidateFeatures:
    candidate_key: str
    view_key: str
    category: str
    scene: int
    candidate_index0: int
    valid_transform: bool
    transform_reasons: tuple[str, ...]
    unit_determinant_flag: bool
    score_defined: bool
    off_image: bool
    zero_valid_returns: bool
    silhouette_pixels: int | None
    agreement: int | None
    nearer: int | None
    farther: int | None
    missing: int | None
    valid_returns: int | None
    coverage: float | None
    agreement_given_valid: float | None
    farther_given_valid: float | None
    support: float | None
    eligible: bool
    fitting_eligible: bool
    skipped_nonpositive_triangles: int | None
    cache_status: str
    evidence: dict[str, np.ndarray] | None = field(repr=False, default=None)
    rendered: RenderResult | None = field(repr=False, default=None)
    object_to_camera_matrix: np.ndarray | None = field(repr=False, default=None)

    def ledger_row(self) -> dict[str, object]:
        return {
            "view_key": self.view_key,
            "category": self.category,
            "scene": self.scene,
            "candidate_index0": self.candidate_index0,
            "candidate_key": self.candidate_key,
            "valid_transform": self.valid_transform,
            "transform_reasons": ",".join(self.transform_reasons),
            "unit_determinant_flag": self.unit_determinant_flag,
            "score_defined": self.score_defined,
            "off_image": self.off_image,
            "zero_valid_returns": self.zero_valid_returns,
            "silhouette_pixels": UNDEFINED if self.silhouette_pixels is None else self.silhouette_pixels,
            "agreement": UNDEFINED if self.agreement is None else self.agreement,
            "nearer": UNDEFINED if self.nearer is None else self.nearer,
            "farther": UNDEFINED if self.farther is None else self.farther,
            "missing": UNDEFINED if self.missing is None else self.missing,
            "valid_returns": UNDEFINED if self.valid_returns is None else self.valid_returns,
            "coverage": UNDEFINED if self.coverage is None else self.coverage,
            "agreement_given_valid": (
                UNDEFINED if self.agreement_given_valid is None else self.agreement_given_valid
            ),
            "farther_given_valid": (
                UNDEFINED if self.farther_given_valid is None else self.farther_given_valid
            ),
            "support": UNDEFINED if self.support is None else self.support,
            "eligible": self.eligible,
            "fitting_eligible": self.fitting_eligible,
            "skipped_nonpositive_triangles": (
                UNDEFINED
                if self.skipped_nonpositive_triangles is None
                else self.skipped_nonpositive_triangles
            ),
            "cache_status": self.cache_status,
        }


@dataclass
class ViewFeatures:
    view_key: str
    admitted: bool
    exclusion_reason: str | None
    exclusion_details: dict[str, object] | None
    candidates: list[CandidateFeatures]
    native_shape: tuple[int, int]
    skipped_nonpositive_triangles: int

    @property
    def n_proposals(self) -> int:
        return len(self.candidates)

    @property
    def n_valid(self) -> int:
        return sum(item.valid_transform for item in self.candidates)

    @property
    def n_fitting(self) -> int:
        return sum(item.fitting_eligible for item in self.candidates)


def reconstruct_view_features(
    scene: InferenceView,
    *,
    render_fn=render_depth,
) -> ViewFeatures:
    """Render each valid admitted proposal alone and keep feature evidence only."""

    view_key = scene.view_key
    native_shape = scene.depth.depth_mm.shape
    if not scene.view_listed:
        raise ValueError(f"view {scene.view} is not listed for this sensor")
    if scene.intrinsics.width <= 0 or scene.intrinsics.height <= 0:
        raise ValueError("camera metadata has a nonpositive image size")
    if native_shape != (scene.intrinsics.height, scene.intrinsics.width):
        raise ValueError("depth integrity check failed")
    excluded = excluded_view_features(scene)
    if excluded is not None:
        return excluded

    candidates: list[CandidateFeatures] = []
    skipped_total = 0
    for item in iter_view_candidates(scene, render_fn=render_fn):
        skipped_total += int(item.skipped_nonpositive_triangles or 0)
        item.rendered = None
        candidates.append(item)
    return ViewFeatures(
        view_key=view_key,
        admitted=True,
        exclusion_reason=None,
        exclusion_details=None,
        candidates=candidates,
        native_shape=native_shape,
        skipped_nonpositive_triangles=skipped_total,
    )


def excluded_view_features(scene: InferenceView) -> ViewFeatures | None:
    """Return an exclusion record when the camera pose is not admitted."""

    native_shape = scene.depth.depth_mm.shape
    if camera_is_admitted(scene):
        return None
    return ViewFeatures(
        view_key=scene.view_key,
        admitted=False,
        exclusion_reason="invalid_camera",
        exclusion_details={
            "reasons": list(scene.camera_check.reasons),
            "determinant": scene.camera_check.determinant,
            "unit_determinant_flag": scene.camera_check.unit_determinant_flag,
        },
        candidates=[],
        native_shape=native_shape,
        skipped_nonpositive_triangles=0,
    )


def iter_view_candidates(
    scene: InferenceView,
    *,
    render_fn=render_depth,
):
    """Yield one reconstructed proposal at a time, keeping only live arrays."""

    view_key = scene.view_key
    for prediction in scene.predictions_world:
        candidate_key = f"{view_key}|{prediction.index0}"
        if not prediction.check.valid:
            yield _invalid_candidate(
                scene=scene,
                candidate_key=candidate_key,
                index0=prediction.index0,
                reasons=prediction.check.reasons,
                unit_determinant_flag=prediction.check.unit_determinant_flag,
            )
            continue
        pose = as_object_to_world(prediction.matrix, VERIFIED_OBJECT_TO_WORLD)
        camera_pose = object_to_camera(
            scene.camera_pose_world, pose, camera_policy=scene.camera_policy
        )
        rendered = render_fn(scene.mesh, camera_pose, scene.intrinsics)
        support = score_rendered_support(scene.depth, rendered)
        if not support.partitions():
            raise RuntimeError(f"evidence counts do not partition candidate {candidate_key}")
        maps = evidence_maps(scene.depth, rendered)
        off_image = support.silhouette_pixels == 0
        zero_valid_returns = support.silhouette_pixels > 0 and support.valid_returns == 0
        row = {
            "valid_transform": "True",
            "eligible": str(bool(support.eligible)),
            "off_image": str(off_image),
        }
        status = STATUS_OFF_IMAGE if off_image else STATUS_SCORED
        fitting = candidate_is_fitting_eligible(row, status)
        yield CandidateFeatures(
            candidate_key=candidate_key,
            view_key=view_key,
            category=scene.category,
            scene=scene.scene,
            candidate_index0=prediction.index0,
            valid_transform=True,
            transform_reasons=prediction.check.reasons,
            unit_determinant_flag=prediction.check.unit_determinant_flag,
            score_defined=True,
            off_image=off_image,
            zero_valid_returns=zero_valid_returns,
            silhouette_pixels=support.silhouette_pixels,
            agreement=support.agreement,
            nearer=support.nearer,
            farther=support.farther,
            missing=support.missing,
            valid_returns=support.valid_returns,
            coverage=support.coverage,
            agreement_given_valid=support.agreement_given_valid,
            farther_given_valid=support.farther_given_valid,
            support=support.score,
            eligible=bool(support.eligible),
            fitting_eligible=fitting,
            skipped_nonpositive_triangles=rendered.skipped_nonpositive_triangles,
            cache_status=status,
            evidence=maps,
            rendered=rendered,
            object_to_camera_matrix=camera_pose,
        )


def encode_view_maps(features: ViewFeatures) -> list:
    maps = []
    for item in features.candidates:
        cached = encode_candidate_map(
            candidate_key=item.candidate_key,
            evidence=item.evidence,
            native_shape=features.native_shape,
            valid_transform=item.valid_transform,
        )
        support_counts = None
        if item.valid_transform:
            support_counts = {
                "silhouette_pixels": int(item.silhouette_pixels or 0),
                "agreement": int(item.agreement or 0),
                "nearer": int(item.nearer or 0),
                "farther": int(item.farther or 0),
                "missing": int(item.missing or 0),
            }
        verify_cached_candidate(cached, item.evidence, support_counts)
        maps.append(cached)
    return maps


def release_candidate_arrays(item: CandidateFeatures) -> None:
    item.evidence = None
    item.rendered = None
    item.object_to_camera_matrix = None


def release_view_arrays(features: ViewFeatures) -> None:
    for item in features.candidates:
        release_candidate_arrays(item)


def _invalid_candidate(
    *,
    scene: InferenceView,
    candidate_key: str,
    index0: int,
    reasons: tuple[str, ...],
    unit_determinant_flag: bool,
) -> CandidateFeatures:
    return CandidateFeatures(
        candidate_key=candidate_key,
        view_key=scene.view_key,
        category=scene.category,
        scene=scene.scene,
        candidate_index0=index0,
        valid_transform=False,
        transform_reasons=reasons,
        unit_determinant_flag=unit_determinant_flag,
        score_defined=False,
        off_image=False,
        zero_valid_returns=False,
        silhouette_pixels=None,
        agreement=None,
        nearer=None,
        farther=None,
        missing=None,
        valid_returns=None,
        coverage=None,
        agreement_given_valid=None,
        farther_given_valid=None,
        support=None,
        eligible=False,
        fitting_eligible=False,
        skipped_nonpositive_triangles=None,
        cache_status=STATUS_INVALID,
        evidence=None,
        rendered=None,
        object_to_camera_matrix=None,
    )

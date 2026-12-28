"""Render annotated placements against measured depth for frame checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from pose_verification.geometry.camera import DepthMap, CameraIntrinsics
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_STRICT,
    TransformCheck,
    check_rigid_transform,
    invert_rigid,
    object_to_camera,
)
from pose_verification.rendering.depth import render_instances

PoseChecker = Callable[[np.ndarray], TransformCheck]
VERIFIED_OBJECT_TO_WORLD = True


@dataclass(frozen=True)
class AlignmentStats:
    name: str
    projected_pixels: int
    valid_overlap: int
    median_abs_residual_mm: float | None


def annotation_alignment(
    mesh: TriangleMesh,
    camera_pose_world: np.ndarray,
    stored_annotation_poses: list[np.ndarray],
    measured: DepthMap,
    intrinsics: CameraIntrinsics,
    *,
    stored_is_object_to_world: bool,
    invert_object: bool,
    name: str,
    pose_check: PoseChecker = check_rigid_transform,
    camera_policy: str = CAMERA_POLICY_STRICT,
) -> AlignmentStats:
    camera_poses = []
    for stored in stored_annotation_poses:
        if not pose_check(stored).valid:
            continue
        if stored_is_object_to_world:
            object_to_world = stored
        else:
            # Shared inversion stays on the strict predicate. An admitted PPF
            # block that fails that check is omitted from this inverted control.
            if not check_rigid_transform(stored).valid:
                continue
            object_to_world = invert_rigid(stored)
        if invert_object:
            if not check_rigid_transform(object_to_world).valid:
                continue
            object_to_world = invert_rigid(object_to_world)
        camera_poses.append(
            object_to_camera(
                camera_pose_world, object_to_world, camera_policy=camera_policy
            )
        )
    rendered = render_instances(mesh, camera_poses, intrinsics)
    overlap = rendered.silhouette & measured.valid_mask
    valid_overlap = int(overlap.sum())
    median = None
    if valid_overlap:
        residual = np.abs(measured.depth_mm[overlap] - rendered.depth_mm[overlap])
        median = float(np.median(residual))
    return AlignmentStats(
        name=name,
        projected_pixels=rendered.projected_pixels,
        valid_overlap=valid_overlap,
        median_abs_residual_mm=median,
    )


def choose_object_to_world_convention(
    mesh: TriangleMesh,
    camera_pose_world: np.ndarray,
    stored_annotation_poses: list[np.ndarray],
    measured: DepthMap,
    intrinsics: CameraIntrinsics,
    *,
    pose_check: PoseChecker = check_rigid_transform,
    camera_policy: str = CAMERA_POLICY_STRICT,
) -> tuple[bool, list[AlignmentStats]]:
    candidates = []
    for stored_is_object_to_world in (True, False):
        stats = annotation_alignment(
            mesh,
            camera_pose_world,
            stored_annotation_poses,
            measured,
            intrinsics,
            stored_is_object_to_world=stored_is_object_to_world,
            invert_object=False,
            name=(
                "stored_as_object_to_world"
                if stored_is_object_to_world
                else "stored_as_world_to_object"
            ),
            pose_check=pose_check,
            camera_policy=camera_policy,
        )
        inverted = annotation_alignment(
            mesh,
            camera_pose_world,
            stored_annotation_poses,
            measured,
            intrinsics,
            stored_is_object_to_world=stored_is_object_to_world,
            invert_object=True,
            name=stats.name + "_inverted_object",
            pose_check=pose_check,
            camera_policy=camera_policy,
        )
        candidates.append((stored_is_object_to_world, stats, inverted))
    scored = []
    for stored_is_object_to_world, stats, inverted in candidates:
        residual = (
            stats.median_abs_residual_mm
            if stats.median_abs_residual_mm is not None
            else float("inf")
        )
        scored.append((residual, stored_is_object_to_world, stats, inverted))
    scored.sort(key=lambda item: item[0])
    chosen = scored[0][1]
    # Keep a stable diagnostic order: chosen convention, its inverted control, then the alternative.
    ordered: list[AlignmentStats] = []
    for stored_is_object_to_world, stats, inverted in candidates:
        if stored_is_object_to_world == chosen:
            ordered.extend([stats, inverted])
    for stored_is_object_to_world, stats, inverted in candidates:
        if stored_is_object_to_world != chosen:
            ordered.extend([stats, inverted])
    return chosen, ordered


def verify_object_to_world_convention(
    mesh: TriangleMesh,
    camera_pose_world: np.ndarray,
    stored_poses: list[np.ndarray],
    measured: DepthMap,
    intrinsics: CameraIntrinsics,
    *,
    pose_check: PoseChecker = check_rigid_transform,
    family: str,
    camera_policy: str = CAMERA_POLICY_STRICT,
) -> list[AlignmentStats]:
    """Confirm the verified object-to-world mapping and fail if it does not hold."""

    if not stored_poses:
        return []
    chosen, diagnostics = choose_object_to_world_convention(
        mesh,
        camera_pose_world,
        stored_poses,
        measured,
        intrinsics,
        pose_check=pose_check,
        camera_policy=camera_policy,
    )
    if chosen != VERIFIED_OBJECT_TO_WORLD:
        raise ValueError(
            f"{family} poses are inconsistent with the verified object-to-world convention"
        )
    primary = next(
        stats for stats in diagnostics if stats.name == "stored_as_object_to_world"
    )
    inverted = next(
        stats
        for stats in diagnostics
        if stats.name == "stored_as_object_to_world_inverted_object"
    )
    if primary.median_abs_residual_mm is None:
        raise ValueError(f"{family} object-to-world alignment has no valid residual")
    if (
        inverted.median_abs_residual_mm is not None
        and inverted.median_abs_residual_mm <= primary.median_abs_residual_mm
    ):
        raise ValueError(
            f"{family} inverted-object control is not worse than the verified convention"
        )
    return diagnostics


def as_object_to_world(stored: np.ndarray, stored_is_object_to_world: bool) -> np.ndarray:
    if stored_is_object_to_world:
        return stored
    return invert_rigid(stored)

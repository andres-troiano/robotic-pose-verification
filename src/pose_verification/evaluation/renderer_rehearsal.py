"""Exact renderer comparison that must pass before synthetic compiled features exist.

The check reads the generated synthetic tree only. It is not a runner for
reserved data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

from pose_verification.datasets.inference_view import (
    camera_is_admitted,
    inference_paths,
    load_view_inference,
)
from pose_verification.datasets.robi_inventory import ViewSpec
from pose_verification.evaluation.alignment import VERIFIED_OBJECT_TO_WORLD, as_object_to_world
from pose_verification.evaluation.feature_store import feature_input_hashes
from pose_verification.evaluation.renderer_dispatch import ActiveRenderer, RendererSelection
from pose_verification.evaluation.renderer_parity import (
    compare_proposal,
    select_parity_sample,
    summarize_parity,
)
from pose_verification.evaluation.run_guard import IdentityError
from pose_verification.geometry.camera import CameraIntrinsics
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.geometry.transforms import object_to_camera
from pose_verification.preprocessing.storage import fingerprint, write_json_once
from pose_verification.rendering.depth import render_depth
from pose_verification.rendering.qualification import packaged_hashes

PARITY_FILE = "renderer_parity.json"
COMPARISON_CODE = (
    "evaluation/renderer_parity.py",
    "evaluation/renderer_rehearsal.py",
    "rendering/compare.py",
)


def require_parity(
    path: Path,
    *,
    root: Path,
    inventory: Sequence[ViewSpec],
    meshes: Mapping[str, TriangleMesh],
    intrinsics: CameraIntrinsics,
    selection: RendererSelection,
) -> dict[str, object]:
    """Compare the renderers once, or verify the stored comparison. Failure is final.

    A failed result stays in place, so a later invocation cannot replace it.
    """

    if not selection.compiled:
        raise IdentityError("parity compares the compiled renderer with the reference")
    renderer = ActiveRenderer(selection)
    scenes = {}
    for view in inventory:
        paths = inference_paths(root, view)
        renderer.check_inputs(root, paths, feature_input_hashes(paths))
        scenes[view.view_key] = load_view_inference(
            root, view, mesh=meshes[view.category], intrinsics=intrinsics, view_listed=True
        )
    sample = select_parity_sample(
        *_inventory_rows(scenes),
        planned_scenes=list(dict.fromkeys((view.category, view.scene) for view in inventory)),
    )
    bound = {
        "schema": "synthetic_renderer_parity_v1",
        "renderer_identity": dict(selection.identity),
        "comparison_code": packaged_hashes(COMPARISON_CODE),
        "selection": sample,
    }
    path = Path(path)
    if not path.exists():
        comparisons = [_compare(key, scenes, renderer) for key in sample["candidate_keys"]]
        if renderer.native_calls != len(comparisons):
            raise IdentityError("native calls do not match the parity sample")
        body = {
            **bound,
            "native_calls": renderer.native_calls,
            "comparisons": comparisons,
            "result": summarize_parity(sample, comparisons),
        }
        write_json_once(path, {**body, "evidence_sha256": fingerprint(body)})
    stored = _read_evidence(path)
    for name, value in bound.items():
        if stored.get(name) != value:
            raise IdentityError(f"stored parity evidence differs on {name}")
    if (
        stored["result"] != summarize_parity(sample, stored["comparisons"])
        or stored["native_calls"] != len(stored["comparisons"])
    ):
        raise IdentityError("stored parity result differs from its comparisons")
    if stored["result"]["passed"] is not True:
        raise IdentityError(
            f"renderer parity failed: {'; '.join(stored['result']['problems'])}; evidence kept in {path}"
        )
    return stored


def _inventory_rows(scenes: Mapping[str, object]) -> tuple[list[dict], list[dict]]:
    """Describe views and proposals without labels, scores or renders."""

    views, proposals = [], []
    for key, scene in scenes.items():
        admitted = camera_is_admitted(scene)
        views.append(
            {
                "view_key": key,
                "view_status": "admitted" if admitted else "excluded",
                "n_proposals": len(scene.predictions_world) if admitted else None,
            }
        )
        if admitted:
            proposals.extend(
                {
                    "candidate_key": f"{key}|{item.index0}",
                    "view_key": key,
                    "candidate_index0": item.index0,
                    "valid_transform": bool(item.check.valid),
                    "transform_reasons": list(item.check.reasons),
                }
                for item in scene.predictions_world
            )
    return views, proposals


def _compare(key: str, scenes: Mapping[str, object], renderer: ActiveRenderer) -> dict[str, object]:
    view_key, index = key.rsplit("|", 1)
    scene = scenes[view_key]
    prediction = next(item for item in scene.predictions_world if item.index0 == int(index))
    pose = object_to_camera(
        scene.camera_pose_world,
        as_object_to_world(prediction.matrix, VERIFIED_OBJECT_TO_WORLD),
        camera_policy=scene.camera_policy,
    )
    return compare_proposal(
        key,
        measured=scene.depth,
        reference=render_depth(scene.mesh, pose, scene.intrinsics),
        candidate=renderer.render(scene.mesh, pose, scene.intrinsics),
    )


def _read_evidence(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        body = {name: value for name, value in payload.items() if name != "evidence_sha256"}
        intact = payload["evidence_sha256"] == fingerprint(body)
    except (OSError, UnicodeDecodeError, ValueError, KeyError, AttributeError) as exc:
        raise IdentityError(f"parity evidence is unreadable: {path}") from exc
    if not intact:
        raise IdentityError(f"parity evidence was changed after it was written: {path}")
    return payload

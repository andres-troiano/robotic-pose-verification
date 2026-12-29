"""Exact renderer comparison that must pass before compiled features exist.

The check samples the views of one run. In a seven-category run it covers every planned
reserved scene and no development scene. In transfer scope the renderer opens only files
that the input receipt and preparation record allow. The evidence names its scope, so it
cannot stand in for another.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

from pose_verification.datasets.category_plan import ScopeError
from pose_verification.datasets.inference_view import (
    InferenceView,
    camera_is_admitted,
    inference_paths,
    load_view_inference,
)
from pose_verification.datasets.robi_inventory import ViewSpec
from pose_verification.evaluation.alignment import VERIFIED_OBJECT_TO_WORLD, as_object_to_world
from pose_verification.evaluation.feature_store import feature_input_hashes
from pose_verification.evaluation.renderer_dispatch import ActiveRenderer, RendererSelection
from pose_verification.evaluation.renderer_parity import (
    COMPARISON_CODE,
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


def require_parity(
    path: Path,
    *,
    root: Path,
    inventory: Sequence[ViewSpec],
    meshes: Mapping[str, TriangleMesh],
    intrinsics: CameraIntrinsics | None,
    selection: RendererSelection,
    specification_fingerprint: str,
) -> dict[str, object]:
    """Compare the renderers once, or verify the stored comparison. Failure is final.

    A failed result stays in place, so a later invocation cannot replace it.
    """

    if not selection.compiled:
        raise IdentityError("parity compares the compiled renderer with the reference")
    renderer = ActiveRenderer(selection)
    plan = renderer.plan
    if plan.reserved and (meshes or intrinsics is not None):
        raise ScopeError("reserved categories take their mesh and camera from the fixture")
    # Planned reserved scenes come from the plan, so a scene that was never listed is noticed.
    planned = plan.reserved_scenes or list(
        dict.fromkeys((view.category, view.scene) for view in inventory)
    )
    checked = {category for category, _scene in planned}
    listed = {view.view_key: view for view in inventory if view.category in checked}

    def load(key: str):
        view = listed[key]
        paths = inference_paths(root, view, plan=plan)
        renderer.authorize_inputs(root, paths)
        renderer.check_inputs(root, paths, feature_input_hashes(paths))
        return load_view_inference(
            root,
            view,
            mesh=None if plan.reserved else meshes[view.category],
            intrinsics=intrinsics,
            view_listed=True,
            plan=plan,
            inputs=renderer.inputs,
        )

    views, proposals = [], []
    for key in listed:
        # Only the inventory rows are kept, so a full cohort never stays in memory.
        view_row, proposal_rows = _inventory_rows(key, load(key))
        views.append(view_row)
        proposals.extend(proposal_rows)
    sample = select_parity_sample(views, proposals, planned_scenes=planned)
    bound = {
        "schema": "renderer_parity_evidence",
        "scope": selection.scope,
        "specification_fingerprint": specification_fingerprint,
        "renderer_identity": dict(selection.identity),
        "comparison_code": packaged_hashes(COMPARISON_CODE),
        "selection": sample,
    }
    path = Path(path)
    if not path.exists():
        comparisons = [
            _compare(key, load(key.rsplit("|", 1)[0]), renderer)
            for key in sample["candidate_keys"]
        ]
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


def _inventory_rows(key: str, scene: InferenceView) -> tuple[dict, list[dict]]:
    """Describe one view and its proposals without labels, scores or renders."""

    admitted = camera_is_admitted(scene)
    view = {
        "view_key": key,
        "view_status": "admitted" if admitted else "excluded",
        "n_proposals": len(scene.predictions_world) if admitted else None,
    }
    proposals = [
        {
            "candidate_key": f"{key}|{item.index0}",
            "view_key": key,
            "candidate_index0": item.index0,
            "valid_transform": bool(item.check.valid),
            "transform_reasons": list(item.check.reasons),
        }
        for item in (scene.predictions_world if admitted else ())
    ]
    return view, proposals


def _compare(key: str, scene: InferenceView, renderer: ActiveRenderer) -> dict[str, object]:
    index = key.rsplit("|", 1)[1]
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

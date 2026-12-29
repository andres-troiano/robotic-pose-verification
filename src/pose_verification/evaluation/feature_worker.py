"""Process worker for one isolated feature view."""

from __future__ import annotations

from pose_verification.thread_limits import apply_thread_limits

apply_thread_limits()

from pathlib import Path
import os
import time

from pose_verification.datasets.category_plan import ScopeError, category_plan
from pose_verification.datasets.inference_view import (
    inference_paths,
    load_view_inference,
)
from pose_verification.datasets.robi_inventory import ViewSpec, shard_dir
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.evidence_cache import encode_candidate_map, verify_cached_candidate
from pose_verification.evaluation.feature_store import (
    feature_input_hashes,
    require_verified_unit,
    write_feature_shard,
)
from pose_verification.evaluation.isolated_features import (
    ViewFeatures,
    excluded_view_features,
    iter_view_candidates,
    reconstruct_view_features,
    release_candidate_arrays,
    release_view_arrays,
)
from pose_verification.evaluation.observer_evidence import (
    observer_record_path,
    verify_observer_record,
    write_observer_record,
)
from pose_verification.evaluation.renderer_dispatch import ActiveRenderer, RendererSelection
from pose_verification.evaluation.support import SupportScore
from pose_verification.geometry.camera import CameraIntrinsics
from pose_verification.geometry.mesh import TriangleMesh
from pose_verification.preprocessing.storage import IntegrityError
from pose_verification.preprocessing.worker import peak_rss_bytes
from pose_verification.rendering.compare import neighbour_support_scores
from pose_verification.rendering.compiled import CompiledDepthLibrary
from pose_verification.rendering.observer import CandidateObserver

_WORKER: dict[str, object] = {}


def init_worker(
    meshes: dict[str, TriangleMesh],
    intrinsics: CameraIntrinsics | None,
    library_path: str | None,
    observer_dir: str | None,
    provenance: dict[str, object] | None = None,
    renderer: RendererSelection | None = None,
) -> None:
    apply_thread_limits()
    _WORKER.clear()
    selection = renderer or RendererSelection()
    if selection.compiled and library_path:
        raise ValueError("the compiled renderer cannot also be observed as a candidate")
    plan = category_plan(selection.scope)
    if plan.reserved and (meshes or intrinsics is not None or library_path):
        raise ScopeError("reserved categories take their mesh and camera from the fixture")
    _WORKER["plan"] = plan
    _WORKER["renderer"] = ActiveRenderer(selection)
    _WORKER["meshes"] = meshes
    _WORKER["intrinsics"] = intrinsics
    _WORKER["observer"] = CandidateObserver(
        None if not library_path else CompiledDepthLibrary(Path(library_path))
    )
    _WORKER["observer_dir"] = observer_dir
    _WORKER["provenance"] = dict(provenance or {})


def process_view(task: dict) -> dict:
    """Reconstruct one view, optionally observe the candidate, and publish a shard."""

    started = time.perf_counter()
    root = Path(task["root"])
    shards_dir = Path(task["shards_dir"])
    plan = _WORKER["plan"]
    view = plan.parse_view_key(task["view_key"])
    paths = inference_paths(root, view, plan=plan)
    renderer: ActiveRenderer = _WORKER["renderer"]
    renderer.authorize_inputs(root, paths)
    hashes = feature_input_hashes(paths)
    renderer.check_inputs(root, paths, hashes)
    calls_before = renderer.native_calls
    shard = shard_dir(shards_dir, view)
    resume = bool(task.get("resume"))
    observer_required = bool(_WORKER.get("observer") and getattr(_WORKER.get("observer"), "enabled", False))
    observer_path = _observer_path(view)
    provenance = dict(_WORKER.get("provenance") or {})
    if resume:
        status = require_verified_unit(
            shard,
            view_key=view.view_key,
            inputs=hashes,
            renderer=renderer.identity,
        )
        if status in {"complete", "excluded"}:
            reused = _reuse_verified_view(
                shard=shard,
                view=view,
                status=status,
                observer_required=observer_required,
                observer_path=observer_path,
                provenance=provenance,
                started=started,
            )
            if reused is not None:
                return reused

    meshes = _WORKER.get("meshes") or {}
    mesh = meshes.get(view.category)
    scene = load_view_inference(
        root,
        view,
        mesh=mesh,
        intrinsics=_WORKER.get("intrinsics"),
        view_listed=True,
        plan=plan,
        inputs=renderer.inputs,
    )
    render_started = time.perf_counter()
    excluded = excluded_view_features(scene)
    observations: list[dict[str, object]] = []
    encoded_maps = []
    candidates = []
    skipped_total = 0
    candidate_s = 0.0
    first_failure = None
    n_compared = 0
    n_mismatch = 0
    observer = _WORKER.get("observer")
    if excluded is not None:
        features = excluded
        render_s = time.perf_counter() - render_started
    else:
        for item in iter_view_candidates(scene, render_fn=renderer.render):
            skipped_total += int(item.skipped_nonpositive_triangles or 0)
            if (
                item.valid_transform
                and item.rendered is not None
                and isinstance(observer, CandidateObserver)
                and observer.enabled
            ):
                observe_started = time.perf_counter()
                observation = observer.observe(
                    candidate_key=item.candidate_key,
                    mesh=scene.mesh,
                    object_to_camera=item.object_to_camera_matrix,
                    intrinsics=scene.intrinsics,
                    measured=scene.depth,
                    reference=item.rendered,
                    reference_support=_stored_support(item),
                    reference_maps=item.evidence,
                    reference_neighbour_support=neighbour_support_scores(
                        scene.depth, item.rendered
                    ),
                )
                candidate_s += time.perf_counter() - observe_started
                if observation is not None:
                    n_compared += 1
                    observations.append(_observation_payload(observation))
                    if not observation.equivalent:
                        n_mismatch += 1
                        if first_failure is None:
                            first_failure = observation.first_divergence or {
                                "candidate_key": item.candidate_key,
                                "stage": "compare",
                            }
            if item.valid_transform:
                encoded_maps.append(_encode_candidate(item, scene.depth.depth_mm.shape))
            else:
                encoded_maps.append(
                    encode_candidate_map(
                        candidate_key=item.candidate_key,
                        evidence=None,
                        native_shape=scene.depth.depth_mm.shape,
                        valid_transform=False,
                    )
                )
            item.rendered = None
            release_candidate_arrays(item)
            candidates.append(item)
        render_s = time.perf_counter() - render_started - candidate_s
        features = ViewFeatures(
            view_key=scene.view_key,
            admitted=True,
            exclusion_reason=None,
            exclusion_details=None,
            candidates=candidates,
            native_shape=scene.depth.depth_mm.shape,
            skipped_nonpositive_triangles=skipped_total,
        )
        if observer_required and observer_path is not None:
            write_observer_record(
                observer_path,
                view_key=view.view_key,
                observations=observations,
                provenance=provenance,
            )

    n_proposals = features.n_proposals
    n_valid = features.n_valid
    admitted = features.admitted
    native_calls = renderer.native_calls - calls_before
    if native_calls != (n_valid if renderer.compiled else 0):
        raise IntegrityError(f"native calls do not match the valid proposals of {view.view_key}")
    write_feature_shard(
        shard,
        features,
        inputs=hashes,
        fault=task.get("fault"),
        maps=None if not admitted else encoded_maps,
        renderer=renderer.identity,
    )
    release_view_arrays(features)
    return {
        "view_key": view.view_key,
        "status": "complete" if admitted else "excluded",
        "reused": False,
        "n_proposals": n_proposals,
        "n_valid": n_valid,
        "n_compared": n_compared,
        "n_mismatch": n_mismatch,
        "native_calls": native_calls,
        "render_s": render_s,
        "candidate_s": candidate_s,
        "elapsed_s": time.perf_counter() - started,
        "peak_rss_bytes": peak_rss_bytes(),
        "first_failure": first_failure,
        "pid": os.getpid(),
        "category": view.category,
        "scene": view.scene,
    }


def _reuse_verified_view(
    *,
    shard: Path,
    view: ViewSpec,
    status: str,
    observer_required: bool,
    observer_path: Path | None,
    provenance: dict[str, object],
    started: float,
) -> dict | None:
    n_proposals = 0
    n_valid = 0
    n_compared = 0
    n_mismatch = 0
    first_failure = None
    expected_keys: list[str] = []
    if status == "complete":
        rows = read_csv(shard / "candidates.csv")
        n_proposals = len(rows)
        n_valid = sum(row.get("valid_transform") == "True" for row in rows)
        expected_keys = [
            str(row["candidate_key"])
            for row in rows
            if row.get("valid_transform") == "True"
        ]
    if observer_required and status == "complete":
        if observer_path is None or not observer_path.is_file():
            return None
        verified = verify_observer_record(
            observer_path,
            view_key=view.view_key,
            expected_candidate_keys=expected_keys,
            provenance=provenance,
        )
        n_compared = int(verified["n_compared"])
        n_mismatch = int(verified["n_mismatch"])
        first_failure = verified["first_failure"]
    return {
        "view_key": view.view_key,
        "status": status,
        "reused": True,
        "n_proposals": n_proposals,
        "n_valid": n_valid,
        "n_compared": n_compared,
        "n_mismatch": n_mismatch,
        "elapsed_s": time.perf_counter() - started,
        "peak_rss_bytes": peak_rss_bytes(),
        "first_failure": first_failure,
        "category": view.category,
        "scene": view.scene,
    }


def _encode_candidate(item, native_shape: tuple[int, int]):
    cached = encode_candidate_map(
        candidate_key=item.candidate_key,
        evidence=item.evidence,
        native_shape=native_shape,
        valid_transform=item.valid_transform,
    )
    support_counts = {
        "silhouette_pixels": int(item.silhouette_pixels or 0),
        "agreement": int(item.agreement or 0),
        "nearer": int(item.nearer or 0),
        "farther": int(item.farther or 0),
        "missing": int(item.missing or 0),
    }
    verify_cached_candidate(cached, item.evidence, support_counts)
    return cached


def _stored_support(item) -> SupportScore:
    return SupportScore(
        silhouette_pixels=int(item.silhouette_pixels or 0),
        agreement=int(item.agreement or 0),
        nearer=int(item.nearer or 0),
        farther=int(item.farther or 0),
        missing=int(item.missing or 0),
        score=float(item.support or 0.0),
        eligible=bool(item.eligible),
    )


def _observation_payload(observation) -> dict[str, object]:
    return {
        "candidate_key": observation.candidate_key,
        "equivalent": observation.equivalent,
        "render": observation.render,
        "first_divergence": observation.first_divergence,
        "downstream_equal": bool(
            observation.downstream
            and observation.downstream.get("support_equal")
            and observation.downstream.get("eligibility_equal")
            and observation.downstream.get("tensor_equal") in (True, None)
        ),
    }


def _observer_path(view: ViewSpec) -> Path | None:
    observer_dir = _WORKER.get("observer_dir")
    if not observer_dir:
        return None
    return observer_record_path(Path(str(observer_dir)), view.view_key)


def view_task(
    *,
    root: Path,
    shards_dir: Path,
    view: ViewSpec,
    resume: bool,
    fault: str | None = None,
) -> dict:
    return {
        "root": str(root),
        "shards_dir": str(shards_dir),
        "view_key": view.view_key,
        "resume": resume,
        "fault": fault,
    }


# Kept for unit tests that reconstruct a whole view without the worker pool.
__all__ = [
    "init_worker",
    "process_view",
    "view_task",
    "reconstruct_view_features",
    "IntegrityError",
]

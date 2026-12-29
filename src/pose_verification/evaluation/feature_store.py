"""Atomic feature shards and a label-free cohort."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import shutil
from pathlib import Path

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, CategoryPlan
from pose_verification.datasets.cohort import COHORT_SCHEMA, cohort_fingerprint
from pose_verification.datasets.inference_view import INFERENCE_INPUT_NAMES
from pose_verification.datasets.robi_inventory import ViewSpec, shard_dir
from pose_verification.evaluation.development import read_csv, write_csv
from pose_verification.evaluation.eligibility import fitting_eligible_keys
from pose_verification.evaluation.evidence_cache import write_view_cache
from pose_verification.evaluation.isolated_features import ViewFeatures, encode_view_maps
from pose_verification.evaluation.renderer_dispatch import PYTHON_IDENTITY
from pose_verification.evaluation.shards import SHARD_SCHEMA, input_hashes
from pose_verification.geometry.transforms import (
    CAMERA_POLICY_GRAM,
    PPF_POLICY_ORIENTED,
    camera_policy_record,
)
from pose_verification.preprocessing.storage import IntegrityError

FEATURE_OUTPUTS = (
    "candidates.csv",
    "manifest.json",
    "evidence.npz",
    "evidence.json",
)
COMPLETE_FILE = "COMPLETE.json"
EXCLUDED_FILE = "EXCLUDED.json"
FULL_COVERAGE = "every listed view of the requested inventory"
BOUNDED_COVERAGE = "bounded rehearsal; never a full cohort"
FAULT_PARTIAL = "partial"
FAULT_UNACKNOWLEDGED = "unacknowledged"


def feature_input_hashes(paths: Mapping[str, Path]) -> dict[str, str]:
    missing = [name for name in INFERENCE_INPUT_NAMES if name not in paths]
    if missing:
        raise IntegrityError(f"feature inputs are missing {missing}")
    forbidden = [name for name in paths if name not in INFERENCE_INPUT_NAMES]
    if forbidden:
        raise IntegrityError(f"feature inputs include non-inference files: {forbidden}")
    return input_hashes(dict(paths))


def write_feature_shard(
    shard: Path,
    features: ViewFeatures,
    *,
    inputs: Mapping[str, str],
    camera_policy: str = CAMERA_POLICY_GRAM,
    fault: str | None = None,
    maps: list | None = None,
    renderer: Mapping[str, str] = PYTHON_IDENTITY,
) -> dict[str, object]:
    """Validate and publish one feature shard. Incomplete writes are not marked complete."""

    shard = Path(shard)
    if shard.exists():
        shutil.rmtree(shard)
    staging = shard.with_name(shard.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        if not features.admitted:
            payload = {
                "schema": "feature_exclusion_v1",
                "view_key": features.view_key,
                "reason": features.exclusion_reason,
                "details": features.exclusion_details,
                "inputs": dict(inputs),
                "renderer_identity": dict(renderer),
            }
            _write_json(staging / EXCLUDED_FILE, payload)
            _publish_dir(staging, shard)
            return payload

        rows = [item.ledger_row() for item in features.candidates]
        write_csv(staging / "candidates.csv", rows)
        maps = encode_view_maps(features) if maps is None else maps
        write_view_cache(
            staging / "evidence.npz",
            maps,
            native_shape=features.native_shape,
        )
        manifest = {
            "schema": "isolated_feature_view_v1",
            "view_key": features.view_key,
            "camera_policy": camera_policy_record(camera_policy),
            "ppf_policy": PPF_POLICY_ORIENTED,
            "diagnostics": "lean",
            "n_predictions": features.n_proposals,
            "n_valid_predictions": features.n_valid,
            "n_fitting_eligible": features.n_fitting,
            "empty_predictions": features.n_proposals == 0,
            "skipped_nonpositive_triangles": features.skipped_nonpositive_triangles,
            "inputs": dict(inputs),
            "renderer": renderer["implementation"],
            "renderer_identity": dict(renderer),
        }
        _write_json(staging / "manifest.json", manifest)
        if fault == FAULT_PARTIAL:
            raise InterruptedError(f"partial write injected for {features.view_key}")
        marker = _completion_marker(
            staging,
            view_key=features.view_key,
            inputs=dict(inputs),
            camera_policy=camera_policy,
            renderer=renderer,
        )
        if fault == FAULT_UNACKNOWLEDGED:
            _publish_dir(staging, shard)
            raise InterruptedError(f"lost acknowledgment injected for {features.view_key}")
        _publish_dir(staging, shard)
        return marker
    except Exception:
        if staging.exists() and fault != FAULT_UNACKNOWLEDGED:
            shutil.rmtree(staging, ignore_errors=True)
        raise


def shard_is_complete(
    shard: Path,
    *,
    view_key: str,
    inputs: Mapping[str, str],
    camera_policy: str = CAMERA_POLICY_GRAM,
    renderer: Mapping[str, str] = PYTHON_IDENTITY,
) -> bool:
    marker_path = Path(shard) / COMPLETE_FILE
    if not marker_path.is_file():
        return False
    payload = json.loads(marker_path.read_text(encoding="utf-8"))
    if payload.get("schema") != SHARD_SCHEMA:
        return False
    if payload.get("view_key") != view_key:
        return False
    if payload.get("ppf_policy") != PPF_POLICY_ORIENTED or payload.get("diagnostics") != "lean":
        return False
    if payload.get("camera_policy") != camera_policy:
        return False
    if payload.get("inputs") != dict(inputs):
        return False
    if payload.get("renderer_identity") != dict(renderer):
        return False
    outputs = payload.get("outputs", {})
    if set(outputs) != set(FEATURE_OUTPUTS):
        return False
    for name in FEATURE_OUTPUTS:
        path = Path(shard) / name
        if not path.is_file() or outputs.get(name) != sha256_file(path):
            return False
    manifest = json.loads((Path(shard) / "manifest.json").read_text(encoding="utf-8"))
    return manifest.get("renderer_identity") == dict(renderer)


def shard_is_excluded(
    shard: Path,
    *,
    view_key: str,
    inputs: Mapping[str, str],
    renderer: Mapping[str, str] = PYTHON_IDENTITY,
) -> bool:
    marker = Path(shard) / EXCLUDED_FILE
    if not marker.is_file():
        return False
    payload = json.loads(marker.read_text(encoding="utf-8"))
    return (
        payload.get("schema") == "feature_exclusion_v1"
        and payload.get("view_key") == view_key
        and payload.get("inputs") == dict(inputs)
        and payload.get("reason") == "invalid_camera"
        and payload.get("renderer_identity") == dict(renderer)
    )


def require_verified_unit(
    shard: Path,
    *,
    view_key: str,
    inputs: Mapping[str, str],
    camera_policy: str = CAMERA_POLICY_GRAM,
    renderer: Mapping[str, str] = PYTHON_IDENTITY,
) -> str:
    if shard_is_complete(
        shard, view_key=view_key, inputs=inputs, camera_policy=camera_policy, renderer=renderer
    ):
        return "complete"
    if shard_is_excluded(shard, view_key=view_key, inputs=inputs, renderer=renderer):
        return "excluded"
    if Path(shard).exists():
        raise IntegrityError(f"stale, conflicting or corrupt feature shard for {view_key}")
    return "missing"


def require_one_renderer(
    shards_dir: Path, inventory: Sequence[ViewSpec], renderer: Mapping[str, str]
) -> int:
    """Check every published shard before any is reused, and return how many exist."""

    published = 0
    for view in inventory:
        shard = shard_dir(shards_dir, view)
        for name in (COMPLETE_FILE, EXCLUDED_FILE):
            marker = shard / name
            if not marker.is_file():
                continue
            published += 1
            payload = json.loads(marker.read_text(encoding="utf-8"))
            if payload.get("renderer_identity") != dict(renderer):
                raise IntegrityError(
                    f"feature shard has a missing or different renderer identity: {view.view_key}"
                )
    return published


def require_full_cohort(cohort_dir: Path) -> None:
    """Refuse the cohort of a bounded rehearsal wherever a complete one is expected."""

    manifest = json.loads((Path(cohort_dir) / "cohort_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("coverage") == BOUNDED_COVERAGE:
        raise IntegrityError(f"{cohort_dir} is a bounded rehearsal, not a full cohort")


def require_cohort_sources(
    cohort_dir: Path,
    shards_dir: Path,
    inventory: Sequence[ViewSpec],
    renderer: Mapping[str, str],
    *,
    plan: CategoryPlan = DEVELOPMENT_PLAN,
) -> None:
    """Check that a stored cohort still describes the current shards and renderer."""

    cohort_dir = Path(cohort_dir)
    manifest = json.loads((cohort_dir / "cohort_manifest.json").read_text(encoding="utf-8"))
    sources = json.loads((cohort_dir / "view_sources.json").read_text(encoding="utf-8"))
    plan.require_record(manifest)
    if manifest.get("renderer_identity") != dict(renderer):
        raise IntegrityError("stored cohort has a missing or different renderer identity")
    listed = [view.view_key for view in inventory]
    if list(sources) != manifest["admitted_view_keys"] or sorted(listed) != sorted(
        [*manifest["admitted_view_keys"], *manifest["excluded_view_keys"]]
    ):
        raise IntegrityError("stored cohort covers other views")
    for view in inventory:
        shard = shard_dir(shards_dir, view)
        record = sources.get(view.view_key)
        if record is None:
            if not (shard / EXCLUDED_FILE).is_file():
                raise IntegrityError(f"stored cohort differs from its shard: {view.view_key}")
            continue
        marker = shard / COMPLETE_FILE
        if (
            not marker.is_file()
            or sha256_file(marker) != record["outputs_sha256"]
            or not shard_is_complete(
                shard, view_key=view.view_key, inputs=record["inputs"], renderer=renderer
            )
        ):
            raise IntegrityError(f"stored cohort differs from its shard: {view.view_key}")


def assemble_feature_cohort(
    *,
    output_dir: Path,
    shards_dir: Path,
    inventory: Sequence[ViewSpec],
    camera_policy: str = CAMERA_POLICY_GRAM,
    renderer: Mapping[str, str] = PYTHON_IDENTITY,
    coverage: str = FULL_COVERAGE,
    plan: CategoryPlan = DEVELOPMENT_PLAN,
) -> dict[str, object]:
    """Publish a label-free cohort that the existing preprocessing bundle can read."""

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise IntegrityError(f"refusing to overwrite feature cohort {output_dir}")
    for view in inventory:
        plan.require_category(view.category)
    require_one_renderer(shards_dir, inventory, renderer)
    output_dir.mkdir(parents=True, exist_ok=True)

    admitted: list[str] = []
    excluded: list[str] = []
    empty_views: list[str] = []
    sources: dict[str, dict[str, object]] = {}
    candidate_rows: list[dict[str, str]] = []
    cache_status: dict[str, str] = {}
    for view in inventory:
        shard = shard_dir(shards_dir, view)
        excluded_marker = shard / EXCLUDED_FILE
        if excluded_marker.is_file():
            excluded.append(view.view_key)
            continue
        if not shard_is_complete(
            shard,
            view_key=view.view_key,
            inputs=json.loads((shard / COMPLETE_FILE).read_text(encoding="utf-8"))["inputs"],
            camera_policy=camera_policy,
            renderer=renderer,
        ):
            raise IntegrityError(f"feature shard is incomplete: {view.view_key}")
        marker = json.loads((shard / COMPLETE_FILE).read_text(encoding="utf-8"))
        admitted.append(view.view_key)
        sources[view.view_key] = {
            "shard": str(shard),
            "inputs": marker["inputs"],
            "outputs_sha256": sha256_file(shard / COMPLETE_FILE),
        }
        rows = read_csv(shard / "candidates.csv")
        if not rows:
            empty_views.append(view.view_key)
        candidate_rows.extend(rows)
        from pose_verification.evaluation.evidence_cache import read_view_cache

        cache_status.update(
            {item.candidate_key: item.status for item in read_view_cache(shard / "evidence.npz")}
        )

    fitting = fitting_eligible_keys(candidate_rows, cache_status)
    fingerprint = cohort_fingerprint(
        camera_policy=camera_policy,
        admitted_keys=admitted,
        excluded_keys=excluded,
        fitting_keys=fitting,
        source_hashes={key: str(record["outputs_sha256"]) for key, record in sources.items()},
    )
    manifest = {
        "schema": COHORT_SCHEMA,
        **plan.record,
        "camera_policy": camera_policy_record(camera_policy),
        "ppf_policy": PPF_POLICY_ORIENTED,
        "annotation_policy": "strict",
        "labels_present": False,
        "coverage": coverage,
        "renderer_identity": dict(renderer),
        "n_listed_views": len(inventory),
        "n_admitted_views": len(admitted),
        "n_excluded_views": len(excluded),
        "n_candidates": len(candidate_rows),
        "n_fitting_keys": len(fitting),
        "admitted_view_keys": admitted,
        "excluded_view_keys": excluded,
        "empty_view_keys": empty_views,
        "fingerprint": fingerprint,
    }
    _write_json(output_dir / "cohort_manifest.json", manifest)
    _write_json(output_dir / "view_sources.json", sources)
    _write_json(output_dir / "fitting_eligible_index.json", {"keys": fitting})
    write_csv(output_dir / "candidates.csv", candidate_rows)
    write_csv(
        output_dir / "views.csv",
        [
            {
                "view_key": view.view_key,
                "category": view.category,
                "scene": view.scene,
                "view": view.view,
                "n_candidates": sum(1 for row in candidate_rows if row["view_key"] == view.view_key),
                "empty": str(view.view_key in empty_views),
            }
            for view in inventory
            if view.view_key in set(admitted)
        ],
    )
    return manifest


def _completion_marker(
    shard: Path,
    *,
    view_key: str,
    inputs: dict[str, str],
    camera_policy: str,
    renderer: Mapping[str, str],
) -> dict[str, object]:
    outputs = {}
    for name in FEATURE_OUTPUTS:
        path = shard / name
        if not path.is_file():
            raise FileNotFoundError(f"cannot complete shard {view_key}: missing {name}")
        outputs[name] = sha256_file(path)
    payload = {
        "schema": SHARD_SCHEMA,
        "view_key": view_key,
        "ppf_policy": PPF_POLICY_ORIENTED,
        "camera_policy": camera_policy,
        "diagnostics": "lean",
        "inputs": inputs,
        "outputs": outputs,
        "renderer_identity": dict(renderer),
        "feature_only": True,
    }
    tmp = shard / "COMPLETE.part"
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(shard / COMPLETE_FILE)
    return payload


def _publish_dir(staging: Path, target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    staging.replace(target)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value))

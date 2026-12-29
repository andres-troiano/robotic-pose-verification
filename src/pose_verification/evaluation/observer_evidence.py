"""Verify stored candidate-observer evidence and its provenance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

from pose_verification.datasets.archives import sha256_file
from pose_verification.preprocessing.storage import IntegrityError

OBSERVER_SCHEMA = "candidate_observation_v1"
OBSERVATION_FIELDS = (
    "candidate_key",
    "equivalent",
    "render",
    "first_divergence",
    "downstream_equal",
)
RENDER_FIELDS = (
    "shape_match",
    "dtype_match",
    "silhouette_match",
    "background_match",
    "depth_exact",
    "max_abs_finite_error_mm",
    "n_depth_mismatches",
    "n_silhouette_mismatches",
    "skipped_match",
    "reference_dtype",
    "candidate_dtype",
    "reference_shape",
    "candidate_shape",
)


def observer_record_path(observer_dir: Path, view_key: str) -> Path:
    category, scene, _sensor, _generator, view = view_key.split("|")
    return Path(observer_dir) / category / f"scene_{scene}" / f"view_{view}.json"


def write_observer_record(
    path: Path,
    *,
    view_key: str,
    observations: Sequence[Mapping[str, object]],
    provenance: Mapping[str, object],
) -> dict[str, object]:
    payload = {
        "schema": OBSERVER_SCHEMA,
        "view_key": view_key,
        "n_compared": len(observations),
        "provenance": dict(provenance),
        "observations": list(observations),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def verify_observer_record(
    path: Path,
    *,
    view_key: str,
    expected_candidate_keys: Sequence[str],
    provenance: Mapping[str, object],
) -> dict[str, object]:
    if not Path(path).is_file():
        raise IntegrityError(f"observer evidence is missing for {view_key}")
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IntegrityError(f"observer evidence is not valid JSON for {view_key}") from exc
    if not isinstance(payload, dict):
        raise IntegrityError(f"observer evidence lacks provenance for {view_key}")
    if payload.get("schema") != OBSERVER_SCHEMA:
        raise IntegrityError(f"observer evidence schema mismatch for {view_key}")
    if payload.get("view_key") != view_key:
        raise IntegrityError(f"observer evidence view key mismatch for {view_key}")
    stored = payload.get("provenance")
    if not isinstance(stored, dict):
        raise IntegrityError(f"observer evidence provenance is missing for {view_key}")
    for field, expected in provenance.items():
        if stored.get(field) != expected:
            raise IntegrityError(f"observer provenance differs on {field} for {view_key}")
    observations = payload.get("observations")
    if not isinstance(observations, list):
        raise IntegrityError(f"observer observations are missing for {view_key}")
    if payload.get("n_compared") != len(observations):
        raise IntegrityError(f"observer comparison count mismatch for {view_key}")
    keys = []
    n_mismatch = 0
    first_failure = None
    for item in observations:
        if not isinstance(item, dict):
            raise IntegrityError(f"observer observation is incomplete for {view_key}")
        missing = [name for name in OBSERVATION_FIELDS if name not in item]
        if missing:
            raise IntegrityError(
                f"observer observation is missing {missing[0]} for {view_key}"
            )
        render = item.get("render")
        if not isinstance(render, dict) or any(name not in render for name in RENDER_FIELDS):
            raise IntegrityError(f"observer render comparison is incomplete for {view_key}")
        if not isinstance(item.get("equivalent"), bool):
            raise IntegrityError(f"observer equivalent flag is invalid for {view_key}")
        keys.append(item["candidate_key"])
        if not item["equivalent"]:
            n_mismatch += 1
            if first_failure is None:
                first_failure = item.get("first_divergence") or {
                    "candidate_key": item["candidate_key"],
                    "stage": "compare",
                }
    if keys != list(expected_candidate_keys):
        raise IntegrityError(f"observer candidate keys differ from the shard for {view_key}")
    return {
        "n_compared": len(observations),
        "n_mismatch": n_mismatch,
        "first_failure": first_failure,
        "sha256": sha256_file(path),
    }

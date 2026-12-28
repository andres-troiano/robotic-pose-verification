"""Verified cache of pooled signed evidence tensors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path

import numpy as np

from pose_verification.datasets.cohort import load_cache_status, load_model_tables
from pose_verification.evaluation.eligibility import candidate_is_fitting_eligible
from pose_verification.evaluation.evidence_cache import read_view_cache, restore_native_maps
from pose_verification.models.spatial_maps import (
    POOLED_SIZE,
    SIGNED_CHANNELS,
    pooled_signed_tensor,
    preprocessing_fingerprint,
)

CACHE_SCHEMA = "signed_spatial_cache_v1"


def cache_paths(cache_dir: Path) -> dict[str, Path]:
    return {
        "index": cache_dir / "index.json",
        "tensors": cache_dir / "signed_tensors.npy",
    }


def build_signed_spatial_cache(
    *,
    cohort_dir: Path,
    cache_dir: Path,
    camera_policy: str,
) -> dict[str, object]:
    manifest, candidates, views = load_model_tables(cohort_dir, camera_policy=camera_policy)
    del views
    cache_status = load_cache_status(cohort_dir, candidates)
    sources = json.loads((cohort_dir / "view_sources.json").read_text(encoding="utf-8"))
    fitting_keys = [
        row["candidate_key"]
        for row in candidates
        if candidate_is_fitting_eligible(row, cache_status.get(row["candidate_key"]))
    ]
    if len(fitting_keys) != len(set(fitting_keys)):
        raise ValueError("fitting keys are not unique")
    fingerprint = preprocessing_fingerprint()
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = cache_paths(cache_dir)
    tensors = np.lib.format.open_memmap(
        paths["tensors"],
        mode="w+",
        dtype=np.float32,
        shape=(len(fitting_keys), SIGNED_CHANNELS, POOLED_SIZE, POOLED_SIZE),
    )
    by_view: dict[str, list[str]] = {}
    for row in candidates:
        if row["candidate_key"] in set(fitting_keys):
            by_view.setdefault(row["view_key"], []).append(row["candidate_key"])
    index_of = {key: position for position, key in enumerate(fitting_keys)}
    identities = {}
    peak_maps = 0
    for view_key, keys in by_view.items():
        shard = Path(str(sources[view_key]["shard"]))
        cached = {item.candidate_key: item for item in read_view_cache(shard / "evidence.npz")}
        peak_maps = max(peak_maps, len(cached))
        for key in keys:
            item = cached[key]
            maps = restore_native_maps(item)
            tensor = pooled_signed_tensor(maps)
            tensors[index_of[key]] = tensor
            identities[key] = {
                "view_key": view_key,
                "status": item.status,
                "native_sha256": _maps_sha256(maps),
                "tensor_sha256": _array_sha256(tensor),
            }
    tensors.flush()
    payload = {
        "schema": CACHE_SCHEMA,
        "cohort_fingerprint": manifest["fingerprint"],
        "preprocessing_fingerprint": fingerprint,
        "camera_policy": camera_policy,
        "n_keys": len(fitting_keys),
        "keys": fitting_keys,
        "shape": [len(fitting_keys), SIGNED_CHANNELS, POOLED_SIZE, POOLED_SIZE],
        "dtype": "float32",
        "identities": identities,
        "peak_view_maps": peak_maps,
        "tensor_bytes": int(paths["tensors"].stat().st_size),
    }
    paths["index"].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_signed_spatial_cache(
    *,
    cache_dir: Path,
    cohort_dir: Path,
    camera_policy: str,
    expected_keys: Sequence[str] | None = None,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    paths = cache_paths(cache_dir)
    if not paths["index"].is_file() or not paths["tensors"].is_file():
        raise ValueError(f"signed spatial cache is incomplete: {cache_dir}")
    index = json.loads(paths["index"].read_text(encoding="utf-8"))
    if index.get("schema") != CACHE_SCHEMA:
        raise ValueError("unexpected signed spatial cache schema")
    manifest, candidates, _views = load_model_tables(cohort_dir, camera_policy=camera_policy)
    if index.get("cohort_fingerprint") != manifest["fingerprint"]:
        raise ValueError("signed spatial cache cohort fingerprint is stale")
    if index.get("preprocessing_fingerprint") != preprocessing_fingerprint():
        raise ValueError("signed spatial cache preprocessing fingerprint is stale")
    if index.get("camera_policy") != camera_policy:
        raise ValueError("signed spatial cache camera policy does not match")
    keys = list(index["keys"])
    if expected_keys is not None and keys != list(expected_keys):
        raise ValueError("signed spatial cache keys do not match the fitting index")
    cache_status = load_cache_status(cohort_dir, candidates)
    fitting_keys = [
        row["candidate_key"]
        for row in candidates
        if candidate_is_fitting_eligible(row, cache_status.get(row["candidate_key"]))
    ]
    if keys != fitting_keys:
        raise ValueError("signed spatial cache is missing fitting keys or contains extras")
    tensors = np.load(paths["tensors"], mmap_mode="r")
    if tuple(tensors.shape) != (len(keys), SIGNED_CHANNELS, POOLED_SIZE, POOLED_SIZE):
        raise ValueError("signed spatial cache tensor shape is incomplete")
    identities = index["identities"]
    sources = json.loads((cohort_dir / "view_sources.json").read_text(encoding="utf-8"))
    by_view: dict[str, list[str]] = {}
    for row in candidates:
        if row["candidate_key"] in set(keys):
            by_view.setdefault(row["view_key"], []).append(row["candidate_key"])
    signed: dict[str, np.ndarray] = {}
    for position, key in enumerate(keys):
        tensor = np.array(tensors[position], dtype=np.float32, copy=True)
        if _array_sha256(tensor) != identities[key]["tensor_sha256"]:
            raise ValueError(f"cached tensor identity mismatch for {key}")
        signed[key] = tensor
    for view_key, view_keys in by_view.items():
        shard = Path(str(sources[view_key]["shard"]))
        cached = {item.candidate_key: item for item in read_view_cache(shard / "evidence.npz")}
        for key in view_keys:
            maps = restore_native_maps(cached[key])
            if _maps_sha256(maps) != identities[key]["native_sha256"]:
                raise ValueError(f"cached source identity mismatch for {key}")
    return index, signed


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _maps_sha256(maps: Mapping[str, np.ndarray]) -> str:
    hasher = hashlib.sha256()
    for name in ("silhouette", "agreement", "nearer", "farther", "missing"):
        hasher.update(name.encode("utf-8"))
        hasher.update(np.ascontiguousarray(maps[name]).tobytes())
    return hasher.hexdigest()

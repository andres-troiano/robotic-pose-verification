"""Bounded read-only access to a verified signed spatial cache."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.cohort import load_cohort_manifest
from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.eligibility import (
    candidate_is_fitting_eligible,
    fitting_eligible_keys,
)
from pose_verification.evaluation.evidence_cache import (
    counts_from_maps,
    read_view_cache,
    restore_native_maps,
)
from pose_verification.models.spatial_cache import (
    CACHE_SCHEMA,
    _array_sha256,
    _maps_sha256,
    cache_paths,
)
from pose_verification.models.spatial_maps import (
    POOLED_SIZE,
    SIGNED_CHANNELS,
    preprocessing_fingerprint,
)

RECEIPT_SCHEMA = "signed_cache_receipt_v1"


class SignedTensorMapping(Mapping[str, np.ndarray]):
    """Read-only mapping that materializes one signed tensor per access."""

    def __init__(
        self,
        tensors: np.ndarray | JoinedTensors,
        positions: Mapping[str, int],
        keys: Sequence[str],
    ) -> None:
        self._tensors = tensors
        self._positions = dict(positions)
        self._keys = tuple(keys)
        self._keyset = frozenset(self._keys)
        missing = [key for key in self._keys if key not in self._positions]
        if missing:
            raise ValueError(f"cache is missing {len(missing)} requested keys")
        if len(self._keys) != len(self._keyset):
            raise ValueError("requested keys must be unique")

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._keyset:
            raise KeyError(key)
        tensor = np.array(self._tensors[self._positions[key]], dtype=np.float32, copy=True)
        tensor.setflags(write=False)
        return tensor

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: object) -> bool:
        return key in self._keyset

    def subset(self, keys: Sequence[str]) -> SignedTensorMapping:
        requested = tuple(keys)
        unknown = [key for key in requested if key not in self._keyset]
        if unknown:
            raise ValueError("subset keys must belong to this mapping")
        return SignedTensorMapping(self._tensors, self._positions, requested)


class JoinedTensors:
    """Index several memory-mapped arrays as one, without copying any of them."""

    def __init__(self, parts: Sequence[np.ndarray]) -> None:
        self._parts = tuple(parts)
        self._starts = [0]
        for part in self._parts:
            self._starts.append(self._starts[-1] + len(part))

    def __getitem__(self, position: int) -> np.ndarray:
        if not 0 <= position < self._starts[-1]:
            raise IndexError(position)
        part = bisect_right(self._starts, position) - 1
        return self._parts[part][position - self._starts[part]]

    def __len__(self) -> int:
        return self._starts[-1]


def join_signed_caches(caches: Sequence[VerifiedSignedCache]) -> SignedTensorMapping:
    """Present verified caches as one read-only cache, in the order given.

    Every key keeps its full name and its order within its own cache. A key in two caches
    is an error, because it would have two sources.
    """

    if len({cache.receipt["camera_policy"] for cache in caches}) != 1:
        raise ValueError("joined caches need one camera policy")
    keys = [key for cache in caches for key in cache.keys]
    if len(set(keys)) != len(keys):
        raise ValueError("joined caches share a key")
    return SignedTensorMapping(
        JoinedTensors([cache.tensors for cache in caches]),
        {key: position for position, key in enumerate(keys)},
        keys,
    )


class VerifiedSignedCache:
    """Verified memory-mapped signed cache with split-specific views."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        index: dict[str, object],
        tensors: np.ndarray,
        receipt: dict[str, object],
        timings: dict[str, float],
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.index = index
        self.tensors = tensors
        self.receipt = receipt
        self.timings = timings
        keys = tuple(index["keys"])
        self.keys = keys
        self.positions = {key: position for position, key in enumerate(keys)}
        self.mapping = SignedTensorMapping(tensors, self.positions, keys)

    def subset(self, keys: Sequence[str]) -> SignedTensorMapping:
        return self.mapping.subset(keys)


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_identity(cache_dir: Path) -> dict[str, object]:
    paths = cache_paths(cache_dir)
    return {
        "index_sha256": sha256_file(paths["index"]),
        "tensors_sha256": sha256_file(paths["tensors"]),
        "index_bytes": paths["index"].stat().st_size,
        "tensor_bytes": paths["tensors"].stat().st_size,
    }


def _reconcile_cohort(
    *,
    cohort_dir: Path,
    camera_policy: str,
    index: Mapping[str, object],
) -> tuple[list[str], dict[str, str], dict[str, float]]:
    timings: dict[str, float] = {}
    started = time.perf_counter()
    manifest = load_cohort_manifest(cohort_dir, camera_policy=camera_policy)
    if index.get("cohort_fingerprint") != manifest["fingerprint"]:
        raise ValueError("signed spatial cache cohort fingerprint is stale")
    candidates = read_csv(cohort_dir / "candidates.csv")
    sources = _read_json(cohort_dir / "view_sources.json")
    fitting_index = _read_json(cohort_dir / "fitting_eligible_index.json")
    timings["cohort_tables_s"] = time.perf_counter() - started

    started = time.perf_counter()
    candidate_by_key = {row["candidate_key"]: row for row in candidates}
    if len(candidate_by_key) != len(candidates):
        raise ValueError("cohort candidate keys are not unique")
    by_view: dict[str, list[dict[str, str]]] = {}
    for row in candidates:
        by_view.setdefault(row["view_key"], []).append(row)
    cache_status: dict[str, str] = {}
    native_hashes: dict[str, str] = {}
    identities = index["identities"]
    for view_key, rows in by_view.items():
        if view_key not in sources:
            raise ValueError(f"cohort is missing a map source for {view_key}")
        shard = Path(str(sources[view_key]["shard"]))
        cached = {item.candidate_key: item for item in read_view_cache(shard / "evidence.npz")}
        if set(cached) != {row["candidate_key"] for row in rows}:
            raise ValueError(f"cache keys differ from the ledger for {view_key}")
        for row in rows:
            key = row["candidate_key"]
            item = cached[key]
            cache_status[key] = item.status
            maps = restore_native_maps(item)
            if row["valid_transform"] == "True":
                counts = counts_from_maps(maps)
                expected = {
                    "silhouette_pixels": int(row["silhouette_pixels"]),
                    "agreement": int(row["agreement"]),
                    "nearer": int(row["nearer"]),
                    "farther": int(row["farther"]),
                    "missing": int(row["missing"]),
                }
                if counts != expected:
                    raise ValueError(f"cached counts for {key} differ from the ledger")
            if key in identities:
                digest = _maps_sha256(maps)
                if digest != identities[key]["native_sha256"]:
                    raise ValueError(f"cached source identity mismatch for {key}")
                native_hashes[key] = digest
    fitting_keys = fitting_eligible_keys(candidates, cache_status)
    if list(fitting_index["keys"]) != fitting_keys:
        raise ValueError("fitting-eligible keys do not match the verified maps")
    for key in fitting_keys:
        row = candidate_by_key[key]
        if not candidate_is_fitting_eligible(row, cache_status.get(key)):
            raise ValueError(f"fitting key {key} is not eligible after map verification")
    timings["native_verify_s"] = time.perf_counter() - started
    return fitting_keys, native_hashes, timings


def verify_signed_cache(
    *,
    cache_dir: Path,
    cohort_dir: Path,
    camera_policy: str,
) -> VerifiedSignedCache:
    """Verify the cache once and keep tensors on a read-only memory map."""

    paths = cache_paths(cache_dir)
    timings: dict[str, float] = {}
    started = time.perf_counter()
    if not paths["index"].is_file() or not paths["tensors"].is_file():
        raise ValueError(f"signed spatial cache is incomplete: {cache_dir}")
    index = _read_json(paths["index"])
    if index.get("schema") != CACHE_SCHEMA:
        raise ValueError("unexpected signed spatial cache schema")
    if index.get("preprocessing_fingerprint") != preprocessing_fingerprint():
        raise ValueError("signed spatial cache preprocessing fingerprint is stale")
    if index.get("camera_policy") != camera_policy:
        raise ValueError("signed spatial cache camera policy does not match")
    keys = list(index["keys"])
    if len(keys) != len(set(keys)):
        raise ValueError("signed spatial cache keys are not unique")
    if int(index["n_keys"]) != len(keys):
        raise ValueError("signed spatial cache key count is inconsistent")
    identities = index["identities"]
    if set(identities) != set(keys):
        raise ValueError("signed spatial cache identities do not match the key index")
    timings["index_s"] = time.perf_counter() - started

    fitting_keys, _native, cohort_timings = _reconcile_cohort(
        cohort_dir=cohort_dir,
        camera_policy=camera_policy,
        index=index,
    )
    timings.update(cohort_timings)
    if keys != fitting_keys:
        raise ValueError("signed spatial cache is missing fitting keys or contains extras")

    started = time.perf_counter()
    tensors = np.load(paths["tensors"], mmap_mode="r")
    if tuple(tensors.shape) != (len(keys), SIGNED_CHANNELS, POOLED_SIZE, POOLED_SIZE):
        raise ValueError("signed spatial cache tensor shape is incomplete")
    if tensors.dtype != np.float32:
        raise ValueError("signed spatial cache tensors must be float32")
    timings["mmap_s"] = time.perf_counter() - started

    started = time.perf_counter()
    for position, key in enumerate(keys):
        tensor = np.asarray(tensors[position], dtype=np.float32)
        if not np.isfinite(tensor).all():
            raise ValueError(f"cached tensor is nonfinite for {key}")
        if _array_sha256(tensor) != identities[key]["tensor_sha256"]:
            raise ValueError(f"cached tensor identity mismatch for {key}")
        view_key = identities[key].get("view_key")
        if view_key is not None and not str(key).startswith(f"{view_key}|"):
            raise ValueError(f"cached view identity mismatch for {key}")
    timings["tensor_verify_s"] = time.perf_counter() - started

    started = time.perf_counter()
    identity = file_identity(cache_dir)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "cache_schema": CACHE_SCHEMA,
        "cohort_fingerprint": index["cohort_fingerprint"],
        "preprocessing_fingerprint": index["preprocessing_fingerprint"],
        "camera_policy": camera_policy,
        "n_keys": len(keys),
        "keys_sha256": _keys_sha256(keys),
        **identity,
    }
    timings["file_identity_s"] = time.perf_counter() - started
    timings["total_s"] = sum(value for key, value in timings.items() if key.endswith("_s"))
    return VerifiedSignedCache(
        cache_dir=cache_dir,
        index=index,
        tensors=tensors,
        receipt=receipt,
        timings=timings,
    )


def attach_signed_cache(
    *,
    cache_dir: Path,
    receipt: Mapping[str, object],
) -> VerifiedSignedCache:
    """Open a previously verified cache and reject stale or modified files."""

    if receipt.get("schema") != RECEIPT_SCHEMA:
        raise ValueError("unexpected signed cache receipt schema")
    paths = cache_paths(cache_dir)
    if not paths["index"].is_file() or not paths["tensors"].is_file():
        raise ValueError(f"signed spatial cache is incomplete: {cache_dir}")
    identity = file_identity(cache_dir)
    for field in ("index_sha256", "tensors_sha256", "index_bytes", "tensor_bytes"):
        if identity[field] != receipt[field]:
            raise ValueError("signed spatial cache files changed after verification")
    index = _read_json(paths["index"])
    keys = list(index["keys"])
    if (
        index.get("schema") != CACHE_SCHEMA
        or index.get("cohort_fingerprint") != receipt["cohort_fingerprint"]
        or index.get("preprocessing_fingerprint") != receipt["preprocessing_fingerprint"]
        or index.get("camera_policy") != receipt["camera_policy"]
        or len(keys) != receipt["n_keys"]
        or _keys_sha256(keys) != receipt["keys_sha256"]
    ):
        raise ValueError("signed spatial cache receipt is stale")
    tensors = np.load(paths["tensors"], mmap_mode="r")
    if tuple(tensors.shape) != (len(keys), SIGNED_CHANNELS, POOLED_SIZE, POOLED_SIZE):
        raise ValueError("signed spatial cache tensor shape is incomplete")
    return VerifiedSignedCache(
        cache_dir=cache_dir,
        index=index,
        tensors=tensors,
        receipt=dict(receipt),
        timings={"attach_s": 0.0},
    )


def _keys_sha256(keys: Sequence[str]) -> str:
    encoded = json.dumps(list(keys), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

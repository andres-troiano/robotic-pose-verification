"""Bounded-memory access to published preprocessing partitions."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import json
import os
from pathlib import Path
import shutil

import numpy as np

from pose_verification.datasets.archives import sha256_file
from pose_verification.evaluation.evidence_cache import STATUS_SCORED
from pose_verification.models.spatial_cache import CACHE_SCHEMA, _array_sha256, cache_paths
from pose_verification.models.spatial_maps import preprocessing_fingerprint
from pose_verification.preprocessing.coordinator import MANIFEST_FILE, MANIFEST_SCHEMA, MANIFEST_VERSION
from pose_verification.preprocessing.plan import TENSOR_SHAPE
from pose_verification.preprocessing.storage import IntegrityError, fingerprint, read_json, safe_id
from pose_verification.preprocessing.worker import (
    INDEX_FILE,
    OUTPUT_FILES,
    TENSORS_FILE,
    content_digest,
    read_tensor,
    tensor_offset,
    write_tensor_header,
)


class PartitionedTensors(Mapping[str, np.ndarray]):
    """Read-only mapping in the original key order that loads one tensor per access."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        manifest = read_json(self.run_dir / MANIFEST_FILE)
        body = {k: v for k, v in manifest.items() if k != "fingerprint"}
        if (
            manifest.get("schema") != MANIFEST_SCHEMA
            or manifest.get("version") != MANIFEST_VERSION
            or fingerprint(body) != manifest.get("fingerprint")
        ):
            raise IntegrityError("invalid preprocessing manifest")
        if manifest["preprocessing_fingerprint"] != preprocessing_fingerprint():
            raise IntegrityError("preprocessing manifest is stale")
        self.manifest = manifest
        self._keys = tuple(manifest["keys"])
        self._locations: dict[str, tuple[Path, int, int, dict]] = {}
        for part in manifest["partitions"]:
            folder = self.run_dir / "attempts" / safe_id(part["task_id"]) / safe_id(part["attempt_id"])
            for name in OUTPUT_FILES:
                path = folder / name
                if not path.is_file() or sha256_file(path) != part["outputs"][name]:
                    raise IntegrityError(f"published partition {part['index']} is missing or corrupted")
            index = read_json(folder / INDEX_FILE)
            if content_digest(index) != part["content"] or len(index["entries"]) != part["n_keys"]:
                raise IntegrityError(f"published partition {part['index']} has unexpected content")
            tensors = folder / TENSORS_FILE
            with tensors.open("rb") as handle:
                offset = tensor_offset(handle, part["n_keys"])
            for position, entry in enumerate(index["entries"]):
                key = entry["candidate_key"]
                if key in self._locations:
                    raise IntegrityError(f"duplicate published key {key}")
                self._locations[key] = (tensors, offset, position, entry)
        if set(self._locations) != set(self._keys) or len(self._keys) != len(self._locations):
            raise IntegrityError("published partitions do not match the manifest keys")
        content = fingerprint([[k, self._locations[k][3]["tensor_sha256"]] for k in self._keys])
        if content != manifest["content_fingerprint"]:
            raise IntegrityError("published content fingerprint mismatch")

    def __getitem__(self, key: str) -> np.ndarray:
        path, offset, position, entry = self._locations[key]
        with path.open("rb") as handle:
            tensor = read_tensor(handle, offset, position)
        if _array_sha256(tensor) != entry["tensor_sha256"]:
            raise IntegrityError(f"tensor hash mismatch for {key}")
        return tensor

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key: object) -> bool:
        return key in self._locations

    def entry(self, key: str) -> dict:
        return dict(self._locations[key][3])


def assemble_signed_cache(run_dir: Path, cache_dir: Path) -> dict:
    """Stream partitions into the single-file signed cache layout in original key order."""

    cache_dir = Path(cache_dir)
    if cache_dir.exists():
        raise IntegrityError(f"refusing to overwrite {cache_dir}")
    tensors = PartitionedTensors(run_dir)
    manifest = tensors.manifest
    staging = cache_dir.with_name(cache_dir.name + ".staging")
    staging.mkdir(parents=True)
    try:
        paths = cache_paths(staging)
        identities = {}
        with paths["tensors"].open("xb") as handle:
            write_tensor_header(handle, len(tensors))
            for key in tensors:
                handle.write(tensors[key].tobytes())
                entry = tensors.entry(key)
                identities[key] = {
                    "view_key": entry["view_key"],
                    "status": STATUS_SCORED,
                    "native_sha256": entry["native_sha256"],
                    "tensor_sha256": entry["tensor_sha256"],
                }
            handle.flush()
            os.fsync(handle.fileno())
        payload = {
            "schema": CACHE_SCHEMA,
            "cohort_fingerprint": manifest["cohort_fingerprint"],
            "preprocessing_fingerprint": manifest["preprocessing_fingerprint"],
            "camera_policy": manifest["camera_policy"],
            "n_keys": len(tensors),
            "keys": list(tensors),
            "shape": [len(tensors), *TENSOR_SHAPE],
            "dtype": "float32",
            "identities": identities,
            "peak_view_maps": max(
                (e["n_proposals"] for e in manifest["ledger"] if e["selected"] and e["n_eligible"]),
                default=0,
            ),
            "tensor_bytes": paths["tensors"].stat().st_size,
        }
        paths["index"].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        staging.rename(cache_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return payload


def compare_with_reference(run_dir: Path, reference_dir: Path) -> dict:
    """Require exact float32 equality with a reference signed cache, one key at a time."""

    tensors = PartitionedTensors(run_dir)
    paths = cache_paths(Path(reference_dir))
    reference = read_json(paths["index"])
    for field in ("cohort_fingerprint", "preprocessing_fingerprint", "camera_policy"):
        if reference.get(field) != tensors.manifest[field]:
            raise IntegrityError(f"reference cache has a different {field}")
    position = {key: i for i, key in enumerate(reference["keys"])}
    missing = [key for key in tensors if key not in position]
    if missing:
        raise IntegrityError(f"{len(missing)} keys are absent from the reference cache")
    order = [position[key] for key in tensors]
    mismatches = []
    with paths["tensors"].open("rb") as handle:
        offset = tensor_offset(handle, len(reference["keys"]))
        for key in tensors:
            expected = read_tensor(handle, offset, position[key])
            identity = reference["identities"][key]
            if _array_sha256(expected) != identity["tensor_sha256"]:
                raise IntegrityError(f"reference tensor is corrupted for {key}")
            actual = tensors[key]
            entry = tensors.entry(key)
            if actual.tobytes() != expected.tobytes() or entry["native_sha256"] != identity["native_sha256"]:
                mismatches.append(
                    {"candidate_key": key, "max_abs_difference": float(np.abs(actual - expected).max())}
                )
    return {
        "n_keys": len(tensors),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "order_preserved": order == sorted(order),
        "exact": not mismatches,
        "content_fingerprint": tensors.manifest["content_fingerprint"],
    }

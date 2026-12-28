"""Lossless cropped categorical maps of signed depth evidence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

CODE_EXTERIOR = 0
CODE_AGREEMENT = 1
CODE_NEARER = 2
CODE_FARTHER = 3
CODE_MISSING = 4
CODE_CONVENTION = {
    "exterior": CODE_EXTERIOR,
    "agreement": CODE_AGREEMENT,
    "nearer": CODE_NEARER,
    "farther": CODE_FARTHER,
    "missing": CODE_MISSING,
}
STATUS_SCORED = "scored"
STATUS_OFF_IMAGE = "off_image"
STATUS_INVALID = "invalid_transform"
CACHE_SCHEMA = "evidence_cache_v1"


@dataclass(frozen=True)
class CachedCandidateMap:
    candidate_key: str
    status: str
    origin_row: int | None
    origin_col: int | None
    crop: np.ndarray | None
    native_height: int
    native_width: int


def encode_candidate_map(
    *,
    candidate_key: str,
    evidence: dict[str, np.ndarray] | None,
    native_shape: tuple[int, int],
    valid_transform: bool,
) -> CachedCandidateMap:
    height, width = native_shape
    if not valid_transform:
        return CachedCandidateMap(
            candidate_key=candidate_key,
            status=STATUS_INVALID,
            origin_row=None,
            origin_col=None,
            crop=None,
            native_height=height,
            native_width=width,
        )
    if evidence is None:
        raise ValueError(f"valid candidate {candidate_key} is missing evidence maps")
    silhouette = evidence["silhouette"]
    if not np.any(silhouette):
        return CachedCandidateMap(
            candidate_key=candidate_key,
            status=STATUS_OFF_IMAGE,
            origin_row=None,
            origin_col=None,
            crop=None,
            native_height=height,
            native_width=width,
        )
    rows, cols = np.where(silhouette)
    origin_row = int(rows.min())
    origin_col = int(cols.min())
    max_row = int(rows.max())
    max_col = int(cols.max())
    crop = np.zeros((max_row - origin_row + 1, max_col - origin_col + 1), dtype=np.uint8)
    window = (
        slice(origin_row, max_row + 1),
        slice(origin_col, max_col + 1),
    )
    crop[evidence["agreement"][window]] = CODE_AGREEMENT
    crop[evidence["nearer"][window]] = CODE_NEARER
    crop[evidence["farther"][window]] = CODE_FARTHER
    crop[evidence["missing"][window]] = CODE_MISSING
    return CachedCandidateMap(
        candidate_key=candidate_key,
        status=STATUS_SCORED,
        origin_row=origin_row,
        origin_col=origin_col,
        crop=crop,
        native_height=height,
        native_width=width,
    )


def restore_native_maps(cached: CachedCandidateMap) -> dict[str, np.ndarray]:
    silhouette = np.zeros((cached.native_height, cached.native_width), dtype=bool)
    agreement = np.zeros_like(silhouette)
    nearer = np.zeros_like(silhouette)
    farther = np.zeros_like(silhouette)
    missing = np.zeros_like(silhouette)
    if cached.status != STATUS_SCORED or cached.crop is None:
        return {
            "silhouette": silhouette,
            "agreement": agreement,
            "nearer": nearer,
            "farther": farther,
            "missing": missing,
        }
    row = cached.origin_row
    col = cached.origin_col
    if row is None or col is None:
        raise ValueError(f"scored cache for {cached.candidate_key} is missing a crop origin")
    window = cached.crop
    dest = (
        slice(row, row + window.shape[0]),
        slice(col, col + window.shape[1]),
    )
    agreement[dest] = window == CODE_AGREEMENT
    nearer[dest] = window == CODE_NEARER
    farther[dest] = window == CODE_FARTHER
    missing[dest] = window == CODE_MISSING
    silhouette[dest] = window != CODE_EXTERIOR
    return {
        "silhouette": silhouette,
        "agreement": agreement,
        "nearer": nearer,
        "farther": farther,
        "missing": missing,
    }


def counts_from_maps(maps: dict[str, np.ndarray]) -> dict[str, int]:
    return {
        "silhouette_pixels": int(maps["silhouette"].sum()),
        "agreement": int(maps["agreement"].sum()),
        "nearer": int(maps["nearer"].sum()),
        "farther": int(maps["farther"].sum()),
        "missing": int(maps["missing"].sum()),
    }


def write_view_cache(
    path: Path,
    maps: list[CachedCandidateMap],
    *,
    native_shape: tuple[int, int] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if native_shape is None:
        native_shape = (
            (maps[0].native_height, maps[0].native_width) if maps else (0, 0)
        )
    arrays: dict[str, np.ndarray] = {
        "native_shape": np.array(native_shape, dtype=np.int32)
    }
    index = []
    for item in maps:
        record = {
            "candidate_key": item.candidate_key,
            "status": item.status,
            "origin_row": item.origin_row,
            "origin_col": item.origin_col,
            "native_height": item.native_height,
            "native_width": item.native_width,
            "crop_shape": None if item.crop is None else list(item.crop.shape),
        }
        index.append(record)
        if item.crop is not None:
            arrays[item.candidate_key] = item.crop
    payload = {
        "schema": CACHE_SCHEMA,
        "code_convention": CODE_CONVENTION,
        "candidates": index,
    }
    tmp_npz = path.with_name(path.stem + ".part.npz")
    tmp_json = path.with_name(path.stem + ".part.json")
    np.savez_compressed(tmp_npz, **arrays)
    tmp_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_npz.replace(path)
    tmp_json.replace(path.with_suffix(".json"))


def read_view_cache(path: Path) -> list[CachedCandidateMap]:
    index = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if index.get("schema") != CACHE_SCHEMA:
        raise ValueError(f"unexpected evidence cache schema in {path}")
    if index.get("code_convention") != CODE_CONVENTION:
        raise ValueError(f"unexpected evidence code convention in {path}")
    loaded = np.load(path)
    maps: list[CachedCandidateMap] = []
    for record in index["candidates"]:
        crop = None
        if record["status"] == STATUS_SCORED:
            crop = np.asarray(loaded[record["candidate_key"]], dtype=np.uint8)
        maps.append(
            CachedCandidateMap(
                candidate_key=record["candidate_key"],
                status=record["status"],
                origin_row=record["origin_row"],
                origin_col=record["origin_col"],
                crop=crop,
                native_height=int(record["native_height"]),
                native_width=int(record["native_width"]),
            )
        )
    return maps


def verify_cached_candidate(
    cached: CachedCandidateMap,
    evidence: dict[str, np.ndarray] | None,
    support_counts: dict[str, int] | None,
) -> None:
    restored = restore_native_maps(cached)
    counts = counts_from_maps(restored)
    if cached.status == STATUS_INVALID:
        if support_counts is not None:
            raise ValueError(f"invalid candidate {cached.candidate_key} should not have scores")
        return
    if support_counts is None:
        raise ValueError(f"scored candidate {cached.candidate_key} is missing support counts")
    for name, value in support_counts.items():
        if counts[name] != value:
            raise ValueError(
                f"cached counts for {cached.candidate_key} differ on {name}: "
                f"{counts[name]} != {value}"
            )
    if evidence is None:
        return
    for name in ("silhouette", "agreement", "nearer", "farther", "missing"):
        if not np.array_equal(restored[name], evidence[name]):
            raise ValueError(
                f"cached {name} mask for {cached.candidate_key} differs from scoring"
            )

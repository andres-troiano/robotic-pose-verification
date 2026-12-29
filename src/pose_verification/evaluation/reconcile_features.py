"""Reconcile fresh isolated features with historical development oracles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np

from pose_verification.evaluation.development import read_csv
from pose_verification.evaluation.support import AGREEMENT_BAND_MM
from pose_verification.models.spatial_cache import cache_paths
from pose_verification.models.spatial_maps import native_channel_fractions, signed_channels_from_maps
from pose_verification.evaluation.evidence_cache import read_view_cache, restore_native_maps
from pose_verification.models.spatial_cache import CACHE_SCHEMA

COUNT_FIELDS = (
    "valid_transform",
    "off_image",
    "zero_valid_returns",
    "silhouette_pixels",
    "agreement",
    "nearer",
    "farther",
    "missing",
    "eligible",
)
UNAVAILABLE_HISTORICAL_FIELDS = (
    "fitting_eligible",
    "rank",
    "rank_agreement_given_valid",
)


def reconcile_census(
    *,
    listed_views: int,
    admitted_views: int,
    excluded_views: int,
    empty_lists: int,
    source_entries: int,
    admitted_entries: int,
    invalid_admitted: int,
    valid_keys: int,
    expected: Mapping[str, int] | None = None,
) -> dict[str, object]:
    observed = {
        "scenes": 18,
        "listed_views": listed_views,
        "admitted_views": admitted_views,
        "excluded_views": excluded_views,
        "empty_lists": empty_lists,
        "source_entries": source_entries,
        "admitted_entries": admitted_entries,
        "invalid_admitted": invalid_admitted,
        "valid_keys": valid_keys,
    }
    wanted = expected or {
        "scenes": 18,
        "listed_views": 1392,
        "admitted_views": 1387,
        "excluded_views": 5,
        "empty_lists": 2,
        "source_entries": 27677,
        "admitted_entries": 27582,
        "invalid_admitted": 2,
        "valid_keys": 27580,
    }
    mismatches = [
        {"field": field, "observed": observed[field], "expected": wanted[field]}
        for field in wanted
        if observed.get(field) != wanted[field]
    ]
    return {"observed": observed, "expected": wanted, "mismatches": mismatches, "matched": not mismatches}


def compare_feature_ledger(
    fresh_rows: Sequence[Mapping[str, str]],
    historical_rows: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    historical = {row["candidate_key"]: row for row in historical_rows}
    fresh = {row["candidate_key"]: row for row in fresh_rows}
    missing = [key for key in historical if key not in fresh]
    extra = [key for key in fresh if key not in historical]
    mismatches = []
    for key, row in fresh.items():
        previous = historical.get(key)
        if previous is None:
            continue
        for field in COUNT_FIELDS:
            if str(row.get(field, "")) != str(previous.get(field, "")):
                mismatches.append(
                    {
                        "candidate_key": key,
                        "field": field,
                        "fresh": row.get(field),
                        "historical": previous.get(field),
                    }
                )
        if row.get("valid_transform") == "True":
            for field in ("coverage", "agreement_given_valid", "farther_given_valid", "support"):
                left = row.get(field, "")
                right = previous.get(field, "")
                if left == "" and right == "":
                    continue
                if left == "" or right == "":
                    mismatches.append({"candidate_key": key, "field": field, "fresh": left, "historical": right})
                    continue
                if float(left) != float(right):
                    mismatches.append(
                        {
                            "candidate_key": key,
                            "field": field,
                            "fresh": left,
                            "historical": right,
                            "abs_error": abs(float(left) - float(right)),
                        }
                    )
    return {
        "n_fresh": len(fresh),
        "n_historical": len(historical),
        "missing": missing[:20],
        "extra": extra[:20],
        "n_missing": len(missing),
        "n_extra": len(extra),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:50],
        "unavailable_historical_fields": list(UNAVAILABLE_HISTORICAL_FIELDS),
    }


def compare_signed_caches(fresh_dir: Path, historical_dir: Path) -> dict[str, object]:
    fresh_paths = cache_paths(fresh_dir)
    hist_paths = cache_paths(historical_dir)
    fresh_index = json.loads(fresh_paths["index"].read_text(encoding="utf-8"))
    hist_index = json.loads(hist_paths["index"].read_text(encoding="utf-8"))
    fresh_keys = list(fresh_index["keys"])
    hist_keys = list(hist_index["keys"])
    missing = [key for key in hist_keys if key not in set(fresh_keys)]
    extra = [key for key in fresh_keys if key not in set(hist_keys)]
    order_match = fresh_keys == hist_keys
    mismatches = []
    max_abs = 0.0
    if fresh_index.get("schema") != CACHE_SCHEMA or hist_index.get("schema") != CACHE_SCHEMA:
        raise ValueError("signed cache schema mismatch")
    fresh_tensors = np.load(fresh_paths["tensors"], mmap_mode="r")
    hist_tensors = np.load(hist_paths["tensors"], mmap_mode="r")
    hist_pos = {key: i for i, key in enumerate(hist_keys)}
    fresh_pos = {key: i for i, key in enumerate(fresh_keys)}
    for key in hist_keys:
        if key not in fresh_pos:
            continue
        actual = np.asarray(fresh_tensors[fresh_pos[key]], dtype=np.float32)
        expected = np.asarray(hist_tensors[hist_pos[key]], dtype=np.float32)
        if actual.dtype != np.float32 or expected.dtype != np.float32:
            mismatches.append({"candidate_key": key, "reason": "dtype"})
            continue
        if actual.shape != expected.shape:
            mismatches.append({"candidate_key": key, "reason": "shape"})
            continue
        if actual.tobytes() != expected.tobytes():
            delta = float(np.max(np.abs(actual - expected)))
            max_abs = max(max_abs, delta)
            mismatches.append(
                {"candidate_key": key, "reason": "values", "max_abs": delta}
            )
    return {
        "n_fresh": len(fresh_keys),
        "n_historical": len(hist_keys),
        "n_missing": len(missing),
        "n_extra": len(extra),
        "order_match": order_match,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:20],
        "max_abs": max_abs,
        "exact": not missing and not extra and order_match and not mismatches,
    }


def compare_native_maps(
    *,
    fresh_sources: Mapping[str, Mapping[str, object]],
    historical_sources: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    mismatches = []
    compared = 0
    unavailable = []
    for view_key, record in historical_sources.items():
        hist_shard = Path(str(record["shard"]))
        fresh_record = fresh_sources.get(view_key)
        if fresh_record is None:
            unavailable.append(view_key)
            continue
        fresh_shard = Path(str(fresh_record["shard"]))
        hist_maps = {item.candidate_key: item for item in read_view_cache(hist_shard / "evidence.npz")}
        fresh_maps = {item.candidate_key: item for item in read_view_cache(fresh_shard / "evidence.npz")}
        for key, hist_item in hist_maps.items():
            compared += 1
            fresh_item = fresh_maps.get(key)
            if fresh_item is None or fresh_item.status != hist_item.status:
                mismatches.append({"candidate_key": key, "reason": "status"})
                continue
            if hist_item.status != "scored":
                continue
            left = restore_native_maps(fresh_item)
            right = restore_native_maps(hist_item)
            for name in ("silhouette", "agreement", "nearer", "farther", "missing"):
                if not np.array_equal(left[name], right[name]):
                    mismatches.append({"candidate_key": key, "reason": name})
                    break
            else:
                left_frac = native_channel_fractions(signed_channels_from_maps(left))
                right_frac = native_channel_fractions(signed_channels_from_maps(right))
                if left_frac != right_frac:
                    mismatches.append({"candidate_key": key, "reason": "fractions"})
    return {
        "n_compared": compared,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:20],
        "unavailable_views": unavailable[:20],
        "agreement_band_mm": AGREEMENT_BAND_MM,
        "exact": not mismatches and not unavailable,
    }


def category_counts(rows: Sequence[Mapping[str, str]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        category = row["category"]
        bucket = counts.setdefault(
            category,
            {"entries": 0, "valid": 0, "invalid": 0, "fitting": 0},
        )
        bucket["entries"] += 1
        if row.get("valid_transform") == "True":
            bucket["valid"] += 1
        else:
            bucket["invalid"] += 1
        if row.get("fitting_eligible") == "True" or (
            row.get("eligible") == "True" and row.get("off_image") != "True"
        ):
            bucket["fitting"] += 1
    return counts

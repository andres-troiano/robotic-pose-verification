"""Reconcile fresh isolated features with historical development oracles."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
import json
from pathlib import Path

import numpy as np

from pose_verification.datasets.robi_inventory import ViewSpec, development_view_inventory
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
DEVELOPMENT_CENSUS = {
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
UNAVAILABLE_HISTORICAL_FIELDS = (
    "fitting_eligible",
    "rank",
    "rank_agreement_given_valid",
)


def key_coverage(actual: Sequence[str], expected: Sequence[str]) -> dict[str, object]:
    """Require one-to-one keys in the expected order. Duplicates on either side fail."""

    actual, expected = list(actual), list(expected)
    present, wanted = Counter(actual), Counter(expected)
    missing = [key for key in wanted if key not in present]
    extra = [key for key in present if key not in wanted]
    duplicate_actual = [key for key, count in present.items() if count > 1]
    duplicate_expected = [key for key, count in wanted.items() if count > 1]
    order_match = actual == expected
    return {
        "n_actual": len(actual),
        "n_expected": len(expected),
        "n_missing": len(missing),
        "n_extra": len(extra),
        "n_duplicate_actual": len(duplicate_actual),
        "n_duplicate_expected": len(duplicate_expected),
        "missing": missing[:20],
        "extra": extra[:20],
        "duplicate_actual": duplicate_actual[:20],
        "duplicate_expected": duplicate_expected[:20],
        "order_match": order_match,
        "exact": order_match and not duplicate_actual,
    }


def reconcile_census(
    *,
    inventory: Sequence[ViewSpec],
    admitted_views: int,
    excluded_views: int,
    empty_lists: int,
    source_entries: int,
    admitted_entries: int,
    invalid_admitted: int,
    valid_keys: int,
    expected: Mapping[str, int] = DEVELOPMENT_CENSUS,
    expected_scenes: Collection[tuple[str, int]] | None = None,
) -> dict[str, object]:
    """Compare counts and scene identities from the listed inventory with an independent plan."""

    if expected_scenes is None:
        expected_scenes = {(view.category, view.scene) for view in development_view_inventory()}
    scenes = {(view.category, view.scene) for view in inventory}
    observed = {
        "scenes": len(scenes),
        "listed_views": len(inventory),
        "admitted_views": admitted_views,
        "excluded_views": excluded_views,
        "empty_lists": empty_lists,
        "source_entries": source_entries,
        "admitted_entries": admitted_entries,
        "invalid_admitted": invalid_admitted,
        "valid_keys": valid_keys,
    }
    mismatches = [
        {"field": field, "observed": value, "expected": expected.get(field)}
        for field, value in observed.items()
        if value != expected.get(field)
    ]
    missing_scenes = sorted(set(expected_scenes) - scenes)
    unexpected_scenes = sorted(scenes - set(expected_scenes))
    return {
        "observed": observed,
        "expected": dict(expected),
        "mismatches": mismatches,
        "missing_scenes": missing_scenes,
        "unexpected_scenes": unexpected_scenes,
        "matched": not (mismatches or missing_scenes or unexpected_scenes),
    }


def compare_feature_ledger(
    fresh_rows: Sequence[Mapping[str, str]],
    historical_rows: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    keys = key_coverage(
        [row["candidate_key"] for row in fresh_rows],
        [row["candidate_key"] for row in historical_rows],
    )
    historical = {row["candidate_key"]: row for row in historical_rows}
    mismatches = []
    for row in fresh_rows:
        key = row["candidate_key"]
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
        "keys": keys,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:50],
        "unavailable_historical_fields": list(UNAVAILABLE_HISTORICAL_FIELDS),
        "exact": keys["exact"] and not mismatches,
    }


def rows_of_views(
    rows: Sequence[Mapping[str, str]], view_keys: Collection[str]
) -> list[Mapping[str, str]]:
    """Keep the proposal rows of the named views, in their stored order."""

    wanted = set(view_keys)
    return [row for row in rows if row["candidate_key"].rsplit("|", 1)[0] in wanted]


def recorded_census(
    manifest: Mapping[str, object],
    rows: Sequence[Mapping[str, str]],
    inventory: Sequence[ViewSpec],
    *,
    excluded_entries: int,
) -> dict[str, int]:
    """Count a few views in a stored full cohort. Excluded views have no stored rows."""

    listed = {view.view_key for view in inventory}
    admitted = listed & set(manifest["admitted_view_keys"])
    kept = rows_of_views(rows, listed)
    valid = sum(row["valid_transform"] == "True" for row in kept)
    with_rows = {row["candidate_key"].rsplit("|", 1)[0] for row in kept}
    return {
        "scenes": len({(view.category, view.scene) for view in inventory}),
        "listed_views": len(listed),
        "admitted_views": len(admitted),
        "excluded_views": len(listed & set(manifest["excluded_view_keys"])),
        "empty_lists": len(admitted - with_rows),
        "source_entries": len(kept) + excluded_entries,
        "admitted_entries": len(kept),
        "invalid_admitted": len(kept) - valid,
        "valid_keys": valid,
    }


def compare_signed_caches(
    fresh_dir: Path, historical_dir: Path, *, view_keys: Collection[str] | None = None
) -> dict[str, object]:
    """Compare tensors byte for byte, optionally for the named views of a larger cache."""

    fresh_paths = cache_paths(fresh_dir)
    hist_paths = cache_paths(historical_dir)
    fresh_index = json.loads(fresh_paths["index"].read_text(encoding="utf-8"))
    hist_index = json.loads(hist_paths["index"].read_text(encoding="utf-8"))
    fresh_keys = list(fresh_index["keys"])
    hist_order = list(hist_index["keys"])
    wanted = None if view_keys is None else set(view_keys)
    hist_keys = [
        key for key in hist_order if wanted is None or key.rsplit("|", 1)[0] in wanted
    ]
    keys = key_coverage(fresh_keys, hist_keys)
    mismatches = []
    max_abs = 0.0
    if fresh_index.get("schema") != CACHE_SCHEMA or hist_index.get("schema") != CACHE_SCHEMA:
        raise ValueError("signed cache schema mismatch")
    fresh_tensors = np.load(fresh_paths["tensors"], mmap_mode="r")
    hist_tensors = np.load(hist_paths["tensors"], mmap_mode="r")
    hist_pos = {key: i for i, key in enumerate(hist_order)}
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
        "keys": keys,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:20],
        "max_abs": max_abs,
        "exact": keys["exact"] and not mismatches,
    }


def compare_native_maps(
    *,
    fresh_sources: Mapping[str, Mapping[str, object]],
    historical_sources: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    mismatches = []
    compared = 0
    unavailable = []
    unexpected = [key for key in fresh_sources if key not in historical_sources]
    for view_key, record in historical_sources.items():
        hist_shard = Path(str(record["shard"]))
        fresh_record = fresh_sources.get(view_key)
        if fresh_record is None:
            unavailable.append(view_key)
            continue
        fresh_shard = Path(str(fresh_record["shard"]))
        hist_items = read_view_cache(hist_shard / "evidence.npz")
        fresh_items = read_view_cache(fresh_shard / "evidence.npz")
        keys = key_coverage(
            [item.candidate_key for item in fresh_items],
            [item.candidate_key for item in hist_items],
        )
        if not keys["exact"]:
            mismatches.append({"view_key": view_key, "reason": "keys"})
        hist_maps = {item.candidate_key: item for item in hist_items}
        fresh_maps = {item.candidate_key: item for item in fresh_items}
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
        "unexpected_views": unexpected[:20],
        "agreement_band_mm": AGREEMENT_BAND_MM,
        "exact": not (mismatches or unavailable or unexpected),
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

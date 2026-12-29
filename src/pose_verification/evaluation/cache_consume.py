"""Bounded development consumption of a signed cache and keyed labels."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from pose_verification.datasets.inference_view import DEVELOPMENT_CATEGORIES, require_development_category
from pose_verification.evaluation.label_store import load_category_labels
from pose_verification.models.signed_reader import attach_signed_cache, verify_signed_cache
from pose_verification.models.spatial_maps import unsigned_from_signed


def consume_development_cache(
    *,
    cache_dir: Path,
    cohort_dir: Path,
    label_store: Path,
    camera_policy: str,
    fitting_category: str,
    held_out_category: str,
    subset_keys: Sequence[str] | None = None,
) -> dict[str, object]:
    """Open the bounded reader and request labels only for the fitting category."""

    require_development_category(fitting_category)
    require_development_category(held_out_category)
    if fitting_category == held_out_category:
        raise ValueError("development directions require two distinct categories")
    if {fitting_category, held_out_category} != set(DEVELOPMENT_CATEGORIES):
        raise ValueError("development directions use Tube fitting and Zigzag only")

    verified = verify_signed_cache(
        cache_dir=cache_dir,
        cohort_dir=cohort_dir,
        camera_policy=camera_policy,
    )
    attached = attach_signed_cache(cache_dir=cache_dir, receipt=verified.receipt)
    keys = list(attached.keys)
    if keys != list(verified.keys):
        raise ValueError("attached cache order differs from the verified order")
    fitting_keys = [key for key in keys if key.startswith(fitting_category + "|")]
    held_out_keys = [key for key in keys if key.startswith(held_out_category + "|")]
    requested = list(subset_keys) if subset_keys is not None else fitting_keys[: min(8, len(fitting_keys))]
    subset = attached.subset(requested)
    unsigned_ok = True
    for key in subset:
        signed = subset[key]
        unsigned = unsigned_from_signed(signed)
        if unsigned.dtype != np.float32 or unsigned.shape != signed.shape:
            unsigned_ok = False
        if not np.array_equal(unsigned[0], signed[0]) or not np.array_equal(unsigned[3], signed[3]):
            unsigned_ok = False
        half = 0.5 * (signed[1] + signed[2])
        if not np.array_equal(unsigned[1], half.astype(np.float32)):
            unsigned_ok = False
    labels = load_category_labels(label_store, fitting_category)
    missing_labels = [key for key in fitting_keys if key not in labels]
    leaked = [key for key in labels if key.startswith(held_out_category + "|")]
    return {
        "n_keys": len(keys),
        "order_preserved": keys == list(verified.index["keys"]),
        "fitting_category": fitting_category,
        "held_out_category": held_out_category,
        "n_fitting_keys": len(fitting_keys),
        "n_held_out_keys": len(held_out_keys),
        "subset_keys": requested,
        "unsigned_ok": unsigned_ok,
        "fitting_labels_loaded": len(labels),
        "missing_fitting_labels": missing_labels[:10],
        "held_out_labels_loaded": leaked,
        "receipt_schema": verified.receipt["schema"],
    }

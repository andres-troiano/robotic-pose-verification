"""Bounded consumption of a signed cache and keyed labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, CategoryPlan, ScopeError
from pose_verification.datasets.cohort import load_cohort_manifest
from pose_verification.datasets.inference_view import DEVELOPMENT_CATEGORIES, require_development_category
from pose_verification.evaluation.feature_store import require_full_cohort
from pose_verification.evaluation.label_store import load_fitting_labels
from pose_verification.models.signed_reader import (
    SignedTensorMapping,
    VerifiedSignedCache,
    attach_signed_cache,
    join_signed_caches,
    verify_signed_cache,
)
from pose_verification.models.spatial_maps import unsigned_from_signed


@dataclass(frozen=True)
class CacheSource:
    """A signed cache and the cohort it was made from."""

    cache_dir: Path
    cohort_dir: Path


@dataclass(frozen=True)
class JoinedCache:
    """One read-only cache in plan order over the memory maps of its parts."""

    parts: tuple[VerifiedSignedCache, ...]
    tensors: SignedTensorMapping
    category_of: Mapping[str, str]


def open_joined_cache(
    *,
    reserved: CacheSource,
    development: CacheSource | None,
    plan: CategoryPlan,
    camera_policy: str,
) -> JoinedCache:
    """Verify and join the signed stores of one plan. No label or outcome is involved.

    With ``development``, ``reserved`` holds the reserved categories only and the
    development keys come from that separate run. Nothing is copied.
    """

    parts = [_attached(reserved, plan, camera_policy)]
    if development is not None:
        parts.insert(0, _attached(development, DEVELOPMENT_PLAN, camera_policy))
        for part, names in zip(parts, (DEVELOPMENT_CATEGORIES, plan.reserved), strict=True):
            if list(dict.fromkeys(key.split("|", 1)[0] for key in part.keys)) != list(names):
                raise ScopeError(f"a joined cache must hold exactly {', '.join(names)} in order")
    tensors = join_signed_caches(parts)
    category_of = {key: plan.require_category(key.split("|", 1)[0]) for key in tensors}
    return JoinedCache(tuple(parts), tensors, category_of)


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
    """Open the bounded reader and only the fitting category's label partition."""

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
    unsigned_ok = all([unsigned_is_derived(subset[key]) for key in subset])
    labels = load_fitting_labels(
        label_store,
        allowed_categories=(fitting_category,),
        keys=fitting_keys,
    )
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
        "receipt_schema": verified.receipt["schema"],
    }


def consume_fold_cache(
    *,
    cache_dir: Path,
    cohort_dir: Path,
    label_store: Path,
    camera_policy: str,
    omitted_category: str,
    plan: CategoryPlan,
    batch_keys: int = 64,
    development: CacheSource | None = None,
) -> dict[str, object]:
    """Read one fold's fitting tensors in bounded batches with only its own labels.

    The fold is named by the reserved category it omits. Every other category fits, so
    both development categories always do. The signed cache is shared by all folds and
    nothing is copied. This checks access; it fits no model and reports no outcome.

    With ``development``, the first cache holds the reserved categories only and the
    development keys come from that separate run. Both are read as one cache in plan order.
    """

    if omitted_category not in plan.reserved:
        raise ScopeError(f"a fold must omit one reserved category, not {omitted_category}")
    if batch_keys < 1:
        raise ValueError("batch_keys must be positive")
    joined = open_joined_cache(
        reserved=CacheSource(cache_dir, cohort_dir),
        development=development,
        plan=plan,
        camera_policy=camera_policy,
    )
    attached, category_of = joined.tensors, joined.category_of
    fitting = tuple(name for name in plan.categories if name != omitted_category)
    keys = [key for key in attached if category_of[key] != omitted_category]
    missing = [name for name in fitting if name not in set(category_of.values())]
    if missing:
        raise ValueError(f"the signed cache has no fitting key for {missing[0]}")
    labels = load_fitting_labels(label_store, allowed_categories=fitting, keys=keys, plan=plan)
    unsigned_ok = True
    for start in range(0, len(keys), batch_keys):
        batch = attached.subset(keys[start : start + batch_keys])
        unsigned_ok = all([unsigned_is_derived(batch[key]) for key in batch]) and unsigned_ok
    return {
        "omitted_category": omitted_category,
        "fitting_categories": list(fitting),
        "fitting_keys": keys,
        "n_omitted_keys": len(category_of) - len(keys),
        "label_keys_match": list(labels) == keys,
        "unsigned_ok": unsigned_ok,
        "tensors_sha256": [part.receipt["tensors_sha256"] for part in joined.parts],
    }


def _attached(source: CacheSource, plan: CategoryPlan, camera_policy: str) -> VerifiedSignedCache:
    plan.require_record(load_cohort_manifest(source.cohort_dir, camera_policy=camera_policy))
    require_full_cohort(source.cohort_dir)
    verified = verify_signed_cache(
        cache_dir=source.cache_dir, cohort_dir=source.cohort_dir, camera_policy=camera_policy
    )
    attached = attach_signed_cache(cache_dir=source.cache_dir, receipt=verified.receipt)
    if list(attached.keys) != list(verified.keys):
        raise ValueError("attached cache order differs from the verified order")
    return attached


def unsigned_is_derived(signed: np.ndarray) -> bool:
    """Check that U keeps agreement and missing and gives both signs their mean."""

    unsigned = unsigned_from_signed(signed)
    half = (0.5 * (signed[1] + signed[2])).astype(np.float32)
    return (
        unsigned.dtype == np.float32
        and unsigned.shape == signed.shape
        and np.array_equal(unsigned[0], signed[0])
        and np.array_equal(unsigned[3], signed[3])
        and np.array_equal(unsigned[1], half)
        and np.array_equal(unsigned[2], half)
    )

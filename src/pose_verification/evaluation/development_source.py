"""Accept a finished development run as the source of the two development categories.

The reserved run never renders these categories. It reads the development cohort and
cache in place, after checking that they are complete, belong to the same version and
renderer, and were made from the files of the current input receipt.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.category_plan import DEVELOPMENT_PLAN, TRANSFER
from pose_verification.datasets.inference_view import inference_paths
from pose_verification.datasets.input_receipt import MEASURED, SYNTHETIC, InputReceipt
from pose_verification.datasets.robi_inventory import shard_dir
from pose_verification.evaluation.cache_consume import CacheSource
from pose_verification.evaluation.feature_store import (
    COMPLETE_FILE,
    EXCLUDED_FILE,
    FULL_COVERAGE,
    require_cohort_sources,
)
from pose_verification.models.signed_reader import file_identity
from pose_verification.preprocessing.cohort_cache import CACHE_FOLDER
from pose_verification.preprocessing.storage import IntegrityError, read_json


def development_cache(run_dir: Path) -> CacheSource:
    return CacheSource(Path(run_dir) / CACHE_FOLDER, Path(run_dir) / "cohort")


def require_development_features(
    run_dir: Path,
    *,
    receipt: InputReceipt,
    identities: Mapping[str, object],
    renderer_identity: Mapping[str, object],
) -> dict[str, object]:
    """Check a development run and return the record that binds it. No scene is opened."""

    run_dir = Path(run_dir)
    real = receipt.scope == TRANSFER
    manifest, summary = (read_json(run_dir / name) for name in ("run_manifest.json", "summary.json"))
    cohort = read_json(run_dir / "cohort" / "cohort_manifest.json")
    inventory = receipt.inventory(DEVELOPMENT_PLAN.categories)
    expected = {
        "scope": "development" if real else "synthetic",
        "evidence_kind": MEASURED if real else SYNTHETIC,
        "qualifies_real_run": real,
        "specification_fingerprint": identities["specification_fingerprint"],
        "lock_sha256": identities["lock_sha256"],
        "renderer_identity": dict(renderer_identity),
        "ordered_view_keys": [view.view_key for view in inventory],
        "smoke_only": False,
        "bounded_views_per_category": None,
        "unlisted_sources": [],
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise IntegrityError(f"development run cannot be used: it differs on {name}")
    if (
        summary.get("status") != "complete"
        or summary.get("validation_matched") is not True
        or summary.get("coverage") != FULL_COVERAGE
        or cohort.get("coverage") != FULL_COVERAGE
    ):
        raise IntegrityError("development run is not a complete, validated cohort")
    shards = run_dir / "shards"
    require_cohort_sources(
        run_dir / "cohort", shards, inventory, renderer_identity, plan=DEVELOPMENT_PLAN
    )
    root = Path(receipt.root)
    for view in inventory:
        folder = shard_dir(shards, view)
        excluded = (folder / EXCLUDED_FILE).is_file()
        used = read_json(folder / (EXCLUDED_FILE if excluded else COMPLETE_FILE))["inputs"]
        verified = {
            name: receipt.files[path.relative_to(root).as_posix()]["sha256"]
            for name, path in inference_paths(root, view).items()
        }
        if used != verified:
            raise IntegrityError(f"development features used other inputs: {view.view_key}")
    index = read_json(run_dir / CACHE_FOLDER / "index.json")
    if index.get("cohort_fingerprint") != cohort["fingerprint"]:
        raise IntegrityError("development cache belongs to another cohort")
    return {
        "run_dir": str(run_dir.resolve()),
        "run_manifest_sha256": sha256_file(run_dir / "run_manifest.json"),
        "cohort_fingerprint": cohort["fingerprint"],
        "cache": file_identity(run_dir / CACHE_FOLDER),
    }

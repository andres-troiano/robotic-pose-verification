"""Small synthetic cohorts for transfer-protocol tests."""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pose_verification.datasets.cohort import COHORT_SCHEMA
from pose_verification.evaluation.development import write_csv
from pose_verification.evaluation.evidence_cache import (
    counts_from_maps,
    encode_candidate_map,
    write_view_cache,
)
from pose_verification.models.spatial_cache import _array_sha256, _maps_sha256, cache_paths
from pose_verification.models.spatial_maps import pooled_signed_tensor, preprocessing_fingerprint

from pose_verification.models.features import FractionFeatures
from pose_verification.protocol import sealing
from pose_verification.protocol.folds import (
    Candidate,
    Cohort,
    View,
    folds_from_specification,
    split_fold,
)
from pose_verification.protocol.specification import (
    ALL_CATEGORIES,
    GEAR_SENSITIVITY_LABEL,
    PRIMARY_LABEL,
    SENSITIVITY_LABELS,
    fingerprint,
)

from issued_lock_location import LOCKS


def pytest_configure(config) -> None:
    """Refuse local datasets and stored outputs in this process and in every subprocess.

    Only the known protocol locks and an explicitly configured native build stay readable.
    """

    data = [config.rootpath / name for name in ("data", "artifacts")]
    # Collection inspects the folders beside ``tests``, so these are left out of it too.
    config.option.ignore = [*(config.option.ignore or []), *(str(path) for path in data)]
    allowed = [config.rootpath / path for path in LOCKS]
    library = os.environ.get("POSE_VERIFICATION_NATIVE_LIBRARY")
    if library:
        path = config.rootpath / library
        allowed += [path, path.with_name("compile.json")]
    guard = str(config.rootpath / "tests" / "access_guard")
    os.environ.setdefault("POSE_VERIFICATION_FORBIDDEN_ROOTS", os.pathsep.join(map(str, data)))
    os.environ.setdefault("POSE_VERIFICATION_ALLOWED_FILES", os.pathsep.join(map(str, allowed)))
    inherited = [item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item]
    if guard not in inherited:
        os.environ["PYTHONPATH"] = os.pathsep.join([guard, *inherited])
    sys.path.insert(0, guard)
    import sitecustomize

    sitecustomize.install()


def features(key: str, view: str, support: float) -> FractionFeatures:
    rest = (1.0 - support) / 3.0
    return FractionFeatures(key, view, support, rest, rest, rest, support, 100, 100)


def synthetic_cohort(sizes: dict[str, int] | None = None, seed: int = 0) -> Cohort:
    rng = random.Random(seed)
    views, candidates = [], []
    for category in ALL_CATEGORIES:
        n = (sizes or {}).get(category, 3)
        for scene in (1, 2, 3):
            for v in range(2 + scene % 2):
                view = f"{category}|{scene}|Ensenso|PPF|{v}"
                views.append(View(view, category, scene))
                for i in range(n):
                    key = f"{view}|{i}"
                    candidates.append(Candidate(key, view, True, False, features(key, view, rng.random())))
    return Cohort(tuple(views), tuple(candidates))


def synthetic_labels(cohort: Cohort) -> dict[str, dict[str, bool]]:
    primary = {
        c.candidate_key: (c.features.support > 0.5 if c.features else False) for c in cohort.candidates
    }
    names = (PRIMARY_LABEL, *SENSITIVITY_LABELS, GEAR_SENSITIVITY_LABEL)
    return {name: dict(primary) for name in names}


def synthetic_scores(target: Cohort):
    keys = [c.candidate_key for c in target.eligible_candidates()]
    base = {c.candidate_key: c.features.support for c in target.eligible_candidates()}
    baselines = {
        "constant": {k: 0.4 for k in keys},
        "geometric_support": {k: base[k] for k in keys},
        "fraction_logistic": {k: 0.5 * base[k] + 0.2 for k in keys},
    }
    seeds = {
        m: {s: {k: min(1.0, base[k] * 0.9 + off + s / 1000) for k in keys} for s in (17, 29, 43)}
        for m, off in (("signed", 0.0), ("unsigned", 0.02))
    }
    return baselines, seeds




def write_sealed_run(run_dir: Path, specification, cohort: Cohort) -> dict:
    """Write every unit of a run from arithmetic scores. No model is fitted and no seal is made."""

    launch = {"schema": "transfer_launch", "evidence_kind": "arithmetic stand-in"}
    manifest = sealing.open_run(run_dir, specification, input_fingerprint=fingerprint(launch))
    sealing._write_json(run_dir / sealing.LAUNCH_FILE, launch)
    for fold in folds_from_specification(specification):
        _training, target = split_fold(cohort, fold)
        baselines, seeds = synthetic_scores(target)
        name = fold.target
        inputs = {
            "fold": name,
            "training": list(fold.training),
            "label_partitions": {category: f"labels of {category}" for category in fold.training},
        }
        shared = {"fold": name, "fold_inputs_sha256": fingerprint(inputs)}
        payloads = {
            f"inputs/{name}": {"fold_inputs.json": inputs},
            f"baselines/{name}": {"predictions.json": {**shared, "predictions": baselines}},
            **{
                f"seed/{name}/{seed}": {
                    "signed.pt": "stand-in",
                    "unsigned.pt": "stand-in",
                    "predictions.json": {
                        **shared,
                        "seed": seed,
                        "init_sha256": f"initial state {seed}",
                        "predictions": {method: seeds[method][seed] for method in seeds},
                    },
                }
                for seed in seeds["signed"]
            },
        }
        for unit, folder, _files in sealing.planned_units(run_dir, specification):
            if unit in payloads:
                for file, payload in payloads[unit].items():
                    sealing._write_json(folder / file, payload)
                sealing.complete_unit(folder, manifest, unit, list(payloads[unit]))
        sealing.seal_fold(
            run_dir,
            manifest,
            sealing.build_fold_predictions(specification, fold, target, baselines, seeds),
        )
    return manifest


def _synthetic_maps(kind: str) -> dict[str, np.ndarray]:
    silhouette = np.zeros((6, 6), dtype=bool)
    silhouette[1:5, 1:5] = True
    agreement = np.zeros((6, 6), dtype=bool)
    nearer = np.zeros((6, 6), dtype=bool)
    farther = np.zeros((6, 6), dtype=bool)
    missing = np.zeros((6, 6), dtype=bool)
    if kind == "positive":
        agreement[1:5, 1:5] = True
    else:
        farther[1:5, 1:5] = True
    return {
        "silhouette": silhouette,
        "agreement": agreement,
        "nearer": nearer,
        "farther": farther,
        "missing": missing,
    }


def write_synthetic_signed_cache(root: Path) -> tuple[Path, Path]:
    cohort = root / "cohort"
    cache = root / "cache"
    shard = root / "shard"
    cohort.mkdir(parents=True)
    cache.mkdir()
    shard.mkdir()
    keys = [
        "tube_fitting|1|Ensenso|PPF|1|0",
        "tube_fitting|1|Ensenso|PPF|1|1",
        "zigzag|1|Ensenso|PPF|1|0",
        "zigzag|1|Ensenso|PPF|1|1",
    ]
    kinds = ["positive", "negative", "positive", "negative"]
    rows = []
    identities = {}
    tensors = []
    by_view: dict[str, list] = {}
    for key, kind in zip(keys, kinds, strict=True):
        maps = _synthetic_maps(kind)
        counts = counts_from_maps(maps)
        view_key = key.rsplit("|", 1)[0]
        rows.append(
            {
                "candidate_key": key,
                "view_key": view_key,
                "category": view_key.split("|", 1)[0],
                "scene": "1",
                "valid_transform": "True",
                "eligible": "True",
                "off_image": "False",
                "silhouette_pixels": str(counts["silhouette_pixels"]),
                "agreement": str(counts["agreement"]),
                "nearer": str(counts["nearer"]),
                "farther": str(counts["farther"]),
                "missing": str(counts["missing"]),
            }
        )
        tensor = pooled_signed_tensor(maps)
        tensors.append(tensor)
        identities[key] = {
            "view_key": view_key,
            "status": "scored",
            "native_sha256": _maps_sha256(maps),
            "tensor_sha256": _array_sha256(tensor),
        }
        by_view.setdefault(view_key, []).append(
            encode_candidate_map(
                candidate_key=key,
                evidence=maps,
                native_shape=(6, 6),
                valid_transform=True,
            )
        )
    sources = {}
    for view_key, items in by_view.items():
        view_shard = shard / view_key.replace("|", "_")
        write_view_cache(view_shard / "evidence.npz", items, native_shape=(6, 6))
        sources[view_key] = {"shard": str(view_shard)}
    write_csv(cohort / "candidates.csv", rows)
    (cohort / "view_sources.json").write_text(json.dumps(sources), encoding="utf-8")
    (cohort / "fitting_eligible_index.json").write_text(json.dumps({"keys": keys}), encoding="utf-8")
    (cohort / "cohort_manifest.json").write_text(
        json.dumps(
            {
                "schema": COHORT_SCHEMA,
                "camera_policy": "gram",
                "fingerprint": "synthetic-cohort",
            }
        ),
        encoding="utf-8",
    )
    paths = cache_paths(cache)
    np.save(paths["tensors"], np.stack(tensors, axis=0).astype(np.float32))
    paths["index"].write_text(
        json.dumps(
            {
                "schema": "signed_spatial_cache_v1",
                "cohort_fingerprint": "synthetic-cohort",
                "preprocessing_fingerprint": preprocessing_fingerprint(),
                "camera_policy": "gram",
                "n_keys": len(keys),
                "keys": keys,
                "shape": [len(keys), 4, 64, 64],
                "dtype": "float32",
                "identities": identities,
            }
        ),
        encoding="utf-8",
    )
    return cohort, cache


@pytest.fixture
def synthetic_signed_cache(tmp_path: Path):
    return write_synthetic_signed_cache(tmp_path)


@pytest.fixture
def synthetic_signed_cache_factory():
    return write_synthetic_signed_cache


@pytest.fixture
def synthetic():
    return SimpleNamespace(
        features=features,
        cohort=synthetic_cohort,
        labels=synthetic_labels,
        scores=synthetic_scores,
        sealed_run=write_sealed_run,
    )

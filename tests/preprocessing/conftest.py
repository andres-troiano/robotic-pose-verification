"""Synthetic development cohort for preprocessing tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pose_verification.datasets.archives import sha256_file
from pose_verification.datasets.cohort import COHORT_SCHEMA, cohort_fingerprint
from pose_verification.evaluation.development import write_csv
from pose_verification.evaluation.evidence_cache import counts_from_maps, encode_candidate_map, write_view_cache
from pose_verification.evaluation.shards import REQUIRED_OUTPUTS, write_completion_marker
from pose_verification.geometry.transforms import camera_policy_record
from pose_verification.preprocessing.bundle import build_bundle


def synthetic_maps(seed: int, shape=(12, 16)) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    silhouette = np.zeros(shape, dtype=bool)
    silhouette[2:9, 3:3 + 4 + seed % 6] = True
    codes = rng.integers(0, 4, size=shape)
    maps = {"silhouette": silhouette}
    for i, name in enumerate(("agreement", "nearer", "farther", "missing")):
        maps[name] = silhouette & (codes == i)
    return maps


def make_cohort(root: Path, layout: dict[str, list[bool]]) -> Path:
    cohort = root / "cohort"
    cohort.mkdir(parents=True)
    rows, sources, fitting = [], {}, []
    seed = 0
    for view_key, flags in layout.items():
        shard = root / "shards" / view_key.replace("|", "_")
        shard.mkdir(parents=True)
        maps = []
        for i, valid in enumerate(flags):
            key = f"{view_key}|{i}"
            seed += 1
            evidence = synthetic_maps(seed) if valid else None
            maps.append(encode_candidate_map(candidate_key=key, evidence=evidence, native_shape=(12, 16),
                                             valid_transform=valid))
            counts = counts_from_maps(evidence) if valid else dict.fromkeys(
                ("silhouette_pixels", "agreement", "nearer", "farther", "missing"), 0)
            rows.append({"view_key": view_key, "candidate_key": key, "valid_transform": str(valid),
                         "eligible": str(valid), "off_image": "False",
                         **{k: str(v) for k, v in counts.items()}})
            if valid:
                fitting.append(key)
        write_view_cache(shard / "evidence.npz", maps, native_shape=(12, 16))
        for name in REQUIRED_OUTPUTS:
            if not (shard / name).exists():
                (shard / name).write_text("label_10pct\n", encoding="utf-8")
        write_completion_marker(shard, view_key=view_key, ppf_policy="oriented", diagnostics="lean",
                                inputs={"depth": "x"}, camera_policy="gram")
        sources[view_key] = {"shard": str(shard.relative_to(root)), "inputs": {"depth": "x"},
                             "outputs_sha256": sha256_file(shard / "COMPLETE.json")}
    admitted = list(layout)
    manifest = {
        "schema": COHORT_SCHEMA,
        "camera_policy": camera_policy_record("gram"),
        "admitted_view_keys": admitted,
        "excluded_view_keys": [],
        "fingerprint": cohort_fingerprint(camera_policy="gram", admitted_keys=admitted, excluded_keys=[],
                                          fitting_keys=fitting,
                                          source_hashes={k: v["outputs_sha256"] for k, v in sources.items()}),
    }
    (cohort / "cohort_manifest.json").write_text(json.dumps(manifest))
    (cohort / "view_sources.json").write_text(json.dumps(sources))
    (cohort / "fitting_eligible_index.json").write_text(json.dumps({"keys": fitting}))
    write_csv(cohort / "candidates.csv", rows)
    write_csv(cohort / "views.csv", [{"view_key": k, "acceptable_10pct": "1"} for k in admitted])
    write_csv(cohort / "references.csv", [{"candidate_key": fitting[0], "label_10pct": "True"}])
    return cohort


LAYOUT = {
    "tube_fitting|1|Ensenso|PPF|0": [True] * 5,
    "tube_fitting|1|Ensenso|PPF|1": [True] * 2,
    "tube_fitting|1|Ensenso|PPF|2": [True] * 3,
    "tube_fitting|2|Ensenso|PPF|0": [True] * 4,
    "zigzag|1|Ensenso|PPF|0": [True, False],
    "zigzag|1|Ensenso|PPF|1": [],
    "zigzag|1|Ensenso|PPF|2": [True] * 2,
    "zigzag|2|Ensenso|PPF|0": [True],
}


@pytest.fixture
def workload(tmp_path: Path):
    cohort = make_cohort(tmp_path, LAYOUT)
    bundle_dir = tmp_path / "bundle"
    bundle = build_bundle(cohort, bundle_dir, source_root=tmp_path, camera_policy="gram", views_per_scene=None)
    return SimpleNamespace(root=tmp_path, cohort=cohort, bundle_dir=bundle_dir, bundle=bundle)

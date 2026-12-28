from pathlib import Path

import numpy as np
import pytest

from pose_verification.evaluation.evidence_cache import encode_candidate_map, write_view_cache
from pose_verification.models.spatial_cache import CACHE_SCHEMA, cache_paths
from pose_verification.models.spatial_maps import pooled_signed_tensor, preprocessing_fingerprint


def test_stale_or_incomplete_spatial_cache_is_refused(tmp_path: Path) -> None:
    from pose_verification.models.spatial_cache import load_signed_spatial_cache

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        load_signed_spatial_cache(
            cache_dir=cache_dir,
            cohort_dir=tmp_path / "missing",
            camera_policy="gram",
        )


def test_preprocessing_fingerprint_changes_with_the_contract(tmp_path: Path) -> None:
    first = preprocessing_fingerprint()
    second = preprocessing_fingerprint()
    assert first == second
    assert CACHE_SCHEMA == "signed_spatial_cache_v1"
    maps = {
        "silhouette": np.array([[True, True], [False, True]]),
        "agreement": np.array([[True, False], [False, False]]),
        "nearer": np.array([[False, True], [False, False]]),
        "farther": np.array([[False, False], [False, False]]),
        "missing": np.array([[False, False], [False, True]]),
    }
    tensor = pooled_signed_tensor(maps)
    assert tensor.shape == (4, 64, 64)
    assert tensor.dtype == np.float32
    cached = encode_candidate_map(
        candidate_key="view|0",
        evidence=maps,
        native_shape=(2, 2),
        valid_transform=True,
    )
    path = tmp_path / "evidence.npz"
    write_view_cache(path, [cached], native_shape=(2, 2))
    assert cache_paths(tmp_path)["tensors"].name == "signed_tensors.npy"

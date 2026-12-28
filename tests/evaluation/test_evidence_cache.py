import numpy as np

from pose_verification.evaluation.evidence_cache import (
    CODE_AGREEMENT,
    CODE_MISSING,
    STATUS_OFF_IMAGE,
    encode_candidate_map,
    read_view_cache,
    restore_native_maps,
    verify_cached_candidate,
    write_view_cache,
)
from pose_verification.evaluation.support import evidence_maps, score_rendered_support
from pose_verification.geometry.camera import DepthMap
from pose_verification.rendering.depth import RenderResult


def test_cropped_cache_restores_native_masks_and_counts(tmp_path) -> None:
    measured = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 12.5, 8.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    rendered_depth = np.array(
        [
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 10.0, 10.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    depth = DepthMap(depth_mm=measured, missing_mask=measured == 0)
    rendered = RenderResult(depth_mm=rendered_depth, silhouette=rendered_depth > 0)
    evidence = evidence_maps(depth, rendered)
    support = score_rendered_support(depth, rendered)
    cached = encode_candidate_map(
        candidate_key="view|0",
        evidence=evidence,
        native_shape=measured.shape,
        valid_transform=True,
    )
    assert cached.crop is not None
    assert cached.origin_row == 0
    assert cached.origin_col == 1
    assert cached.crop[0, 0] == CODE_MISSING
    restored = restore_native_maps(cached)
    assert np.array_equal(restored["silhouette"], evidence["silhouette"])
    assert np.array_equal(restored["missing"], evidence["missing"])
    verify_cached_candidate(
        cached,
        evidence,
        {
            "silhouette_pixels": support.silhouette_pixels,
            "agreement": support.agreement,
            "nearer": support.nearer,
            "farther": support.farther,
            "missing": support.missing,
        },
    )
    path = tmp_path / "evidence.npz"
    write_view_cache(path, [cached], native_shape=measured.shape)
    loaded = read_view_cache(path)[0]
    assert np.array_equal(loaded.crop, cached.crop)
    assert CODE_MISSING in set(loaded.crop.reshape(-1))


def test_off_image_cache_has_explicit_status() -> None:
    evidence = {
        "silhouette": np.zeros((2, 2), dtype=bool),
        "agreement": np.zeros((2, 2), dtype=bool),
        "nearer": np.zeros((2, 2), dtype=bool),
        "farther": np.zeros((2, 2), dtype=bool),
        "missing": np.zeros((2, 2), dtype=bool),
    }
    cached = encode_candidate_map(
        candidate_key="view|1",
        evidence=evidence,
        native_shape=(2, 2),
        valid_transform=True,
    )
    assert cached.status == STATUS_OFF_IMAGE
    restored = restore_native_maps(cached)
    assert int(restored["silhouette"].sum()) == 0

import numpy as np
import pytest

from pose_verification.models.spatial_maps import (
    area_pool,
    native_channel_fractions,
    pooled_channel_fractions,
    pooled_signed_tensor,
    signed_channels_from_maps,
    square_crop_channels,
    unsigned_from_signed,
)


def _maps_from_channels(channels: np.ndarray) -> dict[str, np.ndarray]:
    occupancy = channels.sum(axis=0) > 0
    return {
        "silhouette": occupancy,
        "agreement": channels[0] > 0,
        "nearer": channels[1] > 0,
        "farther": channels[2] > 0,
        "missing": channels[3] > 0,
    }


def test_square_crop_centers_and_puts_odd_padding_on_bottom_or_right() -> None:
    channels = np.zeros((4, 5, 7), dtype=np.float32)
    channels[0, 1:4, 2:5] = 1.0  # height 3, width 3, already square
    square = square_crop_channels(channels)
    assert square.shape == (4, 3, 3)

    wide = np.zeros((4, 4, 6), dtype=np.float32)
    wide[1, 1:3, 1:6] = 1.0  # height 2, width 5
    padded = square_crop_channels(wide)
    assert padded.shape == (4, 5, 5)
    assert padded[:, 0, :].sum() == 0.0
    assert padded[:, 1:3, :].sum() == 10.0
    assert padded[:, 3:, :].sum() == 0.0
    # leftover row after centering one pad on top goes to the bottom
    assert padded[:, 4, :].sum() == 0.0


def test_odd_extra_pixel_goes_to_bottom_and_right() -> None:
    channels = np.zeros((4, 3, 4), dtype=np.float32)
    channels[2, 0:2, 0:3] = 1.0  # height 2, width 3, side 3
    padded = square_crop_channels(channels)
    assert padded.shape == (4, 3, 3)
    assert padded[2, 0, 0] == 1.0
    assert padded[:, 2, :].sum() == 0.0
    assert padded[:, :, 0:3].sum() == padded.sum()


def test_area_pool_conserves_native_fractions_including_noninteger_scales() -> None:
    channels = np.zeros((4, 5, 7), dtype=np.float32)
    channels[0, 0:3, 0:4] = 1.0
    channels[1, 0:3, 4:6] = 1.0
    channels[2, 3:5, 0:3] = 1.0
    channels[3, 3:5, 3:7] = 1.0
    maps = _maps_from_channels(channels)
    pooled = pooled_signed_tensor(maps, size=4)
    native = native_channel_fractions(square_crop_channels(signed_channels_from_maps(maps)))
    pooled_frac = pooled_channel_fractions(pooled)
    for name in native:
        assert pooled_frac[name] == pytest.approx(native[name], abs=1e-5)
    occupancy = area_pool(square_crop_channels(signed_channels_from_maps(maps)).sum(axis=0), size=4)
    assert np.allclose(pooled.sum(axis=0), occupancy, atol=1e-5)


def test_area_pool_matches_explicit_overlap_on_noninteger_scales() -> None:
    values = np.arange(15, dtype=np.float64).reshape(3, 5)
    pooled = area_pool(values, size=2)
    brute = np.empty((2, 2), dtype=np.float64)
    row_edges = np.linspace(0.0, 3.0, 3)
    col_edges = np.linspace(0.0, 5.0, 3)
    for row in range(2):
        for col in range(2):
            y0, y1 = row_edges[row], row_edges[row + 1]
            x0, x1 = col_edges[col], col_edges[col + 1]
            total = 0.0
            for src_row in range(3):
                for src_col in range(5):
                    overlap_y = max(0.0, min(y1, src_row + 1) - max(y0, src_row))
                    overlap_x = max(0.0, min(x1, src_col + 1) - max(x0, src_col))
                    total += values[src_row, src_col] * overlap_y * overlap_x
            brute[row, col] = total / ((y1 - y0) * (x1 - x0))
    assert np.allclose(pooled, brute, atol=1e-6)


def test_area_pool_averages_fractional_boundary_pixels() -> None:
    values = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    pooled = area_pool(values, size=1)
    assert pooled.shape == (1, 1)
    assert pooled[0, 0] == pytest.approx(0.25)
    three = np.array([[1.0, 1.0, 0.0]], dtype=np.float64)
    half = area_pool(three, size=2)
    assert half[0, 0] == pytest.approx(1.0)
    assert 0.0 < half[0, 1] < 1.0


def test_unsigned_maps_drop_sign_and_keep_totals() -> None:
    signed = np.zeros((4, 2, 2), dtype=np.float32)
    signed[0] = 0.2
    signed[1] = np.array([[0.8, 0.1], [0.0, 0.4]], dtype=np.float32)
    signed[2] = np.array([[0.0, 0.5], [0.7, 0.1]], dtype=np.float32)
    signed[3] = 0.0
    unsigned = unsigned_from_signed(signed)
    swapped = signed.copy()
    swapped[1], swapped[2] = signed[2].copy(), signed[1].copy()
    unsigned_swapped = unsigned_from_signed(swapped)
    assert np.allclose(unsigned, unsigned_swapped)
    assert np.allclose(unsigned[0], signed[0])
    assert np.allclose(unsigned[3], signed[3])
    assert np.allclose(unsigned[1] + unsigned[2], signed[1] + signed[2])
    assert np.allclose(unsigned.sum(axis=0), signed.sum(axis=0))
    assert not np.allclose(unsigned[1], signed[1])

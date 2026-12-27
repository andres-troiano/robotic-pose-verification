"""Diagnostic overlays of signed depth evidence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pose_verification.evaluation.support import SupportScore

CLASS_COLORS = {
    "agreement": (46, 160, 67),
    "nearer": (52, 120, 246),
    "farther": (214, 69, 65),
    "missing": (150, 150, 150),
}


def write_candidate_overlay(
    path: Path,
    measured_depth_mm: np.ndarray,
    evidence_a: dict[str, np.ndarray],
    evidence_b: dict[str, np.ndarray],
    score_a: SupportScore,
    score_b: SupportScore,
    *,
    title_a: str,
    title_b: str,
    error_a_mm: float,
    error_b_mm: float,
) -> None:
    crop = _common_crop(evidence_a["silhouette"] | evidence_b["silhouette"], pad=16)
    panel_a = _panel(measured_depth_mm, evidence_a, crop)
    panel_b = _panel(measured_depth_mm, evidence_b, crop)
    locator = _locator(
        measured_depth_mm,
        evidence_a["silhouette"],
        evidence_b["silhouette"],
        crop,
    )
    header_h = 78
    footer_h = 72
    gap = 12
    width = panel_a.shape[1] + panel_b.shape[1] + locator.shape[1] + gap * 4
    height = header_h + max(panel_a.shape[0], panel_b.shape[0], locator.shape[0]) + footer_h
    canvas = Image.new("RGB", (width, height), (18, 18, 18))
    canvas.paste(Image.fromarray(panel_a), (gap, header_h))
    canvas.paste(Image.fromarray(panel_b), (gap * 2 + panel_a.shape[1], header_h))
    canvas.paste(
        Image.fromarray(locator),
        (gap * 3 + panel_a.shape[1] + panel_b.shape[1], header_h),
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (gap, 8),
        "Derived from ROBI, Yang et al. 2021, CC BY-NC-SA 4.0. Overlays are reconstructed.",
        fill=(230, 230, 230),
        font=font,
    )
    draw.text((gap, 28), _caption(title_a, score_a, error_a_mm), fill=(230, 230, 230), font=font)
    draw.text((gap, 44), _caption(title_b, score_b, error_b_mm), fill=(230, 230, 230), font=font)
    draw.text(
        (gap * 3 + panel_a.shape[1] + panel_b.shape[1], 28),
        "full-view locator",
        fill=(230, 230, 230),
        font=font,
    )
    _draw_legend(draw, gap, height - footer_h + 18, font, width)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _caption(title: str, score: SupportScore, error_mm: float) -> str:
    return (
        f"{title}: support {score.score:.3f}, max error {error_mm:.3f} mm, "
        f"A/N/F/M {score.agreement}/{score.nearer}/{score.farther}/{score.missing} "
        f"of {score.silhouette_pixels}"
    )


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    font: ImageFont.ImageFont,
    width: int,
) -> None:
    items = [
        ("agreement", CLASS_COLORS["agreement"]),
        ("nearer return", CLASS_COLORS["nearer"]),
        ("farther return", CLASS_COLORS["farther"]),
        ("missing return", CLASS_COLORS["missing"]),
        ("candidate A locator", (214, 69, 65)),
        ("candidate B locator", (46, 160, 67)),
    ]
    cursor = x
    row = y
    for label, color in items:
        needed = 16 + 7 * len(label) + 18
        if cursor + needed > width - x:
            cursor = x
            row += 18
        draw.rectangle([cursor, row, cursor + 12, row + 12], fill=color)
        draw.text((cursor + 16, row - 1), label, fill=(230, 230, 230), font=font)
        cursor += needed


def _common_crop(mask: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    rows, cols = np.where(mask)
    if rows.size == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    r0 = max(int(rows.min()) - pad, 0)
    r1 = min(int(rows.max()) + pad + 1, mask.shape[0])
    c0 = max(int(cols.min()) - pad, 0)
    c1 = min(int(cols.max()) + pad + 1, mask.shape[1])
    return r0, r1, c0, c1


def _panel(
    measured_depth_mm: np.ndarray,
    evidence: dict[str, np.ndarray],
    crop: tuple[int, int, int, int],
) -> np.ndarray:
    r0, r1, c0, c1 = crop
    depth = measured_depth_mm[r0:r1, c0:c1]
    finite = depth[depth > 0]
    if finite.size:
        lo, hi = np.percentile(finite, [2, 98])
        scale = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    else:
        scale = np.zeros_like(depth)
    rgb = (np.stack([scale, scale, scale], axis=-1) * 180).astype(np.uint8)
    for name, color in CLASS_COLORS.items():
        rgb[evidence[name][r0:r1, c0:c1]] = color
    return rgb


def _locator(
    measured_depth_mm: np.ndarray,
    silhouette_a: np.ndarray,
    silhouette_b: np.ndarray,
    crop: tuple[int, int, int, int],
) -> np.ndarray:
    depth = measured_depth_mm
    finite = depth[depth > 0]
    if finite.size:
        lo, hi = np.percentile(finite, [2, 98])
        scale = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    else:
        scale = np.zeros_like(depth)
    image = (np.stack([scale, scale, scale], axis=-1) * 180).astype(np.uint8)
    image[silhouette_a] = (214, 69, 65)
    image[silhouette_b] = (46, 160, 67)
    r0, r1, c0, c1 = crop
    image[r0:r1, c0] = (255, 220, 0)
    image[r0:r1, min(c1 - 1, image.shape[1] - 1)] = (255, 220, 0)
    image[r0, c0:c1] = (255, 220, 0)
    image[min(r1 - 1, image.shape[0] - 1), c0:c1] = (255, 220, 0)
    return image[::4, ::4]

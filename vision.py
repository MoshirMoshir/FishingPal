"""Screen capture + color detection for the Palworld fishing minigame.

This module is deliberately free of any game-input or display dependencies so
the detection math can be unit-tested headless. Run `python vision.py` for a
synthetic self-test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class Band:
    """Horizontal extent of a detected color band (region-local pixels)."""

    left: int
    right: int
    center: float
    pixels: int

    @property
    def width(self) -> int:
        return self.right - self.left + 1


class ScreenGrabber:
    """Fast capture of a fixed screen rectangle as a BGR image."""

    def __init__(self, region: dict):
        import mss  # imported lazily so vision can be tested without a display

        self.region = region
        self._sct = mss.mss()

    def grab(self) -> np.ndarray:
        raw = np.asarray(self._sct.grab(self.region))  # BGRA
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def color_mask(bgr: np.ndarray, lower, upper) -> np.ndarray:
    """Binary mask of pixels whose HSV falls in [lower, upper]."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.asarray(lower, np.uint8), np.asarray(upper, np.uint8))
    # Knock out salt-and-pepper noise so stray pixels don't widen detections.
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _column_profile(mask: np.ndarray) -> np.ndarray:
    """Number of matching pixels stacked in each column (x)."""
    return (mask > 0).sum(axis=0).astype(np.int32)


def _band_extent(profile: np.ndarray, min_col: int, bridge: int) -> Optional[Tuple[int, int]]:
    """Left/right of the widest cluster of columns with >= `min_col` pixels.

    Columns separated by gaps no larger than `bridge` are merged into one cluster
    (so the marker sitting on the bar doesn't split it), and the widest cluster
    wins (so a stray blob elsewhere in the region is ignored).
    """
    qual = np.flatnonzero(profile >= min_col)
    if qual.size == 0:
        return None
    splits = np.flatnonzero(np.diff(qual) > bridge)
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [qual.size - 1]))
    k = int(np.argmax(qual[ends] - qual[starts]))
    return int(qual[starts[k]]), int(qual[ends[k]])


def find_band(
    mask: np.ndarray,
    min_pixels: int,
    min_col: Optional[int] = None,
    bridge: Optional[int] = None,
) -> Optional[Band]:
    """Find the dominant horizontal band (e.g. the green safe zone).

    A column counts toward the band when it has at least `min_col` matching pixels
    stacked vertically. By default `min_col` is set relative to the band's own
    thickness (its tallest column), so a generously sized capture region doesn't
    stop a comparatively thin bar from being detected. The center is the
    pixel-weighted mean across the band's extent.
    """
    profile = _column_profile(mask)
    if profile.size == 0:
        return None
    peak = int(profile.max())
    if peak == 0:
        return None
    if min_col is None:
        min_col = max(3, int(0.35 * peak))
    if bridge is None:
        bridge = max(10, mask.shape[1] // 40)
    extent = _band_extent(profile, min_col, bridge)
    if extent is None:
        return None
    left, right = extent
    seg = profile[left:right + 1]
    total = int(seg.sum())
    if total < min_pixels:
        return None
    xs = np.arange(left, right + 1)
    center = float((xs * seg).sum() / total)
    return Band(left=left, right=right, center=center, pixels=total)


def find_marker_x(mask: np.ndarray, min_pixels: int) -> Optional[float]:
    """Pixel-weighted horizontal center of a small marker (the fish/line)."""
    profile = _column_profile(mask)
    total = int(profile.sum())
    if total < min_pixels:
        return None
    xs = np.arange(len(profile))
    return float((xs * profile).sum() / total)


def annotate(bgr: np.ndarray, band: Optional[Band], fish_x: Optional[float]) -> np.ndarray:
    """Draw detection overlays (used by the calibrate tool)."""
    out = bgr.copy()
    h = out.shape[0]
    if band is not None:
        cv2.rectangle(out, (band.left, 0), (band.right, h - 1), (0, 255, 0), 1)
        cv2.line(out, (int(band.center), 0), (int(band.center), h - 1), (0, 200, 0), 1)
    if fish_x is not None:
        cv2.line(out, (int(fish_x), 0), (int(fish_x), h - 1), (0, 0, 255), 2)
    return out


def _self_test() -> None:
    """Synthetic check of the detection math — no screen/game needed."""
    img = np.zeros((120, 760, 3), np.uint8)
    cv2.rectangle(img, (200, 10), (360, 110), (0, 255, 0), -1)  # green zone 200-360
    cv2.circle(img, (520, 60), 12, (0, 255, 255), -1)  # yellow fish near x=520

    green = color_mask(img, (38, 70, 70), (85, 255, 255))
    fish = color_mask(img, (20, 110, 110), (37, 255, 255))

    band = find_band(green, min_pixels=150)
    fish_x = find_marker_x(fish, min_pixels=12)
    assert band is not None, "green band not detected"
    assert fish_x is not None, "fish not detected"
    assert 275 <= band.center <= 285, f"band center off: {band.center}"
    assert 508 <= fish_x <= 532, f"fish center off: {fish_x}"
    assert abs(band.width - 161) <= 4, f"band width off: {band.width}"

    # A THIN bar inside a TALL capture region must still be found (the fix for
    # detection dropping out when the region is drawn much taller than the bar).
    tall = np.zeros((200, 600, 3), np.uint8)
    cv2.rectangle(tall, (150, 92), (380, 110), (0, 255, 0), -1)  # 18px bar in 200px
    tb = find_band(color_mask(tall, (38, 70, 70), (85, 255, 255)), min_pixels=150)
    assert tb is not None and 255 <= tb.center <= 275, f"thin bar in tall region: {tb}"

    # The marker sitting on the bar (a gap in the green) must not split the band.
    notch = np.zeros((120, 760, 3), np.uint8)
    cv2.rectangle(notch, (200, 40), (360, 80), (0, 255, 0), -1)
    cv2.rectangle(notch, (276, 30), (284, 90), (0, 0, 0), -1)  # 8px gap at center
    nb = find_band(color_mask(notch, (38, 70, 70), (85, 255, 255)), min_pixels=150)
    assert nb is not None and 275 <= nb.center <= 285, f"notch split the band: {nb}"

    # Sparse stray pixels must not be mistaken for a band.
    noise = np.zeros((120, 760), np.uint8)
    noise[10, 100] = noise[50, 400] = noise[80, 700] = 255
    assert find_band(noise, min_pixels=150) is None, "noise read as a band"

    print("vision self-test OK  ->  band.center=%.1f width=%d  fish_x=%.1f"
          % (band.center, band.width, fish_x))


if __name__ == "__main__":
    _self_test()

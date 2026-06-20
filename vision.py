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


def _largest_run(active: np.ndarray) -> Optional[Tuple[int, int]]:
    """Return [start, end) of the longest contiguous True run, or None."""
    if not active.any():
        return None
    a = active.astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], a, [0]))))
    starts, ends = edges[0::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def find_band(mask: np.ndarray, min_pixels: int, min_col: Optional[int] = None) -> Optional[Band]:
    """Find the dominant horizontal band (e.g. the green safe zone).

    A column counts as part of the band when it has at least `min_col` matching
    pixels stacked vertically; the band is the widest contiguous run of such
    columns. The returned center is pixel-weighted within that run.
    """
    if min_col is None:
        # The bar fills most of the capture height; require a solid column.
        min_col = max(1, mask.shape[0] // 4)
    profile = _column_profile(mask)
    run = _largest_run(profile >= min_col)
    if run is None:
        return None
    left, end = run
    seg = profile[left:end]
    total = int(seg.sum())
    if total < min_pixels:
        return None
    xs = np.arange(left, end)
    center = float((xs * seg).sum() / total)
    return Band(left=left, right=end - 1, center=center, pixels=total)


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

    # Marker far to one side must not be picked up as the wide band.
    only_fish = color_mask(img, (20, 110, 110), (37, 255, 255))
    assert find_band(only_fish, min_pixels=150) is None, "fish leaked into band detector"

    print("vision self-test OK  ->  band.center=%.1f width=%d  fish_x=%.1f"
          % (band.center, band.width, fish_x))


if __name__ == "__main__":
    _self_test()

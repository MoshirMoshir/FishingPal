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
    """Horizontal center of the fish/line marker: the largest blob in `mask`.

    Using the biggest connected component (not the mean of every matching pixel)
    keeps a few stray background pixels of the same color — e.g. sunset yellows —
    from dragging the reported position around.
    """
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[i, cv2.CC_STAT_AREA]) < min_pixels:
        return None
    return float(centroids[i][0])


def row_extent(mask: np.ndarray, min_frac: float = 0.4) -> Optional[Tuple[int, int]]:
    """Top/bottom rows occupied by the dominant horizontal band in `mask`."""
    profile = (mask > 0).sum(axis=1).astype(np.int32)
    peak = int(profile.max()) if profile.size else 0
    if peak == 0:
        return None
    rows = np.flatnonzero(profile >= max(1, int(min_frac * peak)))
    if rows.size == 0:
        return None
    return int(rows.min()), int(rows.max())


def find_line_x(mask: np.ndarray, rows: Tuple[int, int], min_pixels: int,
                solid_frac: float = 0.45, bridge: Optional[int] = None,
                near_x: Optional[float] = None) -> Optional[float]:
    """Center x of the solid vertical marker line within the bar's rows.

    The line fills most of the bar's height in one place; background leakage of
    the same color is scattered (few pixels stacked per column). Requiring a tall
    per-column fill isolates solid vertical runs. Among those runs, pick the one
    nearest ``near_x`` if given (continuity tracking — ignore other lines), else
    the most-solid one. Returns None if no solid vertical run is present.
    """
    top, bot = rows
    height = bot - top + 1
    cover = (mask[top:bot + 1] > 0).sum(axis=0).astype(np.int32)
    if cover.size == 0:
        return None
    peak = int(cover.max())
    if peak == 0:
        return None
    threshold = max(1, int(solid_frac * height), int(0.5 * peak))
    qual = np.flatnonzero(cover >= threshold)
    if qual.size == 0:
        return None
    if bridge is None:
        bridge = max(2, mask.shape[1] // 60)
    splits = np.flatnonzero(np.diff(qual) > bridge)
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [qual.size - 1]))

    def cluster_center(s, e):
        a, b = int(qual[s]), int(qual[e])
        seg = cover[a:b + 1].astype(np.int64)
        return a, b, float((np.arange(a, b + 1) * seg).sum() / seg.sum()), int(seg.sum())

    clusters = [cluster_center(s, e) for s, e in zip(starts, ends)]
    if near_x is not None:  # continuity: the run nearest the tracked position
        left, right, _, _ = min(clusters, key=lambda c: abs(c[2] - near_x))
    else:  # acquisition: the run holding the most-solid column
        peak_col = int(np.argmax(cover))
        match = [c for c in clusters if c[0] <= peak_col <= c[1]]
        left, right, _, _ = match[0] if match else max(clusters, key=lambda c: c[1] - c[0])
    seg = cover[left:right + 1].astype(np.int64)
    if int(seg.sum()) < min_pixels:
        return None
    return float((np.arange(left, right + 1) * seg).sum() / seg.sum())


def find_icon_x(fish_mask: np.ndarray, bar_rows: Tuple[int, int], min_pixels: int,
                min_width: int = 12) -> Optional[float]:
    """Center x of the fish icon hovering just above the bar.

    The icon is a wide (~100px) solid shape of the marker color sitting above the
    bar, centered on the line. Searching the band of rows just above the bar for
    the widest horizontal cluster finds it — a big, distinctive landmark that the
    thin line and scattered background can't fake. Returns None if absent.
    """
    top, bot = bar_rows
    search = max(20, int(0.6 * (bot - top + 1)))
    icon_top = max(0, top - search)
    if icon_top >= top:
        return None
    band = find_band(fish_mask[icon_top:top], min_pixels)
    if band is None or band.width < max(min_width, fish_mask.shape[1] // 16):
        return None
    return band.center


def detect(bgr, green_range, fish_range, min_band_pixels, min_fish_pixels,
           track_in_bar: bool = True, require_icon: bool = False):
    """Locate the green zone and the marker in a captured region.

    Returns ``(band, fish_x, green_mask, fish_mask)``. With ``track_in_bar`` the
    marker is the solid vertical line inside the bar's rows, falling back to the
    fish icon above the bar when the line can't be read. With ``require_icon`` a
    detection only counts when that icon is present — a strong filter against
    false positives (e.g. green foliage while walking).
    """
    green_mask = color_mask(bgr, *green_range)
    band = find_band(green_mask, min_band_pixels)
    fish_mask = color_mask(bgr, *fish_range)
    if track_in_bar and band is not None:
        rows = row_extent(green_mask)
        if rows is not None:
            top, bot = rows
            line_x = find_line_x(fish_mask, rows, min_fish_pixels)
            icon_x = find_icon_x(fish_mask, rows, min_fish_pixels)
            fish_x = line_x if line_x is not None else icon_x
            if require_icon and icon_x is None:
                fish_x = None
            search = max(20, int(0.6 * (bot - top + 1)))
            used = fish_mask.copy()
            used[:max(0, top - search)] = 0
            used[bot + 1:] = 0
            return band, fish_x, green_mask, used
    return band, find_marker_x(fish_mask, min_fish_pixels), green_mask, fish_mask


class MinigameTracker:
    """Acquire the minigame by its start pattern — a green bar of the expected
    height with the line within it — then follow *that* line by continuity, so
    background lines/noise and thin health bars (same green, much thinner) can't
    steal the track. Stateful; call reset() between catches/sessions.

    update() returns ``(band, line_x, green_mask, fish_mask)``; ``line_x`` is the
    tracked line (None until the start pattern is seen / while briefly lost).
    """

    def __init__(self, green_range, fish_range, min_band_pixels, min_fish_pixels,
                 min_bar_h_frac=0.25, acquire_margin_frac=0.15, max_jump_frac=0.6,
                 track_grace=5):
        self.green_range = green_range
        self.fish_range = fish_range
        self.min_band_pixels = min_band_pixels
        self.min_fish_pixels = min_fish_pixels
        self.min_bar_h_frac = min_bar_h_frac
        self.acquire_margin_frac = acquire_margin_frac
        self.max_jump_frac = max_jump_frac
        self.track_grace = track_grace
        self.reset()

    def reset(self):
        self.tracked_x = None
        self._misses = 0

    @property
    def tracking(self) -> bool:
        return self.tracked_x is not None

    def update(self, bgr):
        green_mask = color_mask(bgr, *self.green_range)
        fish_mask = color_mask(bgr, *self.fish_range)
        band = find_band(green_mask, self.min_band_pixels)
        rows = row_extent(green_mask) if band is not None else None
        bar_ok = (band is not None and rows is not None
                  and (rows[1] - rows[0] + 1) >= self.min_bar_h_frac * bgr.shape[0])
        if not bar_ok:
            self.reset()
            return band, None, green_mask, fish_mask

        if self.tracked_x is None:
            # ACQUIRE: a solid line within the green bar == the minigame start.
            x = find_line_x(fish_mask, rows, self.min_fish_pixels, near_x=band.center)
            margin = self.acquire_margin_frac * band.width
            if x is not None and band.left - margin <= x <= band.right + margin:
                self.tracked_x = x
                self._misses = 0
                return band, x, green_mask, fish_mask
            return band, None, green_mask, fish_mask

        # TRACK: the solid line nearest the last position; ignore far jumps.
        x = find_line_x(fish_mask, rows, self.min_fish_pixels, near_x=self.tracked_x)
        if x is not None and abs(x - self.tracked_x) <= self.max_jump_frac * band.width:
            self.tracked_x = x
            self._misses = 0
            return band, x, green_mask, fish_mask
        self._misses += 1  # brief loss: coast, keep the lock, then give up
        if self._misses > self.track_grace:
            self.tracked_x = None
        return band, None, green_mask, fish_mask


def locate_bar(
    bgr: np.ndarray,
    green_range,
    fish_range,
    *,
    min_w_frac: float = 0.06,
    max_h_frac: float = 0.08,
    min_aspect: float = 3.0,
    require_marker: bool = True,
    min_fish_pixels: int = 12,
    y_max_frac: float = 0.65,
    x_lo_frac: float = 0.10,
    x_hi_frac: float = 0.90,
) -> Optional[dict]:
    """Find the fishing bar anywhere in a full-screen frame.

    Scans for a wide, thin, horizontal green region (optionally requiring the
    yellow marker nearby, to reject other green HUD), then returns a capture
    `region` (region-local pixels) generously sized around it so the moving safe
    zone and roaming fish stay in frame. The bar is expected in the upper-center
    of the screen, so candidates lower than `y_max_frac` or off to the horizontal
    edges are ignored. Thresholds are fractions of the frame, so this is
    resolution / aspect-ratio independent. Returns None if not found.
    """
    h_img, w_img = bgr.shape[:2]
    green = color_mask(bgr, *green_range)
    # Bridge the gap the marker punches in the bar so it stays one component.
    kx = max(5, w_img // 80)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(green, 8)
    fish = color_mask(bgr, *fish_range) if require_marker else None

    best = None
    for i in range(1, n):
        x, y, w, h = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                      int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        if w < min_w_frac * w_img or h == 0 or h > max_h_frac * h_img:
            continue
        if w / float(h) < min_aspect:
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        if cy > y_max_frac * h_img or not (x_lo_frac * w_img <= cx <= x_hi_frac * w_img):
            continue  # bar lives in the upper-center; ignore HUD elsewhere
        if require_marker:
            # The marker roams the whole track, so look in a wide neighborhood
            # around the green zone, not just within it.
            margin = int(max(w, 0.12 * w_img))
            y0, y1 = max(0, y - h), min(h_img, y + 2 * h)
            x0, x1 = max(0, x - margin), min(w_img, x + w + margin)
            if int((fish[y0:y1, x0:x1] > 0).sum()) < min_fish_pixels:
                continue
        if best is None or w > best[2]:  # widest candidate wins
            best = (x, y, w, h)

    if best is None:
        return None
    x, y, w, h = best
    cx = x + w / 2.0
    # Extend well above the bar so the fish icon (and its gap) is in frame, plus
    # a little below — so the icon can be detected/sampled, not just the bar.
    above = max(int(1.2 * h), 24)
    below = max(int(0.6 * h), 12)
    region_w = min(0.60 * w_img, max(0.35 * w_img, w * 4.0))
    region_h = min(int(0.30 * h_img), h + above + below)
    left = int(round(_clampf(cx - region_w / 2.0, 0, w_img - region_w)))
    top = int(round(_clampf(y - above, 0, h_img - region_h)))
    return {"left": left, "top": top, "width": int(round(region_w)), "height": int(round(region_h))}


def _clampf(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v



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

    # Track the LINE inside the bar, not the fish icon hovering above it.
    GREEN = ([56, 52, 115], [84, 255, 255])
    FISH = ([13, 45, 118], [41, 255, 255])
    sc = np.zeros((120, 500, 3), np.uint8)
    sc[:] = (120, 60, 20)
    cv2.rectangle(sc, (180, 50), (320, 70), (161, 250, 116), -1)  # green zone, rows 50-70
    cv2.rectangle(sc, (299, 50), (303, 70), (137, 242, 253), -1)  # line in bar, x~301
    cv2.circle(sc, (330, 28), 11, (137, 242, 253), -1)           # icon above, x~330 (bigger)
    _, x_line, _, _ = detect(sc, GREEN, FISH, 150, 8, track_in_bar=True)
    _, x_icon, _, _ = detect(sc, GREEN, FISH, 150, 8, track_in_bar=False)
    assert x_line is not None and 297 <= x_line <= 305, f"line track off: {x_line}"
    assert x_icon is not None and x_icon > 315, f"expected icon (largest blob): {x_icon}"

    # Scattered same-colored background inside the bar rows must not fool the
    # line detector — it locks onto the solid vertical run, not the scatter.
    rng = np.random.default_rng(0)
    sc2 = np.zeros((120, 500, 3), np.uint8)
    sc2[:] = (120, 60, 20)
    cv2.rectangle(sc2, (160, 50), (340, 70), (161, 250, 116), -1)  # green zone rows 50-70
    cv2.rectangle(sc2, (250, 50), (253, 70), (137, 242, 253), -1)  # solid line at x~251
    for _ in range(120):  # scattered yellow specks across the bar rows
        sc2[rng.integers(50, 71), rng.integers(160, 341)] = (137, 242, 253)
    _, x2, _, _ = detect(sc2, GREEN, FISH, 150, 8, track_in_bar=True)
    assert x2 is not None and 247 <= x2 <= 256, f"scatter fooled line detector: {x2}"

    # Fish icon above the bar: used as a position fallback when the line is
    # unreadable, and required to confirm a real minigame.
    sc3 = np.zeros((140, 500, 3), np.uint8)
    sc3[:] = (120, 60, 20)
    cv2.rectangle(sc3, (160, 70), (340, 95), (161, 250, 116), -1)   # green zone rows 70-95
    cv2.rectangle(sc3, (200, 48), (300, 60), (137, 242, 253), -1)   # icon above, center x~250
    # no usable line, but the icon gives the position
    _, x_fb, _, _ = detect(sc3, GREEN, FISH, 150, 8, track_in_bar=True)
    assert x_fb is not None and 244 <= x_fb <= 256, f"icon fallback failed: {x_fb}"

    # require_icon: a green bar + fake line but NO icon must be rejected.
    sc4 = np.zeros((140, 500, 3), np.uint8)
    sc4[:] = (120, 60, 20)
    cv2.rectangle(sc4, (160, 70), (340, 95), (161, 250, 116), -1)
    cv2.rectangle(sc4, (250, 70), (253, 95), (137, 242, 253), -1)   # line, but no icon above
    _, x_no, _, _ = detect(sc4, GREEN, FISH, 150, 8, track_in_bar=True, require_icon=True)
    _, x_ok, _, _ = detect(sc4, GREEN, FISH, 150, 8, track_in_bar=True, require_icon=False)
    assert x_no is None, f"require_icon should reject (no icon): {x_no}"
    assert x_ok is not None, f"without require_icon the line should pass: {x_ok}"

    # MinigameTracker: acquire on the centered-line start pattern, then follow it
    # by continuity (not a background line), and reject thin health bars.
    def scene(zone, line, extra_line=None, rows=(50, 90), shape=(140, 500)):
        im = np.full((*shape, 3), (120, 60, 20), np.uint8)
        cv2.rectangle(im, (zone[0], rows[0]), (zone[1], rows[1]), (161, 250, 116), -1)
        for lx in (line, extra_line):
            if lx is not None:
                cv2.rectangle(im, (lx - 2, rows[0]), (lx + 2, rows[1]), (137, 242, 253), -1)
        return im

    trk = MinigameTracker((GREEN[0], GREEN[1]), (FISH[0], FISH[1]), 150, 8, min_bar_h_frac=0.2)
    _, ax, _, _ = trk.update(scene((200, 300), 250))          # line centered -> acquire
    assert ax is not None and trk.tracking, f"acquire failed: {ax}"
    # line drifts out of the zone, a background line appears far away -> follow the line
    _, tx, _, _ = trk.update(scene((200, 300), 285, extra_line=460))
    assert tx is not None and 279 <= tx <= 291, f"continuity track failed: {tx}"

    thin = np.full((140, 500, 3), (120, 60, 20), np.uint8)
    cv2.rectangle(thin, (120, 60), (320, 66), (161, 250, 116), -1)  # 6px-tall health bar
    cv2.rectangle(thin, (219, 60), (222, 66), (137, 242, 253), -1)
    trk2 = MinigameTracker((GREEN[0], GREEN[1]), (FISH[0], FISH[1]), 150, 8, min_bar_h_frac=0.4)
    _, hx, _, _ = trk2.update(thin)
    assert hx is None and not trk2.tracking, "thin bar should not acquire"

    # locate_bar: pick the fishing bar (has a marker) over a green decoy HUD bar.
    G, Y = (38, 70, 70), (85, 255, 255)
    F = (20, 110, 110), (37, 255, 255)
    screen = np.zeros((1080, 1920, 3), np.uint8)
    screen[:] = (120, 60, 20)
    cv2.rectangle(screen, (760, 100), (1010, 120), (0, 255, 0), -1)   # the bar (zone)
    cv2.circle(screen, (1180, 110), 9, (0, 255, 255), -1)            # the fish marker
    cv2.rectangle(screen, (60, 1000), (360, 1012), (0, 255, 0), -1)   # green decoy, no marker
    region = locate_bar(screen, (G, Y), F)
    assert region is not None, "fishing bar not located"
    assert region["top"] < 300 and 760 >= region["left"], f"located wrong area: {region}"
    assert region["left"] <= 1180 <= region["left"] + region["width"], "fish not inside region"
    assert region["left"] <= 885 and 885 <= region["left"] + region["width"], "zone not inside region"
    # Without any marker on screen, marker-required search finds nothing.
    bare = np.zeros((1080, 1920, 3), np.uint8)
    cv2.rectangle(bare, (760, 100), (1010, 120), (0, 255, 0), -1)
    assert locate_bar(bare, (G, Y), F) is None, "located a bar with no marker"

    print("vision self-test OK  ->  band.center=%.1f width=%d  fish_x=%.1f  located=%s"
          % (band.center, band.width, fish_x, region))


if __name__ == "__main__":
    _self_test()

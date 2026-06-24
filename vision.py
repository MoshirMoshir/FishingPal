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


class Screen:
    """Capture the whole virtual desktop (all monitors), or any sub-rectangle of
    it — used to auto-locate the bar regardless of resolution/monitor."""

    def __init__(self):
        import mss

        self._sct = mss.mss()
        self.desktop = self._sct.monitors[0]  # bounding box of all monitors

    def grab(self, region=None) -> np.ndarray:
        raw = np.asarray(self._sct.grab(region or self.desktop))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def mask_in_hsv(hsv: np.ndarray, lower, upper) -> np.ndarray:
    """Binary mask of an already-converted HSV image (so several colors can share
    one BGR->HSV conversion). Opens away salt-and-pepper noise."""
    mask = cv2.inRange(hsv, np.asarray(lower, np.uint8), np.asarray(upper, np.uint8))
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def color_mask(bgr: np.ndarray, lower, upper) -> np.ndarray:
    """Binary mask of pixels whose HSV falls in [lower, upper]."""
    return mask_in_hsv(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), lower, upper)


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

    The line is a solid vertical run in one place; background leakage of the same
    color is scattered (few pixels stacked per column). We isolate the run by
    requiring a column filled to a large fraction of the TALLEST marker column
    (``peak``) — deliberately *not* a fraction of the green bar's height, because
    the marker is often shorter than the safe-zone bar, and tying the bar height
    in made a clearly-visible short line undetectable. A small absolute floor plus
    the ``min_pixels`` total-run check still reject scattered same-colored noise.
    Among the runs, pick the one nearest ``near_x`` if given (continuity tracking),
    else the most-solid one. Returns None if no solid vertical run is present.
    """
    top, bot = rows
    cover = (mask[top:bot + 1] > 0).sum(axis=0).astype(np.int32)
    if cover.size == 0:
        return None
    peak = int(cover.max())
    if peak < 4:  # no column has a real vertical run -> just scattered noise
        return None
    threshold = max(4, int(solid_frac * peak))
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


def detect(bgr, green_range, fish_range, min_band_pixels, min_fish_pixels,
           track_in_bar: bool = True):
    """Locate the green zone and the line marker in a captured region.

    Returns ``(band, line_x, green_mask, fish_mask)``. With ``track_in_bar`` the
    marker is the solid vertical line within the bar's own rows (so background of
    the same color, at other heights, is ignored).
    """
    green_mask = color_mask(bgr, *green_range)
    band = find_band(green_mask, min_band_pixels)
    fish_mask = color_mask(bgr, *fish_range)
    if track_in_bar and band is not None:
        rows = row_extent(green_mask)
        if rows is not None:
            top, bot = rows
            used = fish_mask.copy()
            used[:top] = 0
            used[bot + 1:] = 0
            return band, find_line_x(fish_mask, rows, min_fish_pixels), green_mask, used
    return band, find_marker_x(fish_mask, min_fish_pixels), green_mask, fish_mask


def _marker_x(yellow, left, right, top, bot, *, icon_up_bars=3.0,
              floor_frac=0.2, near_x=None):
    """X of the fishing marker, given a green bar at columns [left,right] / rows
    [top,bot]. Resolution-independent: every size is a fraction of the bar.

    The marker is a yellow vertical run (the *line*) at the bar's rows, with the
    *fish icon* hovering directly above it. We sum yellow per column over the full
    width — the line roams the whole track, so we don't limit it to the bar's own
    columns — across the bar's rows extended up by ``icon_up_bars`` bar-heights to
    fold the icon in. Line + icon stack at the same x, so that column dominates and
    survives even when the thin line alone is faint. Pick the cluster nearest
    ``near_x`` among the strong ones (continuity), else the strongest. A floor that
    is a fraction of the bar height rejects scattered same-colored noise. Returns
    an absolute x, or None.
    """
    h, w = yellow.shape[:2]
    bar_h = bot - top + 1
    y0 = max(0, top - int(icon_up_bars * bar_h))
    sub = yellow[y0:bot + 1, :]
    if sub.size == 0:
        return None
    cover = (sub > 0).sum(axis=0).astype(np.int32)
    peak = int(cover.max())
    floor = max(2, int(floor_frac * bar_h))
    if peak < floor:  # nothing with real vertical extent -> just scatter
        return None
    thr = max(floor, int(0.5 * peak))
    qual = np.flatnonzero(cover >= thr)
    if qual.size == 0:
        return None
    bridge = max(2, w // 60)
    splits = np.flatnonzero(np.diff(qual) > bridge)
    starts = np.concatenate(([0], splits + 1))
    ends = np.concatenate((splits, [qual.size - 1]))

    def cluster(s, e):
        a, b = int(qual[s]), int(qual[e])
        seg = cover[a:b + 1].astype(np.int64)
        cx = float((np.arange(a, b + 1) * seg).sum() / seg.sum())
        return a, b, cx, int(seg.sum())

    clusters = [cluster(s, e) for s, e in zip(starts, ends)]
    strong = max(c[3] for c in clusters)
    if near_x is not None:  # continuity: nearest among the strong clusters
        cands = [c for c in clusters if c[3] >= 0.5 * strong]
        choice = min(cands, key=lambda c: abs(c[2] - near_x))
    else:  # acquisition: the strongest run
        choice = max(clusters, key=lambda c: c[3])
    return choice[2]


def detect_minigame(green, yellow, *, min_bar_w_frac=0.10, max_bar_h_frac=0.85,
                    min_bar_aspect=4.0, max_bar_aspect=22.0, near_x=None, info=None):
    """Find the fishing minigame: a horizontal green bar paired with a yellow
    marker (the line crossing the bar / the fish icon above it).

    The shape discriminator is the bar's **aspect ratio**: a real safe zone is
    clearly wider than tall but not a hairline — empirically aspect ~6-14 across
    its full length range. That single band rejects both **roughly-square** green
    (water / terrain / health bars, aspect < ~4) and **hairline slivers** of green
    UI (aspect > ~22), which width alone can't separate once the safe zone is
    small. Plus a small width floor (drop tiny specks) and the **green+marker
    pairing** (drops other green HUD). All ratios of the frame, so it's resolution
    / ``capture_scale`` independent. Returns ``(band, target_x)`` or
    ``(None, None)``. If ``info`` is a dict it is filled with why nothing matched
    (for --debug): the widest green blob vs the frame.
    """
    H, W = green.shape[:2]
    kx = max(5, W // 40)  # bridge gaps the line / overlaid text punch in the bar
    closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 1)))
    n, _, stats, cent = cv2.connectedComponentsWithStats(closed, connectivity=8)
    best = None
    widest = (0, 0)   # widest green blob seen, for diagnostics
    reason = "no green blob"
    for i in range(1, n):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if w > widest[0]:
            widest = (w, h)
        if w < min_bar_w_frac * W or h < 2 or h > max_bar_h_frac * H:
            reason = "blob too small/tall" if reason == "no green blob" else reason
            continue
        if w < min_bar_aspect * h:  # too square / vertical (water, health bar)
            reason = "blob not horizontal"
            continue
        if w > max_bar_aspect * h:  # too thin (a hairline green sliver)
            reason = "blob too thin"
            continue
        tx = _marker_x(yellow, x, x + w - 1, y, y + h - 1, near_x=near_x)
        if tx is None:  # no paired marker -> not the minigame
            reason = "no marker paired"
            continue
        if best is None or w > best[0]:
            band = Band(left=x, right=x + w - 1, center=float(cent[i][0]),
                        pixels=int(stats[i, cv2.CC_STAT_AREA]))
            best = (w, band, tx)
    if info is not None:
        info["reason"] = "ok" if best else reason
        info["green_blobs"] = n - 1
        info["widest_green"] = widest
        info["frame"] = (W, H)
    if best is None:
        return None, None
    return best[1], best[2]


class MinigameTracker:
    """Find the minigame — a wide horizontal green bar paired with a yellow marker
    (line + fish icon) — and follow the marker's x by continuity. All geometry is
    a fraction of the captured frame, so it is resolution- and ``capture_scale``-
    independent; health bars and other green HUD are rejected by aspect + pairing.
    Stateful; call reset() between catches/sessions.

    update() returns ``(band, target_x, green_mask, yellow_mask)``; ``target_x`` is
    the tracked marker (None while none is found / briefly lost). The detector
    re-runs every frame, so it always re-acquires — it can't get stuck.
    """

    def __init__(self, green_range, fish_range, min_bar_w_frac=0.10,
                 max_bar_h_frac=0.85, min_bar_aspect=4.0, max_bar_aspect=22.0,
                 max_jump_frac=0.6, track_grace=8):
        self.green_range = green_range
        self.fish_range = fish_range
        self.min_bar_w_frac = min_bar_w_frac
        self.max_bar_h_frac = max_bar_h_frac
        self.min_bar_aspect = min_bar_aspect
        self.max_bar_aspect = max_bar_aspect
        self.max_jump_frac = max_jump_frac
        self.track_grace = track_grace
        self.reset()

    def reset(self):
        self.tracked_x = None
        self._misses = 0
        self.debug_info = {}  # why detection matched / didn't, for --debug

    @property
    def tracking(self) -> bool:
        return self.tracked_x is not None

    def _miss(self):
        self._misses += 1
        if self._misses > self.track_grace:
            self.tracked_x = None  # give up the lock so the next frame re-acquires

    def update(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)  # one conversion, two masks
        green = mask_in_hsv(hsv, *self.green_range)
        yellow = mask_in_hsv(hsv, *self.fish_range)
        self.debug_info = {}
        band, tx = detect_minigame(
            green, yellow, min_bar_w_frac=self.min_bar_w_frac,
            max_bar_h_frac=self.max_bar_h_frac, min_bar_aspect=self.min_bar_aspect,
            max_bar_aspect=self.max_bar_aspect, near_x=self.tracked_x,
            info=self.debug_info)
        if tx is None:
            self._miss()
            return band, None, green, yellow
        # Reject a single wild jump (coast), but recover after the grace window.
        if (self.tracked_x is not None and band is not None
                and abs(tx - self.tracked_x) > self.max_jump_frac * band.width):
            self._miss()
            return band, None, green, yellow
        self.tracked_x = tx
        self._misses = 0
        return band, tx, green, yellow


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
            # Require a solid vertical line at the bar's own rows (parallel to the
            # green) — the minigame's signature, not just any nearby yellow.
            if find_line_x(fish, (y, y + h - 1), min_fish_pixels) is None:
                continue
        if best is None or w > best[2]:  # widest candidate wins
            best = (x, y, w, h)

    if best is None:
        return None
    x, y, w, h = best
    cx = x + w / 2.0
    # Pad above and below the bar a little so the region isn't clipped too tight.
    above = max(int(0.8 * h), 20)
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

    # A marker SHORTER than the green safe-zone bar must still be detected — the
    # solid-run threshold keys off the marker's own height, not the bar's. (This
    # was the "I can see the white line but it won't track" bug: a tall bar with a
    # short, clearly-visible line.)
    shortm = np.zeros((180, 500, 3), np.uint8)
    shortm[:] = (120, 60, 20)
    cv2.rectangle(shortm, (150, 40), (360, 120), (161, 250, 116), -1)  # tall bar, 80px
    cv2.rectangle(shortm, (298, 72), (303, 96), (137, 242, 253), -1)   # 24px line (~30%)
    _, xs, _, _ = detect(shortm, GREEN, FISH, 150, 8, track_in_bar=True)
    assert xs is not None and 297 <= xs <= 305, f"short line in tall bar missed: {xs}"

    # ...but a column of pure noise (no real run) still yields nothing.
    nun = np.zeros((180, 500, 3), np.uint8)
    nun[:] = (120, 60, 20)
    cv2.rectangle(nun, (150, 40), (360, 120), (161, 250, 116), -1)
    rng2 = np.random.default_rng(1)
    for _ in range(60):
        nun[rng2.integers(40, 121), rng2.integers(150, 361)] = (137, 242, 253)
    _, xn, _, _ = detect(nun, GREEN, FISH, 150, 30, track_in_bar=True)
    assert xn is None, f"pure scatter should not detect a line: {xn}"

    # MinigameTracker (ratio-based): pair a wide green bar with a yellow marker,
    # follow it by continuity, fall back to the fish icon, re-acquire after a loss
    # (never get stuck), and reject health bars.
    def scene(zone, line, extra_line=None, icon=None, rows=(60, 80), shape=(140, 500)):
        im = np.full((*shape, 3), (120, 60, 20), np.uint8)
        cv2.rectangle(im, (zone[0], rows[0]), (zone[1], rows[1]), (161, 250, 116), -1)
        for lx in (line, extra_line):
            if lx is not None:
                cv2.rectangle(im, (lx - 2, rows[0]), (lx + 2, rows[1]), (137, 242, 253), -1)
        if icon is not None:  # fish icon hovering above the bar at x=icon
            cv2.circle(im, (icon, rows[0] - 16), 9, (137, 242, 253), -1)
        return im

    trk = MinigameTracker((GREEN[0], GREEN[1]), (FISH[0], FISH[1]))
    # the line roams the whole track: acquire it even far OUTSIDE the green zone
    _, ax, _, _ = trk.update(scene((185, 325), 430))
    assert ax is not None and 424 <= ax <= 436 and trk.tracking, f"acquire failed: {ax}"
    # drifts to 380 while a background line sits at 150 -> follow the tracked one
    _, tx, _, _ = trk.update(scene((185, 325), 380, extra_line=150))
    assert tx is not None and 374 <= tx <= 386, f"continuity track failed: {tx}"
    # line vanishes but the fish icon hovers above the bar at x~384 -> track that
    _, fx, _, _ = trk.update(scene((185, 325), None, icon=384))
    assert fx is not None and 378 <= fx <= 390, f"icon fallback failed: {fx}"

    # Never stuck: after the marker is gone long enough to drop the lock, a fresh
    # marker at a new spot is re-acquired (the detector re-runs every frame).
    trk.reset()
    trk.update(scene((185, 325), 250))
    for _ in range(trk.track_grace + 2):
        trk.update(scene((185, 325), None))  # nothing to track -> release the lock
    assert not trk.tracking, "should have dropped the lock with no marker"
    _, rx, _, _ = trk.update(scene((185, 325), 470))  # new marker, far from before
    assert rx is not None and 464 <= rx <= 476, f"re-acquire failed: {rx}"

    # Health bar: a TALL, NARROW vertical green bar (with a yellow line down it) is
    # rejected by aspect — only wide, horizontal bars qualify as the minigame.
    hb = np.full((200, 500, 3), (120, 60, 20), np.uint8)
    cv2.rectangle(hb, (60, 30), (78, 180), (161, 250, 116), -1)   # 18x150 vertical bar
    cv2.rectangle(hb, (66, 30), (72, 180), (137, 242, 253), -1)   # yellow down its middle
    trkh = MinigameTracker((GREEN[0], GREEN[1]), (FISH[0], FISH[1]))
    _, hbx, _, _ = trkh.update(hb)
    assert hbx is None and not trkh.tracking, f"vertical health bar not rejected: {hbx}"

    # A real bar only ~6% of the frame tall (Palworld's, with a tall capture) MUST
    # be detected — there is no min-height gate; width + aspect + pairing decide.
    # (Regression for the live "blob too small" reject: a 180x17 bar in 740x300.)
    tb = np.full((300, 740, 3), (40, 35, 30), np.uint8)
    cv2.rectangle(tb, (250, 150), (430, 167), (161, 250, 116), -1)  # 180x17 green zone
    cv2.rectangle(tb, (330, 150), (335, 167), (137, 242, 253), -1)  # line
    cv2.circle(tb, (332, 138), 7, (137, 242, 253), -1)              # fish icon above
    trk3 = MinigameTracker((GREEN[0], GREEN[1]), (FISH[0], FISH[1]))
    _, tbx, _, _ = trk3.update(tb)
    assert tbx is not None and 327 <= tbx <= 338, f"thin real bar missed: {tbx}"

    # A green bar with NO marker is rejected by the pairing (not by height).
    nomark = np.full((140, 500, 3), (120, 60, 20), np.uint8)
    cv2.rectangle(nomark, (120, 60), (320, 78), (161, 250, 116), -1)
    trk2 = MinigameTracker((GREEN[0], GREEN[1]), (FISH[0], FISH[1]))
    _, hx, _, _ = trk2.update(nomark)
    assert hx is None and not trk2.tracking, "green bar with no marker should not acquire"

    # Real-world aspect gate (from live logs at 744x301). Real safe zones span
    # aspect ~6-14 and must be ACCEPTED across their whole length range — including
    # the SMALLEST (108x15, only ~14% of the frame wide). Hairline green slivers
    # (89x3, aspect ~30) and small/narrow blobs (51x11, 32x8) must be REJECTED.
    def bar744(gw, gh, marker=True):
        im = np.full((301, 744, 3), (40, 35, 30), np.uint8)
        cv2.rectangle(im, (300, 150), (300 + gw, 150 + gh), (161, 250, 116), -1)
        if marker:
            cv2.rectangle(im, (300 + gw // 2, 150), (300 + gw // 2 + 3, 158 + gh),
                          (137, 242, 253), -1)
        return im

    for gw, gh in [(89, 3), (90, 3), (89, 2), (51, 11), (41, 10), (32, 8)]:
        _, fpx, _, _ = MinigameTracker((GREEN[0], GREEN[1]),
                                       (FISH[0], FISH[1])).update(bar744(gw, gh))
        assert fpx is None, f"false positive {gw}x{gh} should be rejected: {fpx}"
    for gw, gh in [(108, 15), (105, 16), (198, 16)]:  # smallest .. normal real bar
        _, okx, _, _ = MinigameTracker((GREEN[0], GREEN[1]),
                                       (FISH[0], FISH[1])).update(bar744(gw, gh))
        assert okx is not None, f"real {gw}x{gh} bar must be detected, got None"
    # ...and at a smaller window (314x133) the proportional bar still detects.
    small = np.full((133, 314, 3), (40, 35, 30), np.uint8)
    cv2.rectangle(small, (110, 64), (192, 70), (161, 250, 116), -1)  # 82x6
    cv2.rectangle(small, (149, 62), (153, 72), (137, 242, 253), -1)
    cv2.circle(small, (151, 56), 5, (137, 242, 253), -1)
    _, smx, _, _ = MinigameTracker((GREEN[0], GREEN[1]), (FISH[0], FISH[1])).update(small)
    assert smx is not None, "real bar at 1600x900 (82x6 in 314x133) must detect"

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

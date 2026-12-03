"""Screen capture + color detection for the Palworld fishing minigame.

This module is deliberately free of any game-input or display dependencies so
the detection math can be unit-tested headless. Run `python vision.py` for a
synthetic self-test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Band:
    """Box of the detected green bar (region-local pixels)."""

    left: int
    right: int
    center: float
    pixels: int
    top: int = 0
    bottom: int = 0

    @property
    def width(self) -> int:
        return self.right - self.left + 1


class Screen:
    """Capture any rectangle of the virtual desktop (all monitors); the whole
    desktop when no region is given."""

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
                        pixels=int(stats[i, cv2.CC_STAT_AREA]),
                        top=y, bottom=y + h - 1)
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
    GREEN = ([56, 52, 115], [84, 255, 255])
    FISH = ([13, 45, 118], [41, 255, 255])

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

    print("vision self-test OK  (minigame detection, tracking, aspect gate)")


if __name__ == "__main__":
    _self_test()

"""Calibration for FishingPal.

Work from *full-screen screenshots* of the game (borderless, native resolution)
taken while the fishing minigame is on screen. Every mode crops them with your
``capture_frac``, downscales by ``capture_scale`` and runs the live bot's own
detector, so what passes here is what the bot will see. Main modes:

    python calibrate.py --review shots/      # confirm/hand-fix detection (best)
    python calibrate.py --learn shots/       # auto-learn colors, no clicking
    python calibrate.py --hex green=#74faa1 fish=#fdf289
    python calibrate.py --image shot.png     # trackbar tuner for one screenshot

Keys (trackbar tuner):  s = save   r = reset color ranges   q / Esc = quit
The GUI modes need opencv-python (not the headless build).
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np

from config import Config
from vision import MinigameTracker, annotate

CONTROLS = "FishingPal controls"
PREVIEW = "FishingPal preview"
CHANNELS = ("H", "S", "V")


def _add_color_trackbars(prefix: str, rng):
    for i, ch in enumerate(CHANNELS):
        hi = 179 if ch == "H" else 255
        cv2.createTrackbar(f"{prefix} {ch} lo", CONTROLS, int(rng.lower[i]), hi, lambda *_: None)
        cv2.createTrackbar(f"{prefix} {ch} hi", CONTROLS, int(rng.upper[i]), hi, lambda *_: None)


def _read_color(prefix: str):
    lo = [cv2.getTrackbarPos(f"{prefix} {ch} lo", CONTROLS) for ch in CHANNELS]
    hi = [cv2.getTrackbarPos(f"{prefix} {ch} hi", CONTROLS) for ch in CHANNELS]
    return lo, hi


def _gui_available() -> bool:
    """True if this OpenCV build has highgui (windows/trackbars)."""
    try:
        cv2.namedWindow("__fp_probe__")
        cv2.destroyWindow("__fp_probe__")
        return True
    except cv2.error:
        return False


def _vivid(hsv_box: np.ndarray, s_min: int = 50, v_min: int = 40) -> np.ndarray:
    """Flatten an HSV patch to its vivid pixels (drop dull track/background)."""
    px = hsv_box.reshape(-1, 3)
    keep = (px[:, 1] >= s_min) & (px[:, 2] >= v_min)
    return px[keep] if keep.any() else px


# Tolerance (±H, ±S, ±V) for a tight, color-centered range. The line is a very
# specific near-constant color (only pixel noise), so it gets a tight tolerance;
# the green bar is semi-transparent and varies more, so it's looser.
LINE_TOL = (6, 38, 50)
GREEN_TOL = (12, 85, 110)


def _range_from(samples, tol=None, hue_pad: int = 4, sv_pad: int = 25):
    """HSV lower/upper bounds for a sampled UI color.

    With ``tol=(±H,±S,±V)``: center on the **median** (the true color), reject any
    background that crept into the selection, then apply that tight symmetric
    tolerance — so it matches *that* color and its pixel noise, not anything
    vaguely similar. Without ``tol``: the older 2nd/98th-percentile span (used for
    the more variable green).
    """
    px = np.concatenate(samples, 0).astype(np.int32)
    hi_clip = np.array([179, 255, 255])
    if tol is not None:
        tol = np.array(tol)
        med = np.median(px, axis=0)
        keep = np.all(np.abs(px - med) <= tol * 1.6, axis=1)  # drop outliers
        if int(keep.sum()) >= 15:
            med = np.median(px[keep], axis=0)
        lo, hi = med - tol, med + tol
    else:
        lo = np.percentile(px, 2, axis=0) - np.array([hue_pad, sv_pad, sv_pad])
        hi = np.percentile(px, 98, axis=0) + np.array([hue_pad, sv_pad, sv_pad])
    return (np.clip(lo, 0, hi_clip).astype(int).tolist(),
            np.clip(hi, 0, hi_clip).astype(int).tolist())


def hex_to_hsv(hex_str: str):
    """Convert '#rrggbb' (or 'rrggbb') to an OpenCV HSV triple."""
    hs = hex_str.lstrip("#")
    r, g, b = int(hs[0:2], 16), int(hs[2:4], 16), int(hs[4:6], 16)
    h, s, v = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    return int(h), int(s), int(v)


def hsv_range_from_hex(hex_str: str, tol=LINE_TOL):
    """Tight HSV range centered on a hex color (±tol per channel)."""
    h, s, v = hex_to_hsv(hex_str)
    th, ts, tv = tol
    lo = [max(0, h - th), max(0, s - ts), max(0, v - tv)]
    hi = [min(179, h + th), min(255, s + ts), min(255, v + tv)]
    return lo, hi


def _expand_paths(items):
    """Expand directories into image files; pass through explicit files."""
    out = []
    for it in items:
        if os.path.isdir(it):
            for ext in ("png", "jpg", "jpeg", "bmp"):
                out += sorted(glob.glob(os.path.join(it, f"*.{ext}")))
        else:
            out.append(it)
    return out


def _hue_gate(hsv_px, h_lo, h_hi, s_min=60, v_min=45):
    """Vivid pixels whose hue is in a broad UI-color family (green or yellow)."""
    h, s, v = hsv_px[:, 0], hsv_px[:, 1], hsv_px[:, 2]
    keep = (h >= h_lo) & (h <= h_hi) & (s >= s_min) & (v >= v_min)
    return hsv_px[keep]


def _live_view(img, cfg, green_rng, fish_rng):
    """Detect exactly as the live bot does on a full screenshot of the game:
    crop with ``capture_frac``, downscale by ``capture_scale``, run a fresh
    ``MinigameTracker``. Returns (crop, band, marker_x, green_mask, yellow_mask,
    reason) where ``reason`` says why nothing matched ("ok" when it did)."""
    h_img, w_img = img.shape[:2]
    cf = cfg.capture_frac
    x, y = int(cf["x"] * w_img), int(cf["y"] * h_img)
    crop = img[y:y + max(2, int(cf["h"] * h_img)), x:x + max(2, int(cf["w"] * w_img))]
    if cfg.capture_scale < 1.0:
        crop = cv2.resize(crop, None, fx=cfg.capture_scale, fy=cfg.capture_scale,
                          interpolation=cv2.INTER_AREA)
    tracker = MinigameTracker(green_rng, fish_rng)
    band, mx, gm, ym = tracker.update(crop)
    return crop, band, mx, gm, ym, tracker.debug_info.get("reason", "-")


def _bar_samples(crop, band, marker_x):
    """Vivid HSV samples of the detected minigame: green from the bar's own box,
    yellow from a strip around the marker (the line plus the fish icon above).

    Sampled by *broad hue family + vividness*, not by the current range, so the
    learned range can widen to scenes the seed didn't quite cover, without
    chasing the background. Returns (green, yellow); either may be None.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bar_h = band.bottom - band.top + 1
    g = _hue_gate(hsv[band.top:band.bottom + 1, band.left:band.right + 1].reshape(-1, 3),
                  38, 98)                              # green / teal family
    x0, x1 = max(0, int(marker_x) - bar_h), int(marker_x) + bar_h + 1
    y0 = max(0, band.top - 3 * bar_h)
    f = _hue_gate(hsv[y0:band.bottom + 1, x0:x1].reshape(-1, 3), 8, 37)  # yellow family
    return (g if len(g) else None), (f if len(f) else None)


def _learn_from_images(cfg, paths, rounds=3):
    """Learn green/fish HSV ranges from many sample frames (detect -> sample ->
    refine, repeated). Returns a per-image OK/MISS report."""
    imgs = [(p, cv2.imread(p)) for p in paths]
    imgs = [(p, i) for p, i in imgs if i is not None]
    if not imgs:
        raise SystemExit("no readable images to learn from")

    g_rng, f_rng = (cfg.green.lower, cfg.green.upper), (cfg.fish.lower, cfg.fish.upper)
    for rnd in range(rounds):
        greens, fishes, found = [], [], 0
        for _, img in imgs:
            crop, band, mx, *_ = _live_view(img, cfg, g_rng, f_rng)
            if mx is None:
                continue
            found += 1
            g, f = _bar_samples(crop, band, mx)
            if g is not None:
                greens.append(g)
            if f is not None:
                fishes.append(f)
        print(f"  round {rnd + 1}: detected the minigame in {found}/{len(imgs)} samples")
        if not greens or not fishes:
            break
        g_rng, f_rng = _range_from(greens), _range_from(fishes, tol=LINE_TOL)

    cfg.green.lower, cfg.green.upper = list(g_rng[0]), list(g_rng[1])
    cfg.fish.lower, cfg.fish.upper = list(f_rng[0]), list(f_rng[1])

    report = []
    for p, img in imgs:
        _, band, mx, _, _, reason = _live_view(img, cfg, g_rng, f_rng)
        if mx is None:
            report.append((p, "MISS", reason, None, None))
        else:
            report.append((p, "OK", reason, band.center, mx))
    return report


_FONT = cv2.FONT_HERSHEY_SIMPLEX
_REVIEW_WIN = "FishingPal review"


def _scaled(img, target_h=240, max_w=1400):
    """Resize to ~target_h tall (crisp nearest-neighbor); returns (img, scale)."""
    h, w = img.shape[:2]
    s = target_h / max(1, h)
    if w * s > max_w:
        s = max_w / max(1, w)
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), s


def _pad_width(img, width):
    if img.shape[1] >= width:
        return img
    return np.hstack([img, np.zeros((img.shape[0], width - img.shape[1], 3), np.uint8)])


def _panel(width, lines, lh=22):
    img = np.zeros((lh * len(lines) + 8, width, 3), np.uint8)
    for i, (txt, color) in enumerate(lines):
        cv2.putText(img, txt, (6, 18 + i * lh), _FONT, 0.5, color, 1, cv2.LINE_AA)
    return img


def _detection_view(crop, band, fish_x, gm, fm, title, question):
    """A labeled picture of what the detector sees: overlay on top, mask below."""
    big, s = _scaled(annotate(crop, band, fish_x))
    if band is not None:
        cv2.putText(big, "GREEN ZONE (you control)", (max(2, int(band.left * s)), 16),
                    _FONT, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    if fish_x is not None:
        cv2.putText(big, "MARKER (target)", (max(2, int(fish_x * s) + 4), 34),
                    _FONT, 0.5, (40, 40, 255), 1, cv2.LINE_AA)
    maskbig, _ = _scaled(cv2.cvtColor(cv2.bitwise_or(gm, fm), cv2.COLOR_GRAY2BGR))
    w = max(big.shape[1], maskbig.shape[1])
    head = _panel(w, [
        (title, (230, 230, 230)),
        ((f"minigame: {'FOUND' if fish_x is not None else 'NOT FOUND'}"
          "   (what the live bot sees in your capture area)"), (150, 230, 150)),
        ("TOP = screenshot + what it found      BOTTOM = matched pixels (white)",
         (160, 160, 160)),
        (question, (0, 255, 255)),
    ])
    return np.vstack([head, _pad_width(big, w), _pad_width(maskbig, w)])


def _show(view):
    cv2.imshow(_REVIEW_WIN, view)
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyWindow(_REVIEW_WIN)
    return key


def _select_roi_scaled(title, img, max_w=1500, max_h=820):
    """selectROI on an image scaled to fit the screen; returns original-scale box."""
    h, w = img.shape[:2]
    scale = min(1.0, max_w / w, max_h / h)
    disp = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1 else img
    x, y, ww, hh = cv2.selectROI(title, disp, showCrosshair=True)
    cv2.destroyWindow(title)
    if not (ww and hh):
        return 0, 0, 0, 0
    inv = 1.0 / scale if scale < 1 else 1.0
    return int(x * inv), int(y * inv), int(ww * inv), int(hh * inv)


def _zoom_box(title, crop, zoom_to=340, max_w=1500):
    """selectROI on a magnified crop (for precise boxing); returns crop-local box."""
    h, w = crop.shape[:2]
    z = max(1.0, zoom_to / max(1, h))
    if w * z > max_w:
        z = max_w / max(1, w)
    disp = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    x, y, ww, hh = cv2.selectROI(title, disp, showCrosshair=True)
    cv2.destroyWindow(title)
    if not (ww and hh):
        return 0, 0, 0, 0
    return int(x / z), int(y / z), int(ww / z), int(hh / z)


def _correct_image(img, green_s, fish_s, cfg, tag):
    """Guided 3-step color fix with a verify step. Returns True if committed.

    Each box just samples color (HSV): the green box feeds the zone range, the
    line box feeds the marker range. Position/tracking is done at runtime by shape
    (the solid line within the bar), not by these boxes.
    """
    ax, ay, aw, ah = _select_roi_scaled(
        f"STEP 1/3  {tag}: box the MINIGAME - the green bar and the line, "
        f"ENTER  (c=skip)", img)
    if not (aw and ah):
        return False
    area = img[ay:ay + ah, ax:ax + aw]
    hsv_area = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)

    def sample(box):
        x, y, w, h = box
        return _vivid(hsv_area[y:y + h, x:x + w]) if (w and h) else None

    while True:
        gpix = sample(_zoom_box(
            f"STEP 2/3  {tag}: box JUST the GREEN zone bar, ENTER (c=cancel)", area))
        if gpix is None:
            return False
        lpix = sample(_zoom_box(
            f"STEP 3/3  {tag}: box the LINE (the thin marker), ENTER (c=skip)", area))

        g_rng = _range_from(green_s + [gpix])
        fish_samples = fish_s + ([lpix] if lpix is not None else [])  # line box skippable
        f_rng = _range_from(fish_samples, tol=LINE_TOL) if fish_samples \
            else (cfg.fish.lower, cfg.fish.upper)
        crop, band, fxc, gm, ym, reason = _live_view(img, cfg, g_rng, f_rng)
        key = _show(_detection_view(crop, band, fxc, gm, ym,
                                    f"{tag}: AFTER your fix ({reason})",
                                    "Did this fix it?   Y = keep   R = redo   S = skip"))
        if key in (ord("y"), 13, 32):
            green_s.append(gpix)
            if lpix is not None:
                fish_s.append(lpix)
            return True
        if key in (ord("s"), 27):
            return False
        # any other key -> redo the boxes


def _review_calibrate(cfg, image_paths, path):
    """Human-in-the-loop: confirm each auto-detection, hand-fix the rest, relearn."""
    paths = _expand_paths(image_paths)
    frames = [(p, cv2.imread(p)) for p in paths]
    frames = [(p, f) for p, f in frames if f is not None]
    if not frames:
        raise SystemExit("no readable images to review")

    g0 = (cfg.green.lower, cfg.green.upper)
    f0 = (cfg.fish.lower, cfg.fish.upper)
    green_s, fish_s = [], []
    g_cur, f_cur = g0, f0  # colors tighten as we go, helping the later samples
    accepted = corrected = skipped = 0

    print("For each shot: the GREEN box is the zone it found, the RED line is the "
          "fish.\nConfirm it (Y), fix it by hand (N), skip (S), or stop (Q). "
          "Each fix sharpens the rest.")
    for idx, (p, img) in enumerate(frames):
        tag = f"[{idx + 1}/{len(frames)}] {os.path.basename(p)}"
        crop, band, fx, gm, ym, reason = _live_view(img, cfg, g_cur, f_cur)
        choice = "n"
        if fx is not None:
            key = _show(_detection_view(crop, band, fx, gm, ym, tag,
                                        "Correct?   Y = yes   N = fix it   S = skip   Q = stop"))
            if key in (ord("y"), 13, 32):
                choice = "y"
            elif key == ord("s"):
                choice = "s"
            elif key in (ord("q"), 27):
                break
        else:
            print(f"{tag}: nothing detected ({reason}) — mark it by hand.")

        if choice == "y":
            g, f = _bar_samples(crop, band, fx)
            if g is not None:
                green_s.append(g)
            if f is not None:
                fish_s.append(f)
            accepted += 1
        elif choice == "s":
            skipped += 1
        elif _correct_image(img, green_s, fish_s, cfg, tag):
            corrected += 1
        else:
            skipped += 1

        # Re-tighten the colors from everything gathered so far, so the next
        # samples are detected with the improved calibration.
        if green_s:
            g_cur = _range_from(green_s)
        if fish_s:
            f_cur = _range_from(fish_s, tol=LINE_TOL)

    if green_s:
        cfg.green.lower, cfg.green.upper = list(g_cur[0]), list(g_cur[1])
    if fish_s:
        cfg.fish.lower, cfg.fish.upper = list(f_cur[0]), list(f_cur[1])
    print(f"\naccepted={accepted}  corrected={corrected}  skipped={skipped}")
    print(f"green={cfg.green.lower}-{cfg.green.upper}  fish={cfg.fish.lower}-{cfg.fish.upper}")
    if green_s or fish_s:
        cfg.persist(path, colors=True)
        print("Saved calibration.")
    else:
        print("Nothing sampled; config unchanged.")


def _sample_calibrate(cfg, image_paths, path) -> None:
    """Derive scene-robust color ranges by sampling the bar/fish across images."""
    frames = [(p, cv2.imread(p)) for p in image_paths]
    frames = [(p, f) for p, f in frames if f is not None]
    if not frames:
        raise SystemExit("no readable images for --sample")

    # Region: draw it once (tight around the bar) on the first scene.
    f0 = frames[0][1]
    print("Draw the CAPTURE REGION tightly around the bar, then Enter.")
    x, y, w, h = cv2.selectROI("region", f0, showCrosshair=True)
    cv2.destroyWindow("region")
    if w and h:
        cfg.region = {"left": int(x), "top": int(y), "width": int(w), "height": int(h)}
    r = cfg.region

    green_s, fish_s = [], []
    for p, f in frames:
        crop = f[r["top"]:r["top"] + r["height"], r["left"]:r["left"] + r["width"]]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        for name, store in (("GREEN safe zone", green_s), ("FISH marker", fish_s)):
            print(f"[{p}] select the {name} (tight), then Enter; c to skip.")
            sx, sy, sw, sh = cv2.selectROI(name, crop, showCrosshair=True)
            cv2.destroyWindow(name)
            if sw and sh:
                store.append(_vivid(hsv[sy:sy + sh, sx:sx + sw]))

    if green_s:
        cfg.green.lower, cfg.green.upper = _range_from(green_s)
    if fish_s:
        cfg.fish.lower, cfg.fish.upper = _range_from(fish_s, tol=LINE_TOL)

    print(f"green={cfg.green.lower}-{cfg.green.upper}  fish={cfg.fish.lower}-{cfg.fish.upper}")
    print("Previewing detection on each scene — press any key to step, s to save.")
    save = True
    for p, f in frames:
        crop, band, fx, gm, ym, reason = _live_view(f, cfg, cfg.green.as_tuples(),
                                                    cfg.fish.as_tuples())
        key = _show(_detection_view(crop, band, fx, gm, ym,
                                    f"preview: {os.path.basename(p)} ({reason})",
                                    "any key = next   Q = quit without saving"))
        if key == ord("q"):
            save = False
            break

    if save:
        cfg.persist(path, colors=True, local=True)
        print("Saved calibration + region.")
    else:
        print("Quit without saving (press q skips save).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate FishingPal")
    ap.add_argument("--image", help="full-screen screenshot to calibrate from")
    ap.add_argument("--sample", nargs="+", metavar="IMG",
                    help="scene-robust mode: sample the bar/fish colors across one "
                         "or more full-screen screenshots (use different scenes!)")
    ap.add_argument("--learn", nargs="+", metavar="PATH",
                    help="no-window training: learn colors from a folder/list of "
                         "sample frames, then report which it detects")
    ap.add_argument("--review", nargs="+", metavar="PATH",
                    help="GUI review: confirm each detection, hand-fix the misses, "
                         "and relearn colors from what you approve")
    ap.add_argument("--hex", nargs="+", metavar="NAME=HEX", dest="hexes",
                    help="set colors directly, e.g. --hex green=#74faa1 fish=#fdf289")
    ap.add_argument("--config", default=None, help="config path (default config.json)")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config.load()

    if args.review:
        if not _gui_available():
            raise SystemExit("--review needs the GUI build of OpenCV "
                             "(pip install opencv-python in a venv).")
        _review_calibrate(cfg, args.review, args.config)
        return

    if args.hexes:
        for item in args.hexes:
            name, _, value = item.partition("=")
            if name == "green":
                cfg.green.lower, cfg.green.upper = hsv_range_from_hex(value, GREEN_TOL)
            elif name == "fish":
                cfg.fish.lower, cfg.fish.upper = hsv_range_from_hex(value, LINE_TOL)
            else:
                raise SystemExit(f"--hex name must be 'green' or 'fish', got '{name}'")
            lo, hi = (cfg.green.lower, cfg.green.upper) if name == "green" \
                else (cfg.fish.lower, cfg.fish.upper)
            print(f"{name}: {value} -> HSV{hex_to_hsv(value)}  range {lo}-{hi}")
        cfg.persist(args.config, colors=True)
        print("Saved colors to calibration.json.")
        return

    if args.learn:
        paths = _expand_paths(args.learn)
        print(f"Learning colors from {len(paths)} sample(s)...")
        report = _learn_from_images(cfg, paths)
        ok = sum(1 for _, s, *_ in report if s == "OK")
        print(f"\ngreen={cfg.green.lower}-{cfg.green.upper}  "
              f"fish={cfg.fish.lower}-{cfg.fish.upper}")
        print(f"the live detector finds the minigame in {ok}/{len(report)} samples:")
        for p, status, reason, center, fx in report:
            extra = f"  band={center:.0f} fish={fx:.0f}" if status == "OK" else f"  ({reason})"
            print(f"  [{status:4}] {os.path.basename(p)}{extra}")
        cfg.persist(args.config, colors=True)
        print("\nSaved learned colors to calibration.json. For MISS samples, run "
              "`calibrate.py --review <those images>` to hand-fix them, or press F7 "
              "in-game if the bar sits outside your capture area.")
        return

    if args.sample:
        if not _gui_available():
            raise SystemExit("--sample needs the GUI build of OpenCV "
                             "(pip install opencv-python in a venv).")
        _sample_calibrate(cfg, args.sample, args.config)
        return

    if not args.image:
        raise SystemExit("calibrate needs a screenshot: pass --image shot.png "
                         "(or use --review / --sample / --learn / --hex).")
    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"could not read image: {args.image}")

    if not _gui_available():
        raise SystemExit("--image needs the GUI build of OpenCV (pip install "
                         "opencv-python in a venv). Without it, use --learn or --hex.")

    # Live-tune the color ranges against the capture area the bot actually scans.
    cv2.namedWindow(CONTROLS, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS, 460, 1)
    _add_color_trackbars("green", cfg.green)
    _add_color_trackbars("fish", cfg.fish)

    print("Tune the trackbars until the green box hugs the safe zone and the red "
          "line sits on the fish.  s=save  r=reset  q=quit")
    while True:
        g_lo, g_hi = _read_color("green")
        f_lo, f_hi = _read_color("fish")
        crop, band, fish_x, green_mask, fish_mask, reason = _live_view(
            frame, cfg, (g_lo, g_hi), (f_lo, f_hi))

        overlay = annotate(crop, band, fish_x)
        label = (f"error={fish_x - band.center:+.0f}px" if fish_x is not None
                 else reason)
        cv2.putText(overlay, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)

        masks = cv2.cvtColor(cv2.bitwise_or(green_mask, fish_mask), cv2.COLOR_GRAY2BGR)
        stack = np.vstack([overlay, masks]) if overlay.shape == masks.shape else overlay
        cv2.imshow(PREVIEW, stack)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            defaults = Config()
            for prefix, rng in (("green", defaults.green), ("fish", defaults.fish)):
                for i, ch in enumerate(CHANNELS):
                    cv2.setTrackbarPos(f"{prefix} {ch} lo", CONTROLS, rng.lower[i])
                    cv2.setTrackbarPos(f"{prefix} {ch} hi", CONTROLS, rng.upper[i])
        if key == ord("s"):
            cfg.green.lower, cfg.green.upper = g_lo, g_hi
            cfg.fish.lower, cfg.fish.upper = f_lo, f_hi
            cfg.persist(args.config, colors=True)
            print(f"Saved green={g_lo}-{g_hi} fish={f_lo}-{f_hi}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

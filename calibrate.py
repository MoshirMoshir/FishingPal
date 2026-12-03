"""Calibration for FishingPal.

Work from *full-screen screenshots* taken at your native resolution while the
fishing minigame is on screen (so a region maps 1:1 to live capture). Main modes:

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
import json
import os

import cv2
import numpy as np

from config import Config
from vision import annotate, color_mask, detect, find_band, find_marker_x, locate_bar

# Pixel-count thresholds for the calibrate-time preview/locate helpers only. The
# live bot's detector is geometric (no pixel counts), so these don't belong in the
# shared config — they live here, next to the only code that uses them.
MIN_BAND_PIXELS = 150
MIN_FISH_PIXELS = 12


def _persist(cfg, path, colors=False, region=False):
    """Save settings. With an explicit --config path, write one combined file;
    otherwise split shared colors into calibration.json and local settings into
    config.json."""
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg.to_dict(), fh, indent=2)
        return
    if colors:
        cfg.save_calibration()
    if region:
        cfg.save()  # rewrites config.json without calibration keys
    elif colors:
        Config.strip_calibration_from_local()  # don't let stale colors shadow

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


def _sample_located(img, green_rng, fish_rng, cfg, require_marker):
    """Locate the bar in a full frame and return vivid green/fish HSV samples.

    Samples by *broad hue family + vividness* inside the located bar region (not
    by the seed range itself), so the learned range can widen to scenes the seed
    didn't quite cover, without chasing the background. Returns (green, fish) HSV
    pixel arrays (either may be None), or None if the bar wasn't found.
    """
    loc = locate_bar(img, green_rng, fish_rng, require_marker=require_marker,
                     min_fish_pixels=MIN_FISH_PIXELS)
    if loc is None:
        return None
    crop = img[loc["top"]:loc["top"] + loc["height"], loc["left"]:loc["left"] + loc["width"]]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    g = _hue_gate(hsv, 38, 98)   # green / teal family
    f = _hue_gate(hsv, 8, 37)    # yellow / orange family
    return (g if len(g) else None), (f if len(f) else None)


def _learn_from_images(cfg, paths, require_marker, rounds=3):
    """Learn green/fish HSV ranges from many sample frames (locate -> sample ->
    refine, repeated). Returns a per-image PASS/PARTIAL/MISS report."""
    imgs = [(p, cv2.imread(p)) for p in paths]
    imgs = [(p, i) for p, i in imgs if i is not None]
    if not imgs:
        raise SystemExit("no readable images to learn from")

    g_rng, f_rng = (cfg.green.lower, cfg.green.upper), (cfg.fish.lower, cfg.fish.upper)
    for rnd in range(rounds):
        greens, fishes, found = [], [], 0
        for _, img in imgs:
            res = _sample_located(img, g_rng, f_rng, cfg, require_marker)
            if res is None:
                continue
            found += 1
            if res[0] is not None:
                greens.append(res[0])
            if res[1] is not None:
                fishes.append(res[1])
        print(f"  round {rnd + 1}: located bar in {found}/{len(imgs)} samples")
        if not greens or not fishes:
            break
        g_rng, f_rng = _range_from(greens), _range_from(fishes, tol=LINE_TOL)

    cfg.green.lower, cfg.green.upper = list(g_rng[0]), list(g_rng[1])
    cfg.fish.lower, cfg.fish.upper = list(f_rng[0]), list(f_rng[1])

    report = []
    for p, img in imgs:
        loc = locate_bar(img, g_rng, f_rng, require_marker=require_marker,
                         min_fish_pixels=MIN_FISH_PIXELS)
        if loc is None:
            report.append((p, "MISS", None, None))
            continue
        crop = img[loc["top"]:loc["top"] + loc["height"], loc["left"]:loc["left"] + loc["width"]]
        band, fx, _, _ = detect(crop, cfg.green.as_tuples(), cfg.fish.as_tuples(),
                                MIN_BAND_PIXELS, MIN_FISH_PIXELS, cfg.track_in_bar)
        status = "OK" if (band is not None and fx is not None) else "PARTIAL"
        report.append((p, status, band.center if band else None, fx))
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
        cv2.putText(big, "LINE (target, in bar)", (max(2, int(fish_x * s) + 4), 34),
                    _FONT, 0.5, (40, 40, 255), 1, cv2.LINE_AA)
    maskbig, _ = _scaled(cv2.cvtColor(cv2.bitwise_or(gm, fm), cv2.COLOR_GRAY2BGR))
    w = max(big.shape[1], maskbig.shape[1])
    head = _panel(w, [
        (title, (230, 230, 230)),
        (f"green zone: {'FOUND' if band is not None else 'NOT FOUND'}     "
         f"line: {'FOUND' if fish_x is not None else 'NOT FOUND'}", (150, 230, 150)),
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
        band, fxc, gm, _ = detect(area, g_rng, f_rng, MIN_BAND_PIXELS,
                                  MIN_FISH_PIXELS, cfg.track_in_bar)
        fm_show = color_mask(area, *f_rng)  # full marker mask, for color feedback
        key = _show(_detection_view(area, band, fxc, gm, fm_show,
                                    f"{tag}: AFTER your fix",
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
        loc = locate_bar(img, g_cur, f_cur, require_marker=cfg.require_marker,
                         min_fish_pixels=MIN_FISH_PIXELS)
        choice = "n"
        crop = gm = used = None
        if loc is not None:
            crop = img[loc["top"]:loc["top"] + loc["height"],
                       loc["left"]:loc["left"] + loc["width"]]
            band, fx, gm, used = detect(crop, g_cur, f_cur, MIN_BAND_PIXELS,
                                        MIN_FISH_PIXELS, cfg.track_in_bar)
            # Show the FULL marker mask so the icon is visible if its color
            # matches; sampling still uses the clean in-bar/icon region (`used`).
            fm_show = color_mask(crop, *f_cur)
            key = _show(_detection_view(crop, band, fx, gm, fm_show, tag,
                                        "Correct?   Y = yes   N = fix it   S = skip   Q = stop"))
            if key in (ord("y"), 13, 32):
                choice = "y"
            elif key == ord("s"):
                choice = "s"
            elif key in (ord("q"), 27):
                break
        else:
            print(f"{tag}: nothing detected here — mark it by hand.")

        if choice == "y":
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            if int((gm > 0).sum()):
                green_s.append(hsv[gm > 0])
            if int((used > 0).sum()):
                fish_s.append(hsv[used > 0])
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
        _persist(cfg, path, colors=True)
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
    p0, f0 = frames[0]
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
        crop = f[r["top"]:r["top"] + r["height"], r["left"]:r["left"] + r["width"]]
        band, fx, gm, fm = detect(crop, cfg.green.as_tuples(), cfg.fish.as_tuples(),
                                  MIN_BAND_PIXELS, MIN_FISH_PIXELS, cfg.track_in_bar)
        overlay = annotate(crop, band, fx)
        masks = cv2.cvtColor(cv2.bitwise_or(gm, fm), cv2.COLOR_GRAY2BGR)
        view = np.vstack([overlay, masks]) if overlay.shape == masks.shape else overlay
        cv2.imshow(f"preview: {p}", view)
        if (cv2.waitKey(0) & 0xFF) == ord("q"):
            save = False
        cv2.destroyWindow(f"preview: {p}")

    if save:
        _persist(cfg, path, colors=True, region=True)
        print("Saved calibration + region.")
    else:
        print("Quit without saving (press q skips save).")


def _auto_region_from_green(frame, green_range, pad: int = 14):
    """Locate a box around the green bar by scanning the whole frame.

    The green safe zone is only part of the track the fish roams, so the box is
    padded generously sideways (by the band's own width) to keep the marker in
    frame even when it drifts outside the green.
    """
    mask = color_mask(frame, *green_range)
    band = find_band(mask, min_pixels=200, min_col=max(3, frame.shape[0] // 120))
    if band is None:
        return None
    rows = np.flatnonzero(mask[:, band.left:band.right + 1].sum(axis=1) > 0)
    if rows.size == 0:
        return None
    top, bot = int(rows.min()), int(rows.max())
    pad_x = max(pad, band.width)
    left = max(0, band.left - pad_x)
    right = min(frame.shape[1] - 1, band.right + pad_x)
    top = max(0, top - pad)
    bot = min(frame.shape[0] - 1, bot + pad)
    return {"left": left, "top": top, "width": right - left, "height": bot - top}


def _report_detection(crop, cfg) -> None:
    band = find_band(color_mask(crop, *cfg.green.as_tuples()), MIN_BAND_PIXELS)
    fish_x = find_marker_x(color_mask(crop, *cfg.fish.as_tuples()), MIN_FISH_PIXELS)
    print("  green band:", "center=%.0f width=%d px=%d" % (band.center, band.width, band.pixels)
          if band else "NOT FOUND (tune 'green' in config.json)")
    print("  fish marker:", "x=%.0f" % fish_x if fish_x is not None
          else "NOT FOUND (tune 'fish' in config.json)")


def _auto_calibrate(cfg, frame, origin, path) -> None:
    """No-window calibration: find the bar and save config.json."""
    region = _auto_region_from_green(frame, cfg.green.as_tuples())
    if region is None:
        raise SystemExit(
            "Auto-calibration could not find a green bar in the frame.\n"
            "Make sure the screenshot shows the fishing minigame, or adjust the\n"
            "'green' HSV range in config.json and retry."
        )
    cfg.region = {"left": region["left"] + origin[0], "top": region["top"] + origin[1],
                  "width": region["width"], "height": region["height"]}
    print(f"Detected region: {cfg.region}")
    r = region
    crop = frame[r["top"]:r["top"] + r["height"], r["left"]:r["left"] + r["width"]]
    _report_detection(crop, cfg)
    _persist(cfg, path, colors=True, region=True)
    print("Saved. Run `python autofish.py --debug` and sanity-check the readout.")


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
    ap.add_argument("--auto", action="store_true",
                    help="no-window mode: auto-find the bar and save config.json")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config.load()
    origin = (0, 0)  # absolute screen offset of the captured frame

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
        _persist(cfg, args.config, colors=True)
        print("Saved colors to calibration.json.")
        return

    if args.learn:
        paths = _expand_paths(args.learn)
        print(f"Learning colors from {len(paths)} sample(s)...")
        report = _learn_from_images(cfg, paths, require_marker=cfg.require_marker)
        ok = sum(1 for _, s, *_ in report if s == "OK")
        print(f"\ngreen={cfg.green.lower}-{cfg.green.upper}  "
              f"fish={cfg.fish.lower}-{cfg.fish.upper}")
        print(f"detected the bar + fish in {ok}/{len(report)} samples:")
        for p, status, center, fx in report:
            extra = f"  band={center:.0f} fish={fx:.0f}" if status == "OK" else ""
            print(f"  [{status:7}] {os.path.basename(p)}{extra}")
        _persist(cfg, args.config, colors=True)
        print("\nSaved learned colors to calibration.json. For PARTIAL/MISS samples, "
              "run `calibrate.py --review <those images>` to hand-fix them. (Colors "
              "only — your `region` is unchanged.)")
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

    # Headless OpenCV (or --auto): skip the interactive windows entirely.
    if args.auto or not _gui_available():
        if not args.auto:
            print("This OpenCV build has no GUI support (opencv-python-headless).\n"
                  "Running auto-calibration. For the interactive tuner instead, run:\n"
                  "  pip uninstall -y opencv-python-headless opencv-python\n"
                  "  pip install opencv-python\n")
        _auto_calibrate(cfg, frame, origin, args.config)
        return

    # 1) Pick the region bracketing the horizontal fishing bar (scaled to fit,
    #    so a multi-monitor virtual desktop is selectable).
    print("Draw a box around the fishing bar, then press Enter (c to cancel).")
    x, y, w, h = _select_roi_scaled("Select fishing bar region", frame)
    if w == 0 or h == 0:
        print("No region selected; keeping existing region.")
        x, y, w, h = (
            cfg.region["left"] - origin[0],
            cfg.region["top"] - origin[1],
            cfg.region["width"],
            cfg.region["height"],
        )
    cfg.region = {"left": int(x) + origin[0], "top": int(y) + origin[1],
                  "width": int(w), "height": int(h)}

    # 2) Live-tune the color ranges against the chosen region.
    cv2.namedWindow(CONTROLS, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS, 460, 1)
    _add_color_trackbars("green", cfg.green)
    _add_color_trackbars("fish", cfg.fish)

    print("Tune the trackbars until the green box hugs the safe zone and the red "
          "line sits on the fish.  s=save  r=reset  q=quit")
    while True:
        crop = frame[y:y + h, x:x + w]

        g_lo, g_hi = _read_color("green")
        f_lo, f_hi = _read_color("fish")
        green_mask = color_mask(crop, g_lo, g_hi)
        fish_mask = color_mask(crop, f_lo, f_hi)
        band = find_band(green_mask, MIN_BAND_PIXELS)
        fish_x = find_marker_x(fish_mask, MIN_FISH_PIXELS)

        overlay = annotate(crop, band, fish_x)
        if band and fish_x is not None:
            err = fish_x - band.center
            cv2.putText(overlay, f"error={err:+.0f}px", (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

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
            _persist(cfg, args.config, colors=True, region=True)
            print(f"Saved region={cfg.region} green={g_lo}-{g_hi} fish={f_lo}-{f_hi}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

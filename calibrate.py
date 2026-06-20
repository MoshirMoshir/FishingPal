"""Interactive calibration for FishingPal.

Pick the fishing-bar region and tune the green / fish color ranges, then save to
config.json. Two modes:

    python calibrate.py --image shot.png   # from a full-screen screenshot (best)
    python calibrate.py --live             # from a live screen capture

In --image mode, use a *full-screen* screenshot taken at your native resolution
(e.g. while the fishing minigame is on screen) so the region maps 1:1 to live
capture.

Keys:  s = save config.json    r = reset color ranges    q / Esc = quit
Requires opencv-python (the GUI build, not the headless one).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from config import Config
from vision import annotate, color_mask, find_band, find_marker_x

CONTROLS = "FishingPal controls"
PREVIEW = "FishingPal preview"
CHANNELS = ("H", "S", "V")


def _grab_full_monitor():
    import mss

    sct = mss.mss()
    mon = sct.monitors[1]  # primary monitor
    img = cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
    return img, mon


def _add_color_trackbars(prefix: str, rng):
    for i, ch in enumerate(CHANNELS):
        hi = 179 if ch == "H" else 255
        cv2.createTrackbar(f"{prefix} {ch} lo", CONTROLS, int(rng.lower[i]), hi, lambda *_: None)
        cv2.createTrackbar(f"{prefix} {ch} hi", CONTROLS, int(rng.upper[i]), hi, lambda *_: None)


def _read_color(prefix: str):
    lo = [cv2.getTrackbarPos(f"{prefix} {ch} lo", CONTROLS) for ch in CHANNELS]
    hi = [cv2.getTrackbarPos(f"{prefix} {ch} hi", CONTROLS) for ch in CHANNELS]
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate FishingPal")
    ap.add_argument("--image", help="full-screen screenshot to calibrate from")
    ap.add_argument("--live", action="store_true", help="calibrate from live screen capture")
    ap.add_argument("--config", default=None, help="config path (default config.json)")
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config.load()
    origin = (0, 0)  # absolute screen offset of the captured frame

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"could not read image: {args.image}")
        live = False
    else:
        frame, mon = _grab_full_monitor()
        origin = (mon["left"], mon["top"])
        live = True

    # 1) Pick the region bracketing the horizontal fishing bar.
    print("Draw a box around the fishing bar, then press Enter (c to cancel).")
    x, y, w, h = cv2.selectROI("Select fishing bar region", frame, showCrosshair=True)
    cv2.destroyWindow("Select fishing bar region")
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

    grabber = None
    if live:
        from vision import ScreenGrabber

        grabber = ScreenGrabber(cfg.region)

    print("Tune the trackbars until the green box hugs the safe zone and the red "
          "line sits on the fish.  s=save  r=reset  q=quit")
    while True:
        if live:
            crop = grabber.grab()
        else:
            crop = frame[y:y + h, x:x + w]

        g_lo, g_hi = _read_color("green")
        f_lo, f_hi = _read_color("fish")
        green_mask = color_mask(crop, g_lo, g_hi)
        fish_mask = color_mask(crop, f_lo, f_hi)
        band = find_band(green_mask, cfg.min_band_pixels)
        fish_x = find_marker_x(fish_mask, cfg.min_fish_pixels)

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
            cfg.save(args.config) if args.config else cfg.save()
            print(f"Saved region={cfg.region} green={g_lo}-{g_hi} fish={f_lo}-{f_hi}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

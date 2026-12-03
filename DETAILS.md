# FishingPal — details

For install/run/controls, see the
[README](README.md).

## Contents
- [How detection works](#how-detection-works)
- [The controller](#the-controller)
- [Capture, CPU, and the F7 box](#capture-cpu-and-the-f7-box)
- [Calibration](#calibration)
- [Where settings live](#where-settings-live)
- [Tuning (`config.json`)](#tuning-configjson)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Notes & limits](#notes--limits)

## How detection works

```
game window ──grab slice──► OpenCV HSV ──► green zone center ┐
                                           marker x          ├─► error = marker - zone
                                                             ┘
   error > 0 (marker right of zone) ──► HOLD  left mouse  (zone moves right)
   error < 0 (marker left  of zone) ──► RELEASE           (zone drifts left)
```

Detection is **geometric and resolution-independent** - Each frame:

1. **Find the bar.** Threshold the green color, then keep green blobs shaped like
   the bar by **aspect ratio** — clearly wider than tall, but not a hairline
   (roughly 4–22× wider than high). That single band rejects both the
   false positives that look nothing like the bar: roughly-**square** green (water,
   terrain, health bars) below the band, and thin green **slivers** above it. A
   small width floor drops tiny specks. There's no minimum-height gate — the bar is
   thin, and aspect already covers length, so even the smallest safe zone qualifies.
2. **Pair it with the marker.** For each bar candidate, sum the yellow mask per
   column across the bar's rows, *extended upward to include the fish icon*. The
   line (in the bar) and the icon (above it) stack at the same x, so that column
   dominates — robust even when the thin line alone is faint.
3. **Require the pairing.** A green bar *and* an aligned marker must both exist,
   which rejects other green HUD. Then track the marker's x by continuity,
   preferring the cluster nearest last frame.

Because the detector re-runs from scratch every frame, it **always re-acquires** —
losing the line for a moment (or moving the camera) can't leave it stuck. Every
threshold is a *fraction of the captured frame*, so the same calibration should work at
any resolution or `capture_scale`.

Run `python vision.py` for a headless self-test of all of the above (synthetic
frames: real bars at two resolutions, false positives, health bars, scatter).

## The controller

Keeping the marker centered isn't a simple "hold if it's to the right" — the bar
carries momentum and the fish can move faster than the bar, so naive control
overshoots and the fish escapes. FishingPal estimates the **velocity of both the
fish and the bar** each frame, predicts a short time ahead, and **leads the fish**
by its own velocity. It also **self-calibrates** (`adapt`): it measures the bar's
and fish's speeds while you play and stretches the look-ahead when the fish is
outrunning the bar. In simulation this roughly halves the "fish escaped the zone"
rate versus naive control.

```bash
python controller.py          # closed-loop sim: predictive vs naive
```

## Capture, CPU, and the F7 box

The bot grabs a *fraction* of the focused game window each frame (`capture_frac`,
default the **centre third across, 2nd quarter from the top**), not the whole
desktop. Working off a window fraction is what makes it resolution- and
monitor-independent.

**Frame the bar with F7.** Press F7 to enter setup mode: the status overlay
becomes draggable and a translucent green **capture box** appears over the slice
the bot scans. Drag it and pull the **↘** grip to resize so it brackets the
fishing bar, then press F7 again to lock — the box is stored as window fractions,
so it follows the game across resolutions.

**CPU.** Defaults keep it low even at 4K:
- `capture_scale` `0.5` downsamples the slice before detection (a quarter of the
  pixels; the bar/line are still found and all thresholds are fractions).
- The loop runs at full `target_fps` **only while a catch is engaged**; the rest
  of the time it **idle-polls at ~10 fps**, so waiting between catches (most of the
  armed time) is cheap.

Because of that split, `target_fps` is effectively the *fishing-only* rate, so it
defaults high (`60`) for tight control — see below. To trim CPU further: tighten
the F7 box (fewer captured pixels), or set `capture_scale` to `0.25` at very high
resolution. Lowering `target_fps` mostly just loosens control now; it only saves
CPU during the brief catches.

**Tightness vs. frame rate.** The mouse actuator is binary — one hold/release per
frame — and the bar carries momentum, so a *low* fishing rate means long pulses
that overshoot (the bar visibly bobs back and forth; fast fish briefly escape). A
*higher* rate means shorter pulses and tighter tracking. In the controller sim,
mean tracking error drops from ~25px at 20 fps to ~17px at 60 fps (`python
controller.py` prints this). So `target_fps` `60` is the default; raise toward
`90`+ for even tighter control if a catch's CPU spike is acceptable, or pair it
with a smaller `hysteresis_px` for a tighter dead-band.

**Hi-DPI / display scaling (4K at 150%, etc.).** The bot makes itself per-monitor
DPI-aware on startup so window rects, the grab, and the overlay share one pixel
space. Without it, Windows hands back *scaled* coordinates and the bot would grab
a smaller, offset slice — the bar on screen but never detected, with the capture
box looking perfectly placed. (Classic "calibrates fine, misses live" after moving
to a scaled 4K display. If your overlay position shifts once DPI-aware, just
re-place it with F7.)

**`--live`** adds an overlay pane showing the detection masks: dim grayscale for
context, **green** where the zone color matched, **white** where the line color
matched, with the locked bar/line drawn on top. Bar visible but no white line →
recalibrate the line color. Wrong part of the screen → re-frame with F7.

## Calibration

Detection needs two colors: the green safe zone and the yellow line/fish marker.
The repo ships with Palworld's (green `#74faa1`, fish/line `#fdf289`) in the
committed `calibration.json`, so most users never calibrate. Re-learn them only if
your game looks different and detection struggles. Work from **full-screen
screenshots** taken during the minigame, ideally across **several scenes** (ocean,
cave, day, night) so the colors span lighting changes.

Every mode crops each screenshot with your `capture_frac` (the F7 box), downscales
by `capture_scale`, and runs the live bot's own detector, so a pass here means
the bot will see it too. That's why the screenshots must be the whole game
window: take them in **borderless** mode, not windowed or across all monitors.

**Fastest — from hex (`--hex`):**
```bash
python calibrate.py --hex green=#74faa1 fish=#fdf289
```
Writes ranges centered on those colors, widened in saturation/value for lighting.

**Recommended — batch-learn (`--learn`, no clicking):**
```bash
python calibrate.py --learn samples/
```
Detects the minigame in each frame (starting from the current colors), samples
vivid green pixels from the bar and yellow from around the marker, refines over a
few passes, and prints a per-sample OK/MISS report with the reason for each miss.
It's headless. A miss like "no green blob" often means the bar sits outside your
capture area: press F7 in-game first.

**Review & fix (`--review`, best after `--learn`):**
```bash
python calibrate.py --review samples/
```
Each shot pops up a labeled view (top = screenshot with what it found; bottom =
matched-pixels mask). Then: **y/Enter** keep · **n** hand-fix (box the bar area,
then on a zoomed view the green zone and the line, with a verify step) · **s**
skip · **q** stop. Each fix recomputes the colors and re-detects the rest, so you
usually only correct the first few. You only ever box two things — the **green
safe-zone bar** and the **fish marker**; position is found at runtime by shape.

**Manual per-scene (`--sample`):** box the green zone and fish yourself in each
screenshot up front, then step through previews and save.
```bash
python calibrate.py --sample ocean.png cave.png night.png
```

**Trackbars (`--image`):** shows your capture area of one screenshot; tune the
H/S/V sliders until the green box hugs the zone and the red line sits on the
marker. `s` save colors, `r` reset, `q` quit.
```bash
python calibrate.py --image shot.png
```

> **Headless OpenCV?** If `pip` installed `opencv-python-headless`, the
> interactive modes won't open windows — use `--hex` or `--learn`, or
> install `opencv-python` in your venv. The bot itself runs fine either way.
>
> **HSV tip:** hue is 0–179 in OpenCV. Green ≈ 38–85, yellow ≈ 20–37. Widen the
> S/V *low* bounds if detection drops out; narrow the hue if colors bleed.

## Where settings live

Two files:
- **`calibration.json`** — the trained colors (green/fish).
  **Committed to the repo** because it's resolution-independent
  and shared, so a fresh clone usually needs no color calibration.
- **`config.json`** — your machine's capture box, control tuning, and hotkeys.
  Gitignored (per-machine). Written by the bot (F7) and the calibrate tools.

`Config.load` layers code defaults < `calibration.json` < `config.json`. Pass
`--config one.json` to keep everything in one file instead.

## Tuning (`config.json`)

Start from `config.example.json` (copy to `config.json`, or just run the bot/
calibrate, which write it). Key fields:

| Field | Meaning |
|-------|---------|
| `capture_frac` | Slice of the game window to capture, fractions `x/y/w/h` (0–1). Set it visually with **F7**. |
| `capture_scale` | Downscale the slice before detection (`1.0` native, `0.5` = ¼ the pixels; clamped to 0.1–1). Lower if CPU is high. |
| `green` / `fish` | HSV `lower`/`upper` bounds for the zone and the marker (from calibration). |
| `target_fps` | Frame rate **while fishing** (idle-polls at ~10 fps otherwise, so this barely affects average CPU). Higher = shorter mouse pulses = tighter tracking; `60` is a good default, `90`+ even tighter. |
| `control_lead` | Seconds to **lead the fish** by its velocity. Raise if the fish slips ahead of the bar. |
| `control_kd` | Seconds to **look ahead on the bar** (brakes earlier). Raise if it overshoots/wobbles. |
| `hysteresis_px` | Hold/release switching band. Raise to reduce twitchiness. |
| `pos_smooth` / `vel_smooth` | 0–1 smoothing; **lower = smoother** (noisy detection), higher = snappier. |
| `adapt` | Self-tune the look-ahead to measured speeds while fishing. |
| `band_stability_ratio` | Reject a frame whose green band balloons past this ×median width (a leak). `≤ 1` disables. |
| `invert_control` | `true` if the bot pushes the bar the **wrong way**. |
| `dropout_grace` | Frames to coast through a brief detection dropout. |
| `engage_frames` / `disengage_frames` | Debounce before engaging / releasing. |
| `auto_detect` | Only act while the minigame is detected (leave `true`). |
| `focus_title` | Pin a focus window by title (empty = capture on arm; F5 to change). |
| `region` | Fallback screen rectangle, used only if the window rect can't be read. |
| `arm_hotkey` / `quit_hotkey` | Global hotkeys (default `f6` / `f8`). |
| `overlay_xy` | Where you dragged the overlay with **F7** (`null` = use `--overlay-pos`). |

**If the fish still escapes:** confirm `--debug` shows steady `band`/`line` and
sane velocities, then bump `control_lead` (chase sooner) and `control_kd` (brake
sooner) by ~0.03 each. If it gets twitchy, lower `pos_smooth`/`vel_smooth` toward
~0.4 or raise `hysteresis_px`.

## Troubleshooting

- **Clicks do nothing in-game** → run the terminal as Administrator; confirm
  `pydirectinput` installed (the `Input backend:` line on startup says which).
- **Chases the bar the wrong way** → `"invert_control": true`.
- **Acts on something that isn't the minigame** (a green sliver, or water + a foam
  edge) → the aspect-band gate (a real bar is ~4–22× wider than tall) drops these
  by shape, independent of the capture box. If one still slips through, tighten the
  **F7** box so the stray green is out of frame.
- **Never engages** → `--live` and look at the pane. Box off the bar → re-place
  with **F7**; bar shows but no white line → recalibrate the line color. `--debug`
  `band`/`line` should read numbers, not `0`.
- **Misses live but calibration looked fine (esp. 1440p → scaled 4K)** → display
  scaling; the bot is DPI-aware now — confirm with `--live`, re-frame with **F7**.
- **High CPU** → tighten the **F7** box, lower `target_fps`, and/or
  `"capture_scale": 0.25`.
- **Overshoots / wobbles** → raise `control_kd` and `hysteresis_px`; tighten the
  box so it doesn't pick up other green.
- **Fish outruns the bar** → raise `control_lead`; keep `adapt: true`.
- **Misreads in some scenes** → screenshot them and `calibrate.py --review`.
- **Hotkeys ignored** → another app may hold them; change `arm_hotkey` /
  `quit_hotkey`.

## Project layout

| File | Purpose |
|------|---------|
| `autofish.py` | Main bot: capture loop, hotkeys, input backend, status/overlay. |
| `vision.py` | Screen capture + geometric detection (headless self-test). |
| `controller.py` | Predictive tracking controller (headless closed-loop sim). |
| `overlay.py` | Optional always-on-top status overlay + F7 capture box. |
| `window.py` | Foreground-window / DPI helpers (pause when tabbed away). |
| `calibrate.py` | Color calibration tool; writes `calibration.json`. |
| `config.py` | Config dataclass, JSON load/save. |
| `config.example.json` | Default settings to copy from. |

```bash
python vision.py               # detection self-test (synthetic image)
python autofish.py --self-test # control-law + engagement self-test
python controller.py           # predictive-vs-naive control sim
```

## Notes & limits

- This bot only handles the **bar** mechanic you keep the marker inside. A
  separate tension/reel gauge, if your UI has one, is ignored.
- It needs the game visible and unobstructed; overlays or notifications over the
  bar can throw off detection.
- Personal player use.

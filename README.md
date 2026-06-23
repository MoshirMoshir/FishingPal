# FishingPal — Palworld Auto-Fisher

A lightweight screen-vision bot for the Palworld fishing minigame. It watches a
region of your screen, finds the green **safe zone** and the **fish/line
marker**, and holds/releases the **left mouse button** to keep the marker inside
the green bar until the fish is caught.

- 🎣 Pure screen vision — reads pixels only, no game files or memory access.
- 🟢 Color-tracking controller keeps the bar aligned with the fish.
- ⌨️ Hotkey arm/disarm (**F6**) and quit (**F8**).
- 🔎 Auto-detect: only clicks while the minigame is actually on screen.
- 🪟 Captures just the **game window** (not the whole desktop) — light on CPU,
  multi-monitor safe, and resolution-independent.
- 🛠️ Interactive calibration tool for your resolution/colors.

> Single-player / personal automation. Use it on your own game and have fun.

---

## Quick start

The repo ships with the Palworld colors and finds the bar on screen by itself, so
most people can just install and fish.

```powershell
# 1. one-time setup (use a virtualenv)
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. fish: run this, switch to Palworld, start a catch, press F6 to arm
.venv\Scripts\python.exe autofish.py
```

If detection is ever off in your game, re-calibrate the colors once (see below) —
no region needed; it captures a slice of the **game window**, so the same
calibration works at any resolution.

**Hotkeys:** **F6** arm/disarm · **F8** quit · **F5** set focus window ·
**F7** move the overlay **& resize the capture area**.

That's it. If detection misbehaves in some scenes, take a few screenshots there
and run `calibrate.py --review samples/`. Everything below is detail.

---

## How it works

```
screen ──mss──► crop ──OpenCV HSV──► green zone center  ┐
                                     fish marker x       ├─► error = fish - zone
                                                         ┘
   error > 0 (fish right of zone) ──► HOLD  left mouse  (zone moves right)
   error < 0 (fish left  of zone) ──► RELEASE           (zone drifts left)
   |error| small                  ──► micro-tap to hover
```

It's a feedback loop running tens of times a second. The `invert_control` flag
flips the hold/release direction if your setup moves the bar the other way.

**Detection is geometric and resolution-independent.** It looks for the shape of
the minigame, not for pixel counts: a **wide, horizontal green bar** paired with a
**yellow marker** (the line crossing the bar, plus the **fish icon** hovering
right above it). Everything is expressed as a *fraction* of the captured frame, so
the same calibration works at any resolution or `capture_scale`. Concretely, each
frame it:
1. finds green blobs and keeps the ones shaped like the bar — **wide** (the safe
   zone spans a real chunk of the frame, ~18%+; real bars run ~26%) and **much
   wider than tall** (aspect ≥ ~4; no minimum height, since the bar is thin). The
   width test rejects stray green **slivers** (the common false positive); the
   aspect test rejects **health bars** (vertical/sideways) and blobby **water/
   terrain** (roughly square);
2. for each candidate, sums the yellow mask per column across the bar's rows
   *extended upward to include the fish icon*; the line and icon stack at the same
   x, so that column dominates — robust even when the thin line alone is faint;
3. requires that pairing to exist (green bar **and** a marker), then tracks the
   marker's x by continuity, preferring the one nearest last frame.

Because the detector re-runs from scratch every frame, it **always re-acquires** —
losing the line for a moment (or moving around) can't leave it permanently stuck.

To keep things fast and accurate it only grabs a **slice of the game window** (not
the whole desktop) — by default the centre third across, 2nd quarter from the top
(the window split into 4 rows), where the bar appears. Press **F7** to drag/resize
that slice to fit your HUD.

## Install

Requires **Python 3.9+**. Built for **Windows** (where Palworld runs); the input
layer falls back to `pynput` elsewhere.

Use a **virtual environment** — it avoids `Access is denied` errors and won't
disturb your system Python:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run everything through that interpreter, e.g.
`.venv\Scripts\python.exe autofish.py`. (Or `.venv\Scripts\Activate.ps1` to
activate the shell; if PowerShell blocks it, first run
`Set-ExecutionPolicy -Scope Process RemoteSigned`.)

> **Headless OpenCV?** If `pip` installed `opencv-python-headless`, the
> interactive calibrator's windows won't open. Either install the GUI build in a
> venv (above), or just calibrate without windows using `--auto` (see below) —
> the bot itself runs fine on the headless build.

On Windows, if hotkeys or in-game clicks don't register, run your terminal **as
Administrator** — the `keyboard` library may need it for global hotkeys, and some
games ignore input from non-elevated senders.

Run Palworld in **Borderless / Windowed** mode so the bot can see the bar (it
can't read a minimized or background window). Any monitor works — capture follows
the focused game window, so multi-monitor setups are fine.

## Calibrate (do this once)

The bar's position and colors depend on your resolution, so calibrate first.

The bar/fish UI is the same color everywhere, but the background changes (ocean
vs cave, day vs night) and leaks into the masks. The robust fix is to learn the
UI colors across **several scenes**, not one.

> The built-in defaults already target the Palworld colors — green bar `#74faa1`
> and fish/line `#fdf289`. The bot also captures the **centre third / 2nd quarter
> from the top** of the game window by default (where the bar sits); press **F7**
> to adjust that region to your HUD.

**Fastest — set colors from hex (`--hex`):** if you know the UI colors, skip the
screenshots entirely:

```bash
python calibrate.py --hex green=#74faa1 fish=#fdf289
```

This writes ranges centered on those colors, widened in saturation/value to
tolerate lighting. Great starting point; use `--learn` below to refine across
scenes if needed.

**Recommended — train on a folder (`--learn`, no clicking):** drop full-screen
screenshots from different scenes into a folder and let the tool learn:

```bash
python calibrate.py --learn samples/
```

It locates the bar in each frame (bootstrapping from your current colors), samples
the vivid green/fish pixels, refines the ranges over a few passes, and prints a
per-sample report:

```
green=[56, 200, 95]-[64, 255, 255]  fish=[20, 180, 90]-[36, 255, 255]
detected the bar + fish in 7/8 samples:
  [OK     ] shot1.png  band=498 fish=699
  [PARTIAL] shot5.png
  [MISS   ] shot8.png
```

It's headless (works without the GUI build), and the samples can be **any
resolution** (it finds the bar by shape/color, not fixed coordinates), so the
learned colors are resolution-independent. It saves only the colors — pair them
with a calibrated `region` for your play resolution.

**Review & fix — `--review` (recommended after `--learn`):** confirm what
`--learn` got right and hand-fix the rest, without recreating any scene:

```bash
python calibrate.py --review samples/
```

**Each fix sharpens the rest:** after every correction the colors are recomputed
and the remaining samples are re-detected with the improved calibration — so you
typically only hand-fix the first few, then just confirm the rest.

Each shot pops up a labeled view — **top** is the screenshot with what it found
(a green box on the **GREEN ZONE** you control, a red line on the **FISH**),
**bottom** is the matched-pixels mask (white = matched). A header says whether the
green zone and line were `FOUND`. Then:
- **y / Enter** — correct; keep these colors.
- **n** — wrong (or a `MISS`): a guided fix — box the **bar area** (rough), then
  on a zoomed view box the **green zone** and the **line**. It re-detects and shows
  the result so you can **Y = keep / R = redo / S = skip** — you confirm the fix
  actually worked.

> The boxes only sample **color** (the green range and the line/marker range);
> *position* is found at runtime by shape — a horizontal green bar paired with the
> yellow marker. The boxes just teach it what colors to look for.
- **s** skip, **q** stop.

So you're only ever boxing two things: the **green safe-zone bar**, and the
**fish marker**. The black-and-white strip is just a debug view of which pixels
the current colors match. It relearns from everything you approved/corrected and
saves — the cleanest way to fix a `MISS` you can't re-capture, since you fix it in
the shot you already have.

**Manual per-scene sampling (`--sample`):** box the green zone and fish yourself in
each scene up front (same idea as `--review`, without the auto pass first):

1. ```bash
   python calibrate.py --sample ocean.png cave.png night.png
   ```
2. On the first image, drag a **tight** box around the bar (the capture region).
3. For **each** image, box the **green safe zone**, then the **fish marker**
   (press `c` to skip one).
4. Step through the previews; confirm the green box hugs the zone and the red line
   sits on the fish in **every** scene, then save.

Both derive a **tight hue** with a **value range wide enough to span bright and
dark scenes** — exactly what fixes "works where I calibrated, misreads elsewhere."

**Simple — trackbars from one screenshot:**
1. Take a **full-screen** screenshot during the minigame.
2. ```bash
   python calibrate.py --image path\to\screenshot.png
   ```
3. Drag a box tightly around the horizontal fishing bar, press **Enter**.
4. Adjust the trackbars until the **green rectangle** hugs the safe zone and the
   **red line** sits on the fish/line marker.
5. Press **s** to save `config.json`, then **q** to quit.

**No-window — `--auto`:** for headless OpenCV (or to skip the trackbars), let the
tool find the bar for you and write `config.json` automatically:

```bash
python calibrate.py --image shot.png --auto
```

It locates the green bar, sizes a region around it, prints what it detected, and
saves the **colors** (the live bot tracks a window fraction, not this region, so
the region is only a fallback). Verify with `python autofish.py --debug`; if the
fish leaves the frame, widen the capture area with **F7** (or `capture_frac.w`).

> Tip: HSV hue is 0–179 in OpenCV. Green ≈ 38–85, yellow fish ≈ 20–37. Widen the
> S/V *low* bounds if detection drops out; narrow the hue if the two colors bleed
> into each other.

## Run

```bash
python autofish.py            # normal: overlay on, captures the game window
python autofish.py --debug    # live readout of bar/line/focus/status/window
python autofish.py --live     # overlay shows what detection sees (masks)
python autofish.py --nogui    # turn the on-screen overlay off
```

1. Switch to Palworld and start fishing.
2. Press **F6** to arm. It captures a slice of the game window, locks onto the bar
   when a catch starts, and plays it. (Before a window is set, the overlay shows
   **"Press F5 to set window"** — arming captures the front window automatically,
   or press **F5** while the game is focused to set it explicitly.)
3. Press **F6** to disarm, **F8** to quit.

**Window-relative capture (no region to calibrate).** Rather than scan the whole
desktop, the bot grabs a *fraction* of the focused game window each frame —
`capture_frac`, defaulting to the **centre third / 2nd quarter from the top**.
Working off a window
fraction makes it **resolution- and monitor-independent** (samples taken at 1440p
keep working at 4K) and keeps CPU low because it processes a small region. The
window it captures is the one that was in front when you armed; press **F5** while
the game is focused to (re)set it.

**Resize the capture area — press F7.** F7 enters move mode: the status overlay
becomes draggable *and* a translucent green **capture box** appears over the slice
the bot scans. Drag it and pull the **↘ grip** to resize so it tightly brackets
the fishing bar (tighter = faster + fewer false hits). Press **F7** again to lock;
the box is converted to window-fractions and saved, so it follows the game even if
you change resolution. Tighten this if detection is flaky or CPU is high.

**High-res and CPU:** the defaults already keep this low — `capture_scale` `0.5`
(a quarter of the pixels; the bar/line are still found fine and thresholds
auto-scale) and `target_fps` `30` (the controller is time-based, so a lower rate
trades reaction granularity, not stability). Together with an F7-tightened box
that's **under ~1% CPU** even at 4K. Knobs, in order of impact: **(1)** tighten the
F7 box to just the bar; **(2)** lower `target_fps` further (e.g. 20); **(3)** keep
`capture_scale` at `0.5` (or `0.25` if you're at very high res). Raise either if
tracking ever feels coarse.

**See what it sees — `--live`.** If detection fails even though the capture box
looks dead-on, run `python autofish.py --live`: the overlay gains a small pane
showing the detection masks — dim grayscale for context, **green** where the zone
color matched, **white** where the line color matched, with the locked band/line
drawn on top. If the bar is visible but there's **no white line**, the line color
needs a quick recalibrate; if the pane shows the **wrong part of the screen**, the
capture region/DPI is off (see below).

**Hi-DPI / display scaling (4K at 150%, etc.):** the bot makes itself
**per-monitor DPI-aware** on startup so window rectangles, the capture grab, and
the overlay all share one pixel space. Without this, Windows hands back *scaled*
coordinates and the bot would grab a smaller, offset slice — the bar on screen but
never detected, with the capture box looking perfectly placed. (This is the usual
culprit behind "calibrates fine, misses live" after moving from 1440p to a scaled
4K display. If you'd previously dragged the overlay, its saved spot may shift once
DPI-aware — just re-place it with **F7**.)

**Overlay (on by default, `--nogui` to disable):** a small always-on-top,
click-through box shows **ARMED/DISARMED** and **FISHING/idle**; with `--debug` it
also shows the last few log lines, fading with age. Place it with `--overlay-pos`
(e.g. `top-left`, `center-right`; 9 presets) or press **F7** to drag it anywhere —
F7 again locks it and remembers the spot. It never grabs the mouse.

**Tab away safely (automatic):** when you arm, the bot remembers whichever window
is in front and only acts while *that* window is focused — alt-tab to a browser
and it pauses and **the overlay hides** (even while disarmed, whenever the game
isn't in front), then both return when you come back. Armed before focusing the
game? Press **F5** while the game is focused to set it. (Or pin one up front with
`--focus-window "Pal"`.)

## The controller

Keeping the marker centered isn't a simple "hold if it's to the right" — the bar
carries momentum and the fish can move faster than the bar, so naive control
overshoots and the fish escapes. FishingPal instead estimates the **velocity of
both the fish and the bar** each frame, predicts a short time ahead, and **leads
the fish** by its own velocity. It also **self-calibrates** (`adapt`): it measures
the bar's and fish's speeds while you play and stretches the look-ahead when the
fish is outrunning the bar.

In simulation this roughly halves the "fish escaped the zone" rate versus the
naive approach. You can verify/extend the logic headless:

```bash
python controller.py          # closed-loop sim: predictive vs naive
```

## Where settings live

Two files:
- **`calibration.json`** — the trained detection data (green/fish colors,
  `track_in_bar`, `require_marker`). It's **committed to the repo** because it's
  resolution-independent and consistent between users, so a fresh clone usually
  needs no color calibration. The calibrate tools write colors here.
- **`config.json`** — your machine's `region`, control tuning, and hotkeys.
  It's gitignored (per-resolution). The calibrate tools that draw a region write
  it here.

`Config.load` layers code defaults < `calibration.json` < `config.json`. (Pass
`--config one.json` to a tool to keep everything in a single file instead.)

## Tuning (`config.json`)

Start from `config.example.json` (copy it to `config.json`, or just run
calibrate). Key fields:

| Field | Meaning |
|-------|---------|
| `capture_frac` | Slice of the game window to capture, as fractions `x/y/w/h` (0–1). Default centre-third / 2nd-quarter-from-top. Set it visually with **F7**. |
| `capture_scale` | Downscale the captured slice before detection (`1.0` = native, `0.5` = quarter the pixels). Lower if CPU is high. |
| `region` | Fallback screen rectangle (`left/top/width/height`, pixels) used only if the window rect can't be read. |
| `green` / `fish` | HSV `lower`/`upper` bounds for the zone and the marker. |
| `control_lead` | Seconds to **lead the fish** by its velocity. Raise if the fish keeps slipping ahead of the bar. |
| `control_kd` | Seconds to **look ahead on the bar** (releases earlier to damp overshoot). Raise if it overshoots and wobbles. |
| `hysteresis_px` | Hold/release switching band. Raise to reduce twitchiness. |
| `pos_smooth` / `vel_smooth` | 0–1 smoothing; **lower = smoother** (use if detection is noisy), higher = snappier. |
| `adapt` | Self-tune the look-ahead to measured speeds while fishing. |
| `band_stability_ratio` | Reject a frame whose green band balloons past this ×median width (a background leak). `<= 1` disables. |
| `invert_control` | Set `true` if the bot pushes the bar the **wrong way**. |
| `track_in_bar` | Only affects the **calibrate** detection preview now; the live bot always pairs the green bar with the line + fish icon. |
| `focus_title` | Pin a focus window by title (empty = capture it on arm; F5 to change). |
| `auto_detect` | Only act while a green bar is detected. |
| `require_marker` | During `--learn`/`--review`, only treat green as the bar if a fish marker is nearby. |
| `dropout_grace` | Frames to coast through a brief detection dropout. |
| `engage_frames` / `disengage_frames` | Debounce before engaging/releasing. |
| `target_fps` | Loop rate cap. The controller is time-based, so this trades CPU for reaction granularity, not stability. ~30 tracks well at well under 1% CPU; raise if tracking feels coarse. |
| `arm_hotkey` / `quit_hotkey` | Global hotkeys. |

**If the fish still escapes:** first confirm `--debug` shows steady `band`/`fish`
numbers and sane `vf`/`vb` velocities. Then, a frame at a time: bump
`control_lead` (chase sooner) and `control_kd` (brake sooner) by ~0.03 each. If
it gets twitchy instead, lower `pos_smooth`/`vel_smooth` toward ~0.4 or raise
`hysteresis_px`.

## Troubleshooting

- **Clicks do nothing in-game** → run the terminal as Administrator; confirm
  `pydirectinput` installed (`Input backend:` line on startup should say so).
- **It chases the fish the wrong way** → set `"invert_control": true`.
- **Acts on something that isn't the minigame** (a green sliver, or green water +
  a foam edge) → the width gate (bar must span ~18%+ of the frame) and aspect gate
  (much wider than tall) drop these, but they're best-effort. If one slips through,
  tighten the **F7** capture box so the real bar fills more of the frame (which
  also raises its width fraction); if a real, very narrow safe zone is *missed*,
  loosen the box so it's a larger share of the view.
- **Never engages** → run `--live` to see what detection sees. Capture box off the
  bar (wrong scene / DPI) → re-place it with **F7**; bar visible but no white line
  → recalibrate the line color; either way `--debug` `band`/`line` should read
  numbers, not `0`.
- **Misses live but calibrates fine (esp. after 1440p → scaled 4K)** → almost
  always DPI scaling. The bot is DPI-aware now, so just confirm with `--live` that
  the pane shows the actual bar; then tighten the **F7** box over it.
- **High CPU** → tighten the capture box with **F7**, lower `target_fps`
  (120 → 60), and/or set `"capture_scale": 0.5`.
- **Overshoots / wobbles** → raise `control_kd` and `hysteresis_px`; tighten the
  capture box (**F7**) so it doesn't pick up other green UI.
- **Fish outruns the bar** → raise `control_lead`; keep `adapt: true`.
- **Misreads in some scenes** → collect screenshots of them and run
  `calibrate.py --review samples/` to confirm the good ones and hand-fix the rest.
- **Hotkeys ignored** → another app may hold them; change `arm_hotkey` /
  `quit_hotkey` in `config.json`.

## Project layout

| File | Purpose |
|------|---------|
| `autofish.py` | Main bot: capture loop, hotkeys, input backend, debug readout. |
| `controller.py` | Predictive tracking controller (headless closed-loop sim). |
| `overlay.py` | Optional always-on-top status overlay (graceful fallback). |
| `window.py` | Foreground-window check (pause when tabbed away). |
| `vision.py` | Screen capture + color detection (headless self-test). |
| `calibrate.py` | Interactive region + color tuner; writes `config.json`. |
| `config.py` | Config dataclass, JSON load/save. |
| `config.example.json` | Default settings to copy from. |

Sanity-check the logic without the game:

```bash
python vision.py               # detection self-test (synthetic image)
python autofish.py --self-test # control-law + engagement self-test
```

## Notes & limits

- This bot only handles the **bar** mechanic you keep the marker inside. If your
  fishing UI also has a separate tension/reel gauge, it's ignored.
- It needs the game visible and unobstructed; overlays or notifications over the
  bar can throw off detection.

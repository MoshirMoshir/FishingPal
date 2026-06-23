# FishingPal — Palworld Auto-Fisher

A lightweight screen-vision bot for the Palworld fishing minigame. It watches the
game window, finds the green **safe zone** and the **fish/line marker**, and
holds/releases the **left mouse button** to keep the marker in the zone until the
fish is caught.

- 🎣 Pure screen vision — reads pixels only, no game files or memory access.
- 🪟 Captures just the **game window**, so it works at any resolution/window size.
- 🔎 Only clicks while the minigame is actually on screen.
- ⌨️ Simple hotkeys, an optional on-screen overlay, and a one-time color setup.
- 🌐 **No mod, no server install — works on any server.** It's a client-side
  script that just watches your screen and moves the mouse, so it runs on any
  Windows client against any server (official, dedicated, or community). The usual
  auto-fishing **mods** instead patch the game to skip / instant-complete the
  catch and have to be installed on **both the server and every client**.

> Use it on your own game and have fun.

---

## Install

Requires **Python 3.9+** on **Windows** (where Palworld runs). Use a **virtual
environment** — it avoids `Access is denied` errors and won't touch your system
Python:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run everything through that interpreter (e.g. `.venv\Scripts\python.exe
autofish.py`). Or activate the shell with `.venv\Scripts\Activate.ps1`; if
PowerShell blocks it, first run `Set-ExecutionPolicy -Scope Process RemoteSigned`.

A couple of Windows notes:
- Run Palworld in **Borderless / Windowed** mode (the bot can't read a minimized
  or fully-fullscreen-exclusive window). Any monitor is fine.
- If hotkeys or in-game clicks don't register, run your terminal **as
  Administrator** — global hotkeys and game input often need it.

## Run

```powershell
.venv\Scripts\python.exe autofish.py            # normal (overlay on)
.venv\Scripts\python.exe autofish.py --nogui    # no on-screen overlay
.venv\Scripts\python.exe autofish.py --debug    # print live detection info
.venv\Scripts\python.exe autofish.py --live     # overlay shows what detection sees
```

1. Launch it, then switch to **Palworld** and start fishing.
2. Press **F6** to arm. It frames the game window, waits for a catch, and plays it.
3. Press **F6** to disarm when you're done, **F8** to quit.

The repo ships with the Palworld colors, so most people can just install and fish.

## Controls

| Key | What it does |
|-----|--------------|
| **F6** | **Arm / disarm.** Armed = the bot watches for the minigame and plays it. Disarmed = it does nothing. |
| **F8** | **Quit.** |
| **F5** | **Set the target window.** The bot only acts while *one* window is in front (so it pauses when you alt-tab away). It picks that window automatically when you arm; press **F5** while Palworld is focused to point it at the game explicitly. |
| **F7** | **Setup mode (frame the bar).** Press once: the overlay becomes draggable **and** a translucent green box appears showing what the bot captures. Drag it and pull the **↘** corner to resize so it brackets the fishing bar. Press **F7** again to lock it in — your placement is saved. |

That's the whole flow: **F5** (point at the game, optional) → **F7** (frame the
bar, optional) → **F6** (fish). The overlay shows **ARMED/DISARMED** and the
current status (`waiting for minigame`, `FISHING…`), and hides itself whenever
Palworld isn't the focused window.

> **Tip:** if detection ever looks off, run with `--live` — the overlay gains a
> little pane showing exactly what the bot sees (green = zone, white = line). It
> makes "why isn't it catching?" obvious at a glance.

## Calibration (usually not needed)

Detection is driven by two colors — the green safe zone and the yellow line/fish
marker — and the repo already ships with Palworld's. If your game looks different
(mods, HDR, a heavily-tinted scene) and detection struggles, you can re-learn the
colors from a few screenshots:

```powershell
.venv\Scripts\python.exe calibrate.py --review samples\
```

The full set of calibration modes (hex, batch-learn, manual, headless) is in
**[DETAILS.md](DETAILS.md#calibration)**.

## Troubleshooting

- **Clicks do nothing in-game** → run the terminal **as Administrator**.
- **It chases the bar the wrong way** → set `"invert_control": true` in
  `config.json`.
- **Doesn't detect / acts on the wrong thing** → run `--live` and look at the
  pane. If the bar isn't framed, press **F7** and drag the green box over it. If
  the bar shows but there's no white line, the line color needs a recalibrate.
- **High CPU** → press **F7** and tighten the capture box to just the bar; you can
  also lower `target_fps` (e.g. to `20`) in `config.json`.
- **Misses live but calibration looked fine (esp. 1440p → scaled 4K)** → almost
  always Windows display scaling; the bot handles it now, just re-frame with
  **F7** if your overlay position shifted.

More fixes and all the tuning knobs are in **[DETAILS.md](DETAILS.md)**.

## How it works (in brief)

Every frame: grab the game-window slice → threshold the green and yellow colors →
find a **wide horizontal green bar paired with a yellow marker** (the line + the
fish icon above it) → steer the mouse to keep them aligned. It recognizes the
minigame by *shape* (a fraction of the frame, so it's resolution-independent), and
a small **predictive controller** leads the moving fish so the zone doesn't
overshoot. Full write-up — detection, the controller, settings, and project
layout — in **[DETAILS.md](DETAILS.md)**.

```powershell
.venv\Scripts\python.exe vision.py        # detection self-test (no game needed)
.venv\Scripts\python.exe controller.py    # controller sim: predictive vs naive
```

# FishingPal — Palworld Auto-Fisher

A lightweight screen-vision bot for the Palworld fishing minigame. It watches the
game window, finds the **green bar** and the **fish/line marker**, and
holds/releases the **left mouse button** to keep the marker in the green zone until the
fish is caught.

- 🎣 Pure screen vision — reads pixels only, no game files or memory access.
- 🪟 Captures just the **game window**, so it works at any resolution/window size.
- 🔎 Only clicks while the minigame is actually on screen.
- ⌨️ Simple hotkeys, an optional on-screen overlay, and a one-time color setup.
- 🌐 **No mod, no server install — works on any server.** It's a client-side
  script that just watches your screen and moves the mouse, so it runs on any
  Windows client against any server (official, dedicated, or community).
> Sit back, relax, and watch it do the work after you get a fish on the line!

---

## Install

Requires **Python 3.11+** on **Windows** (older versions sleep too coarsely to hold the fishing frame rate) (where Palworld runs). Use a **virtual
environment** — it should avoid `Access is denied` errors and won't touch your system

Download a release and unzip it, open the folder, right click and select "open in terminal" (or if you know how to open that directory in the terminal that works too)

After ensuring you are in the same folder, enter these commands:
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Moving forward you'll run using venv (e.g. `.venv\Scripts\python.exe
autofish.py`). Or activate the shell with `.venv\Scripts\Activate.ps1`; if
PowerShell blocks it, first run `Set-ExecutionPolicy -Scope Process RemoteSigned`.

A couple of Windows notes:
- Run Palworld in **Borderless / Windowed** mode (the bot can't read a minimized
  or fully-fullscreen-exclusive window). Any monitor is fine.
- If hotkeys or in-game clicks don't register, run your terminal **as
  Administrator** — global hotkeys and game input often need it.

## Run

To run the program:
```powershell
.venv\Scripts\python.exe autofish.py
```

1. Launch it, then switch to **Palworld** and start fishing.
2. Press **F6** to arm. It frames the game window, waits for a catch, and plays it.
3. Press **F6** to disarm when you're done, **F8** to quit.

The repo ships with the Palworld colors, so most people can just install and fish.

You can also add the following options if you so desire:
- `--nogui` no on-screen overlay
- `--debug` print live detection info
- `--live`  overlay shows what detection sees
## Controls

| Key | What it does |
|-----|--------------|
| **F6** | **Arm / disarm.** Armed = the bot watches the capture area for the minigame. Disarmed = it does nothing/deactivated. |
| **F8** | **Quit.** |
| **F5** | **Set the target window.** The bot only acts while *one* window is in front (so it pauses when you alt-tab away). It picks that window automatically if you do not set it once it arms; press **F5** while Palworld is focused to point it at the window otherwise. |
| **F7** | **Setup mode (frame the bar).** Press once with Palworld in front (set with arm or **F5**): the overlay becomes draggable **and** a translucent green box appears showing what the bot captures. Drag it and pull the **↘** corner to resize so it brackets the fishing bar (It should automatically be set the correct size, but if not you are free to adjust. Press **F7** again to lock it in — your placement is saved. |

> **Tip:** if detection ever looks off, run with `--live` — the overlay gains a
> little pane showing exactly what the bot sees (green = zone, white = line).

## Calibration (usually not needed)

Detection is driven by two colors — the green bar and the yellow line/fish
marker — and the repo already ships with my calibrations. If your game looks different
(mods, HDR, a heavily-tinted scene) and detection struggles, you can re-learn the
colors from a few screenshots.

Take a few screenshots of your screen containing the minigame and put them in a folder (I use "samples"), then run this command:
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
- **High CPU/causes LAG** → press **F7** and reduce capture box as much as possible while still capturing the minigame area; you can
  also lower `target_fps` in `config.json`.
- **Not tracking fish fast enough** → increase the `target_fps` in `config.json`, though this will require more CPU.
- **Misses live but calibration looked fine** → almost
  always Windows display scaling; make sure the capture window completely captures the minigame and re-frame with
  **F7** if your overlay position shifted.

More fixes are in **[DETAILS.md](DETAILS.md)**.

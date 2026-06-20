"""FishingPal — auto-fisher for Palworld.

Watches a region of the screen for the fishing minigame's green "safe zone" and
the fish/line marker, then holds or releases the left mouse button to keep the
zone aligned with the fish until it's caught.

Controls (default):
    F6  arm / disarm the bot
    F8  quit

Usage:
    python autofish.py                # run with config.json (or defaults)
    python autofish.py --debug        # also print live detection info
    python autofish.py --self-test    # check control logic, then exit
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

from config import Config

# Actions the controller can ask for.
HOLD = "hold"      # press & keep left mouse down  -> moves green zone right
RELEASE = "release"  # let left mouse up           -> green zone drifts left
HOVER = "hover"    # micro-tap to roughly hold position


def decide_action(error: float, deadzone: int, invert: bool) -> str:
    """Pure control law. `error = fish_x - green_center_x`.

    Positive error means the fish is to the RIGHT of the zone center, so by
    default we hold (which moves the zone right to catch up). `invert` flips it
    for setups where holding moves the controlled element the other way.
    """
    if invert:
        error = -error
    if error > deadzone:
        return HOLD
    if error < -deadzone:
        return RELEASE
    return HOVER


# --------------------------------------------------------------------------- #
# Mouse input backend. Games read raw input, so on Windows we prefer
# pydirectinput (SendInput + scan codes). pynput is a cross-platform fallback.
# --------------------------------------------------------------------------- #
class MouseButton:
    def __init__(self):
        self._down = False
        self._backend, self.name = self._make_backend()

    @staticmethod
    def _make_backend():
        try:
            import pydirectinput

            pydirectinput.PAUSE = 0.0
            pydirectinput.FAILSAFE = False
            return pydirectinput, "pydirectinput"
        except Exception:
            pass
        try:
            from pynput.mouse import Button, Controller

            ctrl = Controller()

            class _Pynput:
                def mouseDown(self_inner):
                    ctrl.press(Button.left)

                def mouseUp(self_inner):
                    ctrl.release(Button.left)

            return _Pynput(), "pynput"
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "No mouse backend available. Install 'pydirectinput' (Windows) "
                "or 'pynput'."
            ) from exc

    def press(self):
        if not self._down:
            self._backend.mouseDown()
            self._down = True

    def release(self):
        if self._down:
            self._backend.mouseUp()
            self._down = False

    def toggle(self):
        self.release() if self._down else self.press()

    @property
    def is_down(self) -> bool:
        return self._down


# --------------------------------------------------------------------------- #
# Engagement state machine: only act when the minigame is actually on screen.
# --------------------------------------------------------------------------- #
class Engagement:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.engaged = False
        self._hits = 0
        self._misses = 0

    def update(self, active: bool) -> bool:
        if active:
            self._hits += 1
            self._misses = 0
            if self._hits >= self.cfg.engage_frames:
                self.engaged = True
        else:
            self._misses += 1
            self._hits = 0
            if self._misses >= self.cfg.disengage_frames:
                self.engaged = False
        return self.engaged


def run(cfg: Config, debug: bool = False) -> None:
    import keyboard  # lazy: needs OS hooks, only required for live run

    from vision import ScreenGrabber, color_mask, find_band, find_marker_x

    grabber = ScreenGrabber(cfg.region)
    mouse = MouseButton()
    engagement = Engagement(cfg)

    state = {"armed": False, "quit": False}

    def toggle_armed():
        state["armed"] = not state["armed"]
        if not state["armed"]:
            mouse.release()
        print(f"[FishingPal] {'ARMED' if state['armed'] else 'DISARMED'}")

    def request_quit():
        state["quit"] = True

    keyboard.add_hotkey(cfg.arm_hotkey, toggle_armed)
    keyboard.add_hotkey(cfg.quit_hotkey, request_quit)

    print("FishingPal ready.  Input backend:", mouse.name)
    print(f"  {cfg.arm_hotkey.upper()} = arm/disarm    {cfg.quit_hotkey.upper()} = quit")
    print("  Auto-detect:", "ON" if cfg.auto_detect else "OFF (acts whenever armed)")
    print("Switch to Palworld, start fishing, and press the arm key.\n")

    frame_time = 1.0 / max(1, cfg.target_fps)
    last_log = 0.0

    try:
        while not state["quit"]:
            t0 = time.perf_counter()
            bgr = grabber.grab()

            green = color_mask(bgr, *cfg.green.as_tuples())
            fish = color_mask(bgr, *cfg.fish.as_tuples())
            band = find_band(green, cfg.min_band_pixels)
            fish_x = find_marker_x(fish, cfg.min_fish_pixels)

            minigame_active = band is not None and fish_x is not None
            engaged = engagement.update(minigame_active) if cfg.auto_detect else True

            action = None
            if state["armed"] and engaged and minigame_active:
                error = fish_x - band.center
                action = decide_action(error, cfg.deadzone_px, cfg.invert_control)
                if action == HOLD:
                    mouse.press()
                elif action == RELEASE:
                    mouse.release()
                else:
                    mouse.toggle()
            else:
                mouse.release()

            if debug and t0 - last_log > 0.2:
                last_log = t0
                bc = f"{band.center:6.1f}" if band else "  none"
                fx = f"{fish_x:6.1f}" if fish_x is not None else "  none"
                print(
                    f"armed={int(state['armed'])} engaged={int(engaged)} "
                    f"band={bc} fish={fx} act={action or '-':7} "
                    f"down={int(mouse.is_down)}",
                    end="\r",
                )

            dt = time.perf_counter() - t0
            if dt < frame_time:
                time.sleep(frame_time - dt)
    finally:
        mouse.release()
        keyboard.clear_all_hotkeys()
        print("\n[FishingPal] stopped.")


def _self_test() -> None:
    # Default orientation: fish right of center -> hold to chase it.
    assert decide_action(50, 6, invert=False) == HOLD
    assert decide_action(-50, 6, invert=False) == RELEASE
    assert decide_action(0, 6, invert=False) == HOVER
    assert decide_action(3, 6, invert=False) == HOVER  # inside deadzone
    # Inverted setups flip hold/release.
    assert decide_action(50, 6, invert=True) == RELEASE
    assert decide_action(-50, 6, invert=True) == HOLD

    eng = Engagement(Config(engage_frames=2, disengage_frames=3))
    assert eng.update(True) is False  # 1 hit, not yet
    assert eng.update(True) is True   # 2 hits -> engaged
    assert eng.update(False) is True  # debounced
    assert eng.update(False) is True
    assert eng.update(False) is False  # 3 misses -> disengaged
    print("autofish self-test OK  (control law + engagement debounce)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Palworld auto-fisher")
    parser.add_argument("--config", default=None, help="path to config.json")
    parser.add_argument("--debug", action="store_true", help="print live detection")
    parser.add_argument("--self-test", action="store_true", help="test logic and exit")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    cfg = Config.load(args.config) if args.config else Config.load()
    try:
        run(cfg, debug=args.debug)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())

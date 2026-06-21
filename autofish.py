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
from controller import HOLD, RELEASE, ControlParams, TrackingController


def control_params(cfg: Config) -> ControlParams:
    return ControlParams(
        kd=cfg.control_kd,
        lead=cfg.control_lead,
        hysteresis_px=cfg.hysteresis_px,
        pos_smooth=cfg.pos_smooth,
        vel_smooth=cfg.vel_smooth,
        max_jump_px=cfg.max_jump_px,
        invert=cfg.invert_control,
        adapt=cfg.adapt,
    )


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

    def force(self, engaged: bool = True) -> None:
        """Set the engaged state directly (after an auto-locate confirmation)."""
        self.engaged = engaged
        self._hits = self.cfg.engage_frames if engaged else 0
        self._misses = 0


def run(cfg: Config, debug: bool = False) -> None:
    import keyboard  # lazy: needs OS hooks, only required for live run

    from vision import Screen, color_mask, find_band, find_marker_x, locate_bar

    screen = Screen()
    mon = screen.monitor
    mouse = MouseButton()
    engagement = Engagement(cfg)
    controller = TrackingController(control_params(cfg))

    # Fixed calibrated region, or None to auto-locate the bar each catch.
    region = None if cfg.auto_locate else dict(cfg.region)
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
    print("  Mode:", "AUTO-LOCATE (finds the bar on screen)" if cfg.auto_locate
          else f"fixed region {cfg.region}")
    print("Switch to Palworld, start fishing, and press the arm key.\n")

    frame_time = 1.0 / max(1, cfg.target_fps)
    acquire_interval = 0.1
    last_log = last_acquire = 0.0
    dropout = 0
    prev_engaged = False

    try:
        while not state["quit"]:
            now = time.perf_counter()

            # Idle while disarmed (and forget any auto-located region).
            if not state["armed"]:
                mouse.release()
                controller.reset()
                dropout = 0
                prev_engaged = False
                if cfg.auto_locate:
                    region = None
                time.sleep(frame_time)
                continue

            # ACQUIRE: scan the full screen for the bar (auto-locate only).
            if region is None:
                mouse.release()
                if now - last_acquire >= acquire_interval:
                    last_acquire = now
                    loc = locate_bar(
                        screen.grab(mon), cfg.green.as_tuples(), cfg.fish.as_tuples(),
                        require_marker=cfg.require_marker, min_fish_pixels=cfg.min_fish_pixels)
                    if loc:
                        region = {"left": loc["left"] + mon["left"],
                                  "top": loc["top"] + mon["top"],
                                  "width": loc["width"], "height": loc["height"]}
                        engagement.force(True)
                        controller.reset()
                        dropout = 0
                        prev_engaged = True
                        print(f"[FishingPal] bar located {region} -> controlling")
                time.sleep(frame_time)
                continue

            # LOCK: capture the region and run the controller.
            bgr = screen.grab(region)
            green = color_mask(bgr, *cfg.green.as_tuples())
            fish = color_mask(bgr, *cfg.fish.as_tuples())
            band = find_band(green, cfg.min_band_pixels)
            fish_x = find_marker_x(fish, cfg.min_fish_pixels)

            minigame_active = band is not None and fish_x is not None
            engaged = engagement.update(minigame_active) if cfg.auto_detect else True

            if engaged and not prev_engaged and not cfg.auto_locate:
                print("[FishingPal] minigame detected -> controlling")
            elif prev_engaged and not engaged:
                print("[FishingPal] minigame ended -> "
                      + ("re-acquiring" if cfg.auto_locate else "released"))
            prev_engaged = engaged

            action = None
            if engaged:
                if minigame_active:
                    action = controller.update(fish_x, band.center, band.width, now)
                    dropout = 0
                elif dropout < cfg.dropout_grace:
                    dropout += 1
                    action = controller.last_action  # coast through a brief dropout
                mouse.press() if action == HOLD else mouse.release()
            else:
                mouse.release()
                controller.reset()
                dropout = 0
                if cfg.auto_locate:  # bar gone -> re-acquire on the next catch
                    region = None

            if debug and now - last_log > 0.15:
                last_log = now
                d = controller.debug
                bc = f"{band.center:6.1f}" if band else "  none"
                fx = f"{fish_x:6.1f}" if fish_x is not None else "  none"
                err = f"{fish_x - band.center:+6.1f}" if minigame_active else "    --"
                print(
                    f"arm={int(state['armed'])} eng={int(engaged)} "
                    f"band={bc} fish={fx} err={err} "
                    f"vf={d['vf']:+7.0f} vb={d['vb']:+7.0f} "
                    f"-> {action or 'idle':7} down={int(mouse.is_down)}"
                )

            dt = time.perf_counter() - now
            if dt < frame_time:
                time.sleep(frame_time - dt)
    finally:
        mouse.release()
        keyboard.clear_all_hotkeys()
        print("\n[FishingPal] stopped.")


def _self_test() -> None:
    # A persistent right-of-center fish (bar can't keep up) must end up holding.
    c = TrackingController(control_params(Config()))
    c.update(330, 250, 80, now=0.0)
    act, t, fx = RELEASE, 0.0, 330.0
    for _ in range(20):
        t += 0.02
        fx += 4  # fish drifting right, bar pinned at 250
        act = c.update(fx, 250, 80, now=t)
    assert act == HOLD, f"expected HOLD chasing a right-moving fish, got {act}"

    # Inverting flips the command for the same situation.
    ci = TrackingController(control_params(Config(invert_control=True)))
    ci.update(300, 250, 80, now=0.0)
    assert ci.update(360, 250, 80, now=0.05) == RELEASE

    eng = Engagement(Config(engage_frames=2, disengage_frames=3))
    assert eng.update(True) is False  # 1 hit, not yet
    assert eng.update(True) is True   # 2 hits -> engaged
    assert eng.update(False) is True  # debounced
    assert eng.update(False) is True
    assert eng.update(False) is False  # 3 misses -> disengaged
    print("autofish self-test OK  (predictive controller + engagement debounce)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Palworld auto-fisher")
    parser.add_argument("--config", default=None, help="path to config.json")
    parser.add_argument("--debug", action="store_true", help="print live detection")
    parser.add_argument("--auto-locate", action="store_true",
                        help="find the bar on screen automatically (ignore region)")
    parser.add_argument("--self-test", action="store_true", help="test logic and exit")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    cfg = Config.load(args.config) if args.config else Config.load()
    if args.auto_locate:
        cfg.auto_locate = True
    try:
        run(cfg, debug=args.debug)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())

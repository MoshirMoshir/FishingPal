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

import statistics
from collections import deque

from config import Config
from controller import HOLD, RELEASE, ControlParams, TrackingController
from overlay import POSITIONS as OVERLAY_POSITIONS


def band_trustworthy(width: float, median: float, ratio: float) -> bool:
    """False when the band width has ballooned vs the recent median (a leak)."""
    if ratio <= 1.0 or median <= 0:
        return True
    return median / ratio <= width <= median * ratio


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


def run(cfg: Config, debug: bool = False, overlay: bool = False,
        overlay_pos: str = "top-right") -> None:
    import keyboard  # lazy: needs OS hooks, only required for live run

    from vision import ScreenGrabber, detect
    from window import active_window_title, is_focused

    grabber = ScreenGrabber(cfg.region)
    mouse = MouseButton()
    engagement = Engagement(cfg)
    controller = TrackingController(control_params(cfg))

    ov = None
    if overlay:
        from overlay import Overlay

        ov = Overlay(debug=debug, pos=overlay_pos, start_xy=cfg.overlay_xy)
        if not ov.ok:
            print("[FishingPal] overlay couldn't start; continuing without it.")
            ov = None

    state = {"armed": False, "quit": False, "move": False}

    def toggle_armed():
        state["armed"] = not state["armed"]
        if not state["armed"]:
            mouse.release()
        print(f"[FishingPal] {'ARMED' if state['armed'] else 'DISARMED'}")

    def toggle_move():
        state["move"] = not state["move"]

    def request_quit():
        state["quit"] = True

    keyboard.add_hotkey(cfg.arm_hotkey, toggle_armed)
    keyboard.add_hotkey(cfg.quit_hotkey, request_quit)
    if ov is not None:
        keyboard.add_hotkey("f7", toggle_move)

    print("FishingPal ready.  Input backend:", mouse.name)
    print(f"  {cfg.arm_hotkey.upper()} = arm/disarm    {cfg.quit_hotkey.upper()} = quit"
          + ("    F7 = move overlay" if ov is not None else ""))
    print(f"  Region: {cfg.region}")
    print("Switch to Palworld, start fishing, and press the arm key.\n")

    frame_time = 1.0 / max(1, cfg.target_fps)
    last_log = last_ov = 0.0
    dropout = 0
    prev_engaged = False
    prev_focused = True
    move_applied = False
    widths = deque(maxlen=20)  # recent band widths, for the stability gate

    try:
        while not state["quit"]:
            now = time.perf_counter()
            bgr = grabber.grab()

            band, fish_x, _, _ = detect(
                bgr, cfg.green.as_tuples(), cfg.fish.as_tuples(),
                cfg.min_band_pixels, cfg.min_fish_pixels, cfg.track_in_bar,
                require_icon=cfg.require_icon)

            minigame_active = band is not None and fish_x is not None
            engaged = engagement.update(minigame_active) if cfg.auto_detect else True

            if engaged and not prev_engaged:
                print("[FishingPal] minigame detected -> "
                      + ("controlling" if state["armed"] else "press F6 to arm"))
            elif prev_engaged and not engaged:
                print("[FishingPal] minigame ended -> released")
            prev_engaged = engaged

            stable = True
            if minigame_active:
                median_w = statistics.median(widths) if widths else band.width
                stable = band_trustworthy(band.width, median_w, cfg.band_stability_ratio)
                widths.append(band.width)

            # Pause input when the game isn't the focused window (tabbed away).
            focused = is_focused(cfg.focus_title)
            if state["armed"] and focused != prev_focused:
                print("[FishingPal] " + ("resumed (game focused)" if focused
                                         else "paused (window not focused)"))
            prev_focused = focused

            action = None
            if state["armed"] and engaged and focused:
                if minigame_active and stable:
                    action = controller.update(fish_x, band.center, band.width, now)
                    dropout = 0
                elif dropout < cfg.dropout_grace:
                    # brief dropout or an untrustworthy (leak) frame -> coast
                    dropout += 1
                    action = controller.last_action
                mouse.press() if action == HOLD else mouse.release()
            else:
                mouse.release()
                controller.reset()
                dropout = 0
                widths.clear()

            if debug and now - last_log > 0.15:
                last_log = now
                d = controller.debug
                bc = f"{band.center:6.1f}" if band else "  none"
                fx = f"{fish_x:6.1f}" if fish_x is not None else "  none"
                err = f"{fish_x - band.center:+6.1f}" if minigame_active else "    --"
                line = (f"arm={int(state['armed'])} eng={int(engaged)} foc={int(focused)} "
                        f"band={bc} fish={fx} err={err} "
                        f"vf={d['vf']:+7.0f} vb={d['vb']:+7.0f} "
                        f"-> {action or 'idle':7} down={int(mouse.is_down)}")
                print(line)
                if cfg.focus_title == "":  # help discover the game's window title
                    print(f"   foreground window = {active_window_title()!r}")
                if ov is not None:
                    ov.log_line(line)

            # Overlay: apply F7 move-mode transitions and refresh (main thread).
            if ov is not None:
                if state["move"] != move_applied:
                    move_applied = state["move"]
                    ov.set_move_mode(state["move"])
                    if state["move"]:
                        print("[FishingPal] overlay MOVE mode -> drag it, F7 to lock")
                    else:
                        xy = ov.xy()
                        if xy:
                            cfg.overlay_xy = xy
                            cfg.save()
                            print(f"[FishingPal] overlay locked at {xy}")
                refresh = 0.02 if state["move"] else 0.06
                if now - last_ov > refresh:
                    last_ov = now
                    ov.set_armed(state["armed"])
                    if not state["armed"]:
                        ov.set_status("idle")
                    elif not focused:
                        ov.set_status("paused (tab away)")
                    elif engaged and minigame_active:
                        ov.set_status("FISHING")
                    elif engaged:
                        ov.set_status("fishing (no marker)")
                    else:
                        ov.set_status("armed - waiting")
                    ov.update()

            dt = time.perf_counter() - now
            if dt < frame_time:
                time.sleep(frame_time - dt)
    finally:
        mouse.release()
        keyboard.clear_all_hotkeys()
        if ov is not None:
            ov.close()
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

    # Stability gate: a ballooned band width is rejected; normal jitter passes.
    assert band_trustworthy(100, 100, 1.6) is True
    assert band_trustworthy(130, 100, 1.6) is True   # within tolerance
    assert band_trustworthy(180, 100, 1.6) is False  # leak: 1.8x median
    assert band_trustworthy(180, 100, 1.0) is True   # disabled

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
    parser.add_argument("--overlay", action="store_true",
                        help="show an on-screen status overlay")
    parser.add_argument("--overlay-pos", default="top-right", choices=OVERLAY_POSITIONS,
                        help="overlay corner/edge (default top-right); or drag it with F7")
    parser.add_argument("--focus-window", metavar="TITLE", default=None,
                        help="only act while a window with this title is focused "
                             "(default 'Palworld')")
    parser.add_argument("--no-focus-check", action="store_true",
                        help="act regardless of which window is focused")
    parser.add_argument("--self-test", action="store_true", help="test logic and exit")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    cfg = Config.load(args.config) if args.config else Config.load()
    if args.no_focus_check:
        cfg.focus_title = ""
    elif args.focus_window is not None:
        cfg.focus_title = args.focus_window
    try:
        run(cfg, debug=args.debug, overlay=args.overlay, overlay_pos=args.overlay_pos)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())

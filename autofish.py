"""FishingPal — auto-fisher for Palworld.

Watches a region of the screen for the fishing minigame's green "safe zone" and
the fish/line marker, then holds or releases the left mouse button to keep the
zone aligned with the fish until it's caught.

Controls (default):
    F6  arm / disarm the bot
    F8  quit
    F5  set the focused window as the target (the bot only acts on that window)
    F7  setup mode: drag the overlay and move/resize the capture box, F7 to lock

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

# Frame rate to poll at while waiting/idle (vs cfg.target_fps while fishing). Most
# armed time is waiting, so a slower idle poll cuts CPU with no real downside.
IDLE_FPS = 10


def band_trustworthy(width: float, median: float, ratio: float) -> bool:
    """False when the band width has ballooned vs the recent median (a leak)."""
    if ratio <= 1.0 or median <= 0:
        return True
    return median / ratio <= width <= median * ratio


class WidthGate:
    """Leak check on the green band's width across frames.

    Only trusted widths feed the median, so a lasting leak can't become the new
    normal. If every frame is rejected for `relearn` frames in a row, the width
    really changed (or the baseline was a leak): forget it and re-learn.
    """

    def __init__(self, ratio: float, history: int = 20, relearn: int = 40):
        self.ratio = ratio
        self.relearn = relearn
        self.widths = deque(maxlen=history)
        self._rejects = 0

    def reset(self) -> None:
        self.widths.clear()
        self._rejects = 0

    def check(self, width: float) -> bool:
        median = statistics.median(self.widths) if self.widths else width
        if band_trustworthy(width, median, self.ratio):
            self.widths.append(width)
            self._rejects = 0
            return True
        self._rejects += 1
        if self._rejects >= self.relearn:
            self.reset()
        return False


def control_params(cfg: Config) -> ControlParams:
    return ControlParams(
        kd=cfg.control_kd,
        lead=cfg.control_lead,
        hysteresis_px=cfg.hysteresis_px,
        pos_smooth=cfg.pos_smooth,
        vel_smooth=cfg.vel_smooth,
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


def _short_title(s, n=12):
    """Trim a window title for the compact overlay log line."""
    s = s if s else "—"
    return (s[: n - 1] + "…") if len(s) > n else s


def build_preview(bgr, green_mask, fish_mask, band, line_x, size=(240, 96)):
    """Encode 'what detection sees' as a base64 PNG for the --live overlay pane.

    Dim grayscale capture for context, GREEN where the zone color matched, WHITE
    where the marker color matched, plus the detected band box and tracked line.
    Reading it: bar visible but no white line -> the line color needs calibrating;
    the scene itself looks wrong/empty -> the capture region or DPI is off.
    """
    import base64

    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    vis = cv2.cvtColor((gray * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    vis[green_mask > 0] = (60, 200, 60)
    vis[fish_mask > 0] = (255, 255, 255)
    if band is not None:
        cv2.rectangle(vis, (band.left, 0), (band.right, h - 1), (0, 255, 0), 1)
    if line_x is not None:
        x = int(line_x)
        cv2.line(vis, (x, 0), (x, h - 1), (0, 0, 255), 1)
    # Letterbox into a fixed canvas so the overlay never changes size.
    cw, ch = size
    s = min(cw / w, ch / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    small = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((ch, cw, 3), np.uint8)
    ox, oy = (cw - nw) // 2, (ch - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    ok, buf = cv2.imencode(".png", canvas)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def run(cfg: Config, debug: bool = False, overlay: bool = False,
        overlay_pos: str = "top-right", live: bool = False,
        config_path: Optional[str] = None, focus_title: Optional[str] = None) -> None:
    import keyboard  # lazy: needs OS hooks, only required for live run

    import cv2  # the optional downscale + the --live preview

    from vision import MinigameTracker, Screen
    from window import (active_window_title, foreground_rect, is_focused,
                        set_dpi_aware)

    set_dpi_aware()  # put window rects, capture, and overlay in one pixel space

    mouse = MouseButton()
    engagement = Engagement(cfg)
    controller = TrackingController(control_params(cfg))
    green_t, fish_t = cfg.green.as_tuples(), cfg.fish.as_tuples()
    scale = cfg.capture_scale
    # Detection geometry is all fractions of the captured frame, so it needs no
    # pixel-threshold scaling — it just works at any resolution / capture_scale.
    tracker = MinigameTracker(green_t, fish_t)
    screen = Screen()

    ov = None
    if overlay:
        from overlay import Overlay

        ov = Overlay(debug=debug or live, pos=overlay_pos, start_xy=cfg.overlay_xy,
                     live=live)
        if not ov.ok:
            print("[FishingPal] overlay couldn't start; continuing without it.")
            ov = None

    # A --focus-window override lives only in this run; it isn't saved by F7.
    state = {"armed": False, "quit": False, "move": False,
             "focus": (cfg.focus_title if focus_title is None else focus_title) or None}

    def capture_region():
        """The slice of the focused window to capture (absolute screen coords)."""
        rect = foreground_rect()
        if rect:
            rl, rt, rw, rh = rect
            cf = cfg.capture_frac
            return {"left": int(rl + cf["x"] * rw), "top": int(rt + cf["y"] * rh),
                    "width": max(2, int(cf["w"] * rw)), "height": max(2, int(cf["h"] * rh))}
        return dict(cfg.region)  # fallback when the window rect can't be read

    def toggle_armed():
        state["armed"] = not state["armed"]
        if state["armed"]:
            if state["focus"] is None:  # remember the window we armed from
                title = active_window_title()
                if title:
                    state["focus"] = title
                    print(f"[FishingPal] focus window set to {title!r}  (F5 to change)")
                else:  # a blank title would match every window
                    print("[FishingPal] couldn't read this window's title; "
                          "press F5 in Palworld to set it")
        else:
            mouse.release()
        print(f"[FishingPal] {'ARMED' if state['armed'] else 'DISARMED'}")

    def set_focus():
        title = active_window_title()
        if title:
            state["focus"] = title
            print(f"[FishingPal] focus window set to {title!r}")

    def toggle_move():
        # The box is saved as fractions of the window in front, so only start
        # while that is the game (locking is always allowed).
        if not state["move"] and not (state["focus"] and is_focused(state["focus"])):
            print("[FishingPal] F7 needs the game in front: focus Palworld "
                  "(F5 there if it isn't set), then press F7")
            return
        state["move"] = not state["move"]

    def request_quit():
        state["quit"] = True

    keyboard.add_hotkey(cfg.arm_hotkey, toggle_armed)
    keyboard.add_hotkey(cfg.quit_hotkey, request_quit)
    keyboard.add_hotkey("f5", set_focus)
    if ov is not None:
        keyboard.add_hotkey("f7", toggle_move)

    print("FishingPal ready.  Input backend:", mouse.name)
    print(f"  {cfg.arm_hotkey.upper()} = arm/disarm   {cfg.quit_hotkey.upper()} = quit   "
          f"F5 = set focus window" + ("   F7 = move/resize" if ov is not None else ""))
    print(f"  Capture: {cfg.capture_frac} of the focused window"
          + (f"  (downscaled x{scale})" if scale < 1 else ""))
    print("Switch to Palworld, start a catch, and press the arm key.\n")

    # Run at the full rate only while actually fishing (or dragging the F7 box);
    # poll slowly the rest of the time. Most armed time is spent *waiting* between
    # catches, so this roughly halves CPU without hurting control or detection
    # latency (the minigame is on screen for seconds; a ~0.1s catch is plenty).
    fast_dt = 1.0 / max(1, cfg.target_fps)
    idle_dt = 1.0 / max(1, min(cfg.target_fps, IDLE_FPS))
    last_log = last_ov = last_prev = 0.0
    dropout = 0
    prev_engaged = prev_focused = False
    move_applied = False
    move_rect = None  # game-window rect captured when F7 move mode began
    width_gate = WidthGate(cfg.band_stability_ratio)  # band-width leak check

    try:
        while not state["quit"]:
            now = time.perf_counter()
            band = fish_x = action = None
            gmask = fmask = frame = None  # kept for the --live preview
            minigame_active = False
            # Computed always (overlay). Armed with no focus window -> stay paused
            # rather than act on whatever window is in front.
            focused = (is_focused(state["focus"]) if state["focus"]
                       else not state["armed"])

            if state["armed"]:
                if focused != prev_focused:
                    print(f"[FishingPal] {'RESUMED' if focused else 'PAUSED'} "
                          f"(foreground: {active_window_title()!r})")
                if focused:
                    bgr = screen.grab(capture_region())
                    if scale < 1.0:
                        bgr = cv2.resize(bgr, None, fx=scale, fy=scale,
                                         interpolation=cv2.INTER_AREA)
                    band, fish_x, gmask, fmask = tracker.update(bgr)
                    frame = bgr
                    minigame_active = fish_x is not None

                    engaged = engagement.update(minigame_active) if cfg.auto_detect else True
                    if engaged and not prev_engaged:
                        print("[FishingPal] minigame detected -> controlling")
                    elif prev_engaged and not engaged:
                        print("[FishingPal] minigame ended")
                    prev_engaged = engaged

                    stable = width_gate.check(band.width) if minigame_active else True

                    if engaged:
                        if minigame_active and stable:
                            action = controller.update(fish_x, band.center, band.width, now)
                            dropout = 0
                        elif dropout < cfg.dropout_grace:
                            dropout += 1  # brief dropout / leak frame -> coast
                            action = controller.last_action
                        mouse.press() if action == HOLD else mouse.release()
                    else:
                        mouse.release()
                        controller.reset()
                        dropout = 0
                        width_gate.reset()
                else:  # tabbed away
                    mouse.release()
                    controller.reset()
                    tracker.reset()
                    dropout = 0
                    width_gate.reset()
            else:
                mouse.release()
                controller.reset()
                tracker.reset()
                dropout = 0
                width_gate.reset()
                prev_engaged = False
            prev_focused = focused

            dots = "." * (int(now * 2) % 3 + 1)  # cheap looping . / .. / ...
            status = ("Press F5 to set window" if state["focus"] is None
                      else "idle" if not state["armed"]
                      else "paused" if not focused
                      else "FISHING" + dots if minigame_active
                      else "waiting for minigame")
            if (debug or live) and now - last_log > 0.2:
                last_log = now
                win_t = active_window_title()
                focus_t = state["focus"]
                di = tracker.debug_info or {}          # why detection matched / not
                det = di.get("reason", "-")
                wg, fr = di.get("widest_green"), di.get("frame")
                shape = f" green={di.get('green_blobs','-')} wmax={wg[0]}x{wg[1]}/{fr[0]}x{fr[1]}" \
                    if wg and fr else ""
                if debug:
                    print(f"arm={int(state['armed'])} bar={int(band is not None)} "
                          f"line={int(minigame_active)} focus={int(focused)} "
                          f"status={status} det={det}{shape} "
                          f"win={win_t!r} focus_win={focus_t!r}")
                if ov is not None:
                    ov.log_line(f"a{int(state['armed'])} b{int(band is not None)} "
                                f"l{int(minigame_active)} f{int(focused)} "
                                f"{status[:7]:7} det={det} win={_short_title(win_t)}")

            if ov is not None:
                if state["move"] != move_applied:
                    move_applied = state["move"]
                    ov.set_move_mode(state["move"])
                    if state["move"]:
                        # Seed the capture box from the current fraction × window.
                        move_rect = foreground_rect()
                        if move_rect:
                            rl, rt, rw, rh = move_rect
                            cf = cfg.capture_frac
                            ov.show_capture_box(rl + cf["x"] * rw, rt + cf["y"] * rh,
                                                cf["w"] * rw, cf["h"] * rh)
                        else:
                            r = cfg.region
                            ov.show_capture_box(r["left"], r["top"], r["width"], r["height"])
                        print("[FishingPal] MOVE mode -> drag the status box AND the "
                              "capture area; F7 to lock")
                    else:
                        box = ov.capture_box_rect()
                        ov.hide_capture_box()
                        xy = ov.xy()
                        if xy:
                            cfg.overlay_xy = xy
                        if box and move_rect:
                            rl, rt, rw, rh = move_rect
                            bl, bt, bw, bh = box
                            clamp = lambda v: max(0.0, min(1.0, v))
                            cfg.capture_frac = {
                                "x": round(clamp((bl - rl) / rw), 4),
                                "y": round(clamp((bt - rt) / rh), 4),
                                "w": round(max(0.02, min(1.0, bw / rw)), 4),
                                "h": round(max(0.02, min(1.0, bh / rh)), 4)}
                            print(f"[FishingPal] capture area set to "
                                  f"{cfg.capture_frac} of the window")
                        move_rect = None
                        cfg.persist(config_path, local=True)
                        if xy:
                            print(f"[FishingPal] overlay locked at {xy}")
                refresh = 0.02 if state["move"] else 0.06
                if now - last_ov > refresh:
                    last_ov = now
                    # Hide when tabbed away, but keep the "Press F5" hint visible.
                    ov.set_visible(state["move"] or focused or state["focus"] is None)
                    ov.set_armed(state["armed"])
                    ov.set_status(status)
                    if live and frame is not None and now - last_prev > 0.12:
                        last_prev = now
                        ov.set_preview(build_preview(frame, gmask, fmask, band, fish_x))
                    ov.update()

            # Full rate while a catch is engaged (control, incl. brief coasts) or
            # while dragging the F7 capture box (smooth); slow idle poll otherwise.
            active = (state["armed"] and focused
                      and (minigame_active or prev_engaged)) or state["move"]
            period = fast_dt if active else idle_dt
            dt = time.perf_counter() - now
            if dt < period:
                time.sleep(period - dt)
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

    # After a hitch the fish can reappear far away (> half the bar width); the
    # controller must follow it, not stay locked on the old position.
    cj = TrackingController(control_params(Config()))
    cj.update(250, 250, 80, now=0.0)
    for i in range(1, 30):
        cj.update(330, 250, 80, now=0.15 + i * 0.016)
    assert cj._fish > 320, f"controller stuck on a stale fish position: {cj._fish}"

    # Inverting flips the command for the same situation.
    ci = TrackingController(control_params(Config(invert_control=True)))
    ci.update(300, 250, 80, now=0.0)
    assert ci.update(360, 250, 80, now=0.05) == RELEASE

    # Inverted, inside the hysteresis band: keep the last action, don't flicker.
    cb = TrackingController(ControlParams(invert=True, adapt=False, kd=0, lead=0,
                                          pos_smooth=1, vel_smooth=1))
    cb.update(250, 250, 80, now=0.0)
    band_acts = {cb.update(251, 250, 80, now=i * 0.016) for i in range(1, 9)}
    assert len(band_acts) == 1, f"inverted control flickers in the dead band: {band_acts}"

    # Stability gate: a ballooned band width is rejected; normal jitter passes.
    assert band_trustworthy(100, 100, 1.6) is True
    assert band_trustworthy(130, 100, 1.6) is True   # within tolerance
    assert band_trustworthy(180, 100, 1.6) is False  # leak: 1.8x median
    assert band_trustworthy(180, 100, 1.0) is True   # disabled

    # A lasting leak must not become the trusted width (rejected widths don't
    # feed the median), the real width is accepted again at once, and a width
    # that stays rejected for `relearn` frames is re-learned.
    gate = WidthGate(1.6, relearn=40)
    assert all(gate.check(100) for _ in range(20))
    assert not any(gate.check(200) for _ in range(30)), "lasting leak became trusted"
    assert gate.check(100), "real width rejected after a leak"
    first_ok = next(i for i in range(1, 60) if gate.check(200))
    assert first_ok == 41, f"changed width should be re-learned after 40 rejects: {first_ok}"

    # Config: every field survives a save/load round trip; partial dicts merge.
    tuned = Config(target_fps=90, invert_control=True, overlay_xy=[5, 6])
    assert Config.from_dict(tuned.to_dict()) == tuned, "config round trip lost a field"
    part = Config.from_dict({"capture_frac": {"x": 0.5}, "target_fps": "75"})
    assert part.capture_frac["w"] == Config().capture_frac["w"] and part.target_fps == 75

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
    parser.add_argument("--live", action="store_true",
                        help="show a live detection view (masks) in the overlay")
    parser.add_argument("--nogui", action="store_true",
                        help="disable the on-screen status overlay (on by default)")
    parser.add_argument("--overlay-pos", default="top-right", choices=OVERLAY_POSITIONS,
                        help="overlay corner/edge (default top-right); or drag it with F7")
    parser.add_argument("--focus-window", metavar="TITLE", default=None,
                        help="only act while a window whose title contains TITLE is "
                             "focused (e.g. 'Pal'); default: the window you arm from")
    parser.add_argument("--self-test", action="store_true", help="test logic and exit")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return

    cfg = Config.load(args.config) if args.config else Config.load()
    try:
        run(cfg, debug=args.debug, overlay=not args.nogui,
            overlay_pos=args.overlay_pos, live=args.live,
            config_path=args.config, focus_title=args.focus_window)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())

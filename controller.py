"""Predictive tracking controller for the fishing bar.

The actuator is binary: holding left-mouse drives the green bar one way, releasing
lets it drift back the other way, and the bar carries momentum. The fish marker
moves on its own and can be faster than the bar. A naive "hold if the fish is to
the right" controller therefore overshoots and lags, letting the fish escape.

`TrackingController` instead estimates the velocity of both the fish and the bar
each frame, predicts a short time ahead, and leads the fish by its own velocity.
It also self-calibrates: it measures the bar's and fish's speeds online and
stretches the look-ahead when the fish is outrunning the bar.

Everything here is pure Python so it can be closed-loop simulated headless. Run
`python controller.py` for a sim that compares it against bang-bang.
"""
from __future__ import annotations

from dataclasses import dataclass

HOLD = "hold"
RELEASE = "release"


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass
class ControlParams:
    # Look-ahead horizons, in seconds.
    kd: float = 0.14          # how far ahead to predict the BAR (damps overshoot)
    lead: float = 0.09        # how far to lead the FISH by its velocity
    # Switching band, in pixels, to limit hold/release chatter.
    hysteresis_px: float = 3.0
    # Exponential smoothing factors (0..1, higher = more responsive / less smooth).
    pos_smooth: float = 0.6
    vel_smooth: float = 0.35
    # Reject single-frame position jumps larger than this (px). 0 = auto from width.
    max_jump_px: float = 0.0
    # Flip if holding drives the bar the opposite way to what's assumed.
    invert: bool = False
    # Self-calibrate look-ahead to the measured bar/fish speeds.
    adapt: bool = True
    adapt_max: float = 4.0    # cap on how much adaptation can stretch `lead`


class TrackingController:
    def __init__(self, params: ControlParams | None = None):
        self.p = params or ControlParams()
        self.reset()

    def reset(self) -> None:
        self._fish = None       # smoothed fish position
        self._bar = None        # smoothed bar center
        self._vf = 0.0          # fish velocity (px/s)
        self._vb = 0.0          # bar velocity (px/s)
        self._t = None          # last timestamp
        self._action = RELEASE
        self._fish_speed = 0.0  # online |vf| estimate
        self._bar_speed = 0.0   # online |vb| estimate

    @property
    def last_action(self) -> str:
        return self._action

    @property
    def debug(self) -> dict:
        return {
            "vf": self._vf, "vb": self._vb,
            "fish_speed": self._fish_speed, "bar_speed": self._bar_speed,
        }

    def update(self, fish_x: float, bar_center: float, bar_width: float, now: float) -> str:
        """Return HOLD or RELEASE for the current frame."""
        p = self.p

        if self._t is None:  # first sample: seed filters, don't act yet
            self._fish, self._bar, self._t = float(fish_x), float(bar_center), now
            return self._action
        dt = now - self._t
        if dt <= 0:
            return self._action
        self._t = now

        # Reject teleport-level jumps in the fish reading (detection noise).
        max_jump = p.max_jump_px if p.max_jump_px > 0 else 0.6 * max(bar_width, 1.0)
        if abs(fish_x - self._fish) > max_jump:
            fish_x = self._fish

        # Smooth positions, then derive smoothed velocities.
        prev_fish, prev_bar = self._fish, self._bar
        self._fish = p.pos_smooth * fish_x + (1 - p.pos_smooth) * self._fish
        self._bar = p.pos_smooth * bar_center + (1 - p.pos_smooth) * self._bar
        vf_raw = (self._fish - prev_fish) / dt
        vb_raw = (self._bar - prev_bar) / dt
        self._vf += p.vel_smooth * (vf_raw - self._vf)
        self._vb += p.vel_smooth * (vb_raw - self._vb)

        # Online speed estimates (self-calibration).
        self._fish_speed += 0.05 * (abs(self._vf) - self._fish_speed)
        self._bar_speed += 0.05 * (abs(self._vb) - self._bar_speed)

        # When the fish outruns the bar, lead it more so we start chasing sooner.
        lead = p.lead
        if p.adapt and self._bar_speed > 1.0:
            ratio = self._fish_speed / self._bar_speed
            lead = _clamp(p.lead * ratio, p.lead, p.lead * p.adapt_max)

        # Predicted gap: lead the fish, look ahead on the bar to damp overshoot.
        target = self._fish + lead * self._vf
        bar_pred = self._bar + p.kd * self._vb
        err = target - bar_pred

        desired = self._action  # keep last inside the hysteresis band (hover)
        if err > p.hysteresis_px:
            desired = HOLD
        elif err < -p.hysteresis_px:
            desired = RELEASE
        if p.invert:
            desired = RELEASE if desired == HOLD else HOLD
        self._action = desired
        return desired


# --------------------------------------------------------------------------- #
# Closed-loop simulation: validate tracking against a momentum bar + fast fish.
# --------------------------------------------------------------------------- #
def _simulate(controller, *, seed=0, T=8.0, dt=1 / 120, control_hz=None,
              bar_max=220.0, bar_accel=2000.0, fish_max=320.0, half=40.0):
    import random

    rng = random.Random(seed)
    bar_x, bar_v, fish_x, fish_v = 250.0, 0.0, 250.0, 0.0
    t, next_change = 0.0, 0.0
    err_sum, frames, escapes = 0.0, 0, 0
    action = RELEASE
    ctrl_period = (1.0 / control_hz) if control_hz else 0.0
    next_ctrl = 0.0

    while t < T:
        if t >= next_change:  # fish picks a new (possibly bar-beating) velocity
            fish_v = rng.uniform(-fish_max, fish_max)
            next_change = t + rng.uniform(0.15, 0.7)
        fish_x = _clamp(fish_x + fish_v * dt, 0.0, 500.0)

        # The controller only runs at `control_hz` (the fishing frame rate); its
        # action is held between updates, like the real binary mouse actuator.
        if control_hz is None or t >= next_ctrl:
            action = controller.update(fish_x, bar_x, half * 2, now=t)
            next_ctrl = t + ctrl_period

        direction = 1.0 if action == HOLD else -1.0
        bar_v = _clamp(bar_v + direction * bar_accel * dt, -bar_max, bar_max)
        bar_x = _clamp(bar_x + bar_v * dt, 0.0, 500.0)

        if t > 1.0:  # measure after warm-up
            e = abs(fish_x - bar_x)
            err_sum += e
            frames += 1
            escapes += e > half
        t += dt
    return err_sum / frames, escapes / frames


class _BangBang:
    """The old controller, for comparison."""

    def __init__(self):
        self.last_action = RELEASE

    def update(self, fish_x, bar_center, bar_width, now):
        self.last_action = HOLD if fish_x > bar_center else RELEASE
        return self.last_action


def _self_test() -> None:
    seeds = range(8)
    pd = [_simulate(TrackingController(), seed=s) for s in seeds]
    bb = [_simulate(_BangBang(), seed=s) for s in seeds]
    pd_err = sum(e for e, _ in pd) / len(pd)
    bb_err = sum(e for e, _ in bb) / len(bb)
    pd_esc = sum(x for _, x in pd) / len(pd)
    bb_esc = sum(x for _, x in bb) / len(bb)

    print(f"predictive : mean err {pd_err:5.1f}px   escape {pd_esc*100:4.1f}% of frames")
    print(f"bang-bang  : mean err {bb_err:5.1f}px   escape {bb_esc*100:4.1f}% of frames")
    assert pd_err < bb_err, "predictive controller should track tighter than bang-bang"
    assert pd_esc <= bb_esc, "predictive controller should escape no more than bang-bang"
    assert pd_err < 40, f"mean tracking error too high: {pd_err:.1f}px"

    # Tracking tightness scales with the rate the controller runs at: a higher
    # rate = shorter hold/release pulses, so the momentum bar overshoots less and
    # the marker stays nearer the center. This is why the fishing loop runs at a
    # high target_fps (idle polling stays slow for CPU).
    n = len(seeds)
    err20 = sum(_simulate(TrackingController(), seed=s, dt=1/480, control_hz=20)[0]
                for s in seeds) / n
    err60 = sum(_simulate(TrackingController(), seed=s, dt=1/480, control_hz=60)[0]
                for s in seeds) / n
    print(f"control rate: @20Hz err {err20:4.1f}px   @60Hz err {err60:4.1f}px (tighter)")
    assert err60 < err20, "a higher control rate should track tighter"
    print("controller self-test OK")


if __name__ == "__main__":
    _self_test()

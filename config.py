"""Configuration for the FishingPal auto-fisher.

Settings live in two files so calibration can be shared while the rest stays
local:

* ``calibration.json`` — the trained, resolution-independent detection data
  (colors + tracking flags). Committed to the repo so users inherit it and
  usually don't need to recalibrate.
* ``config.json`` — everything else (the screen ``region``, control tuning,
  hotkeys). Per-machine, so it's gitignored.

``Config.load`` layers code defaults < calibration.json < config.json.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import List

_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(_DIR, "config.json")
CALIB_PATH = os.path.join(_DIR, "calibration.json")

# Fields stored in the shared, committed calibration.json (the rest go to
# config.json). These are resolution-independent, so they travel between users.
CALIB_FIELDS = ("green", "fish", "track_in_bar", "require_marker")


@dataclass
class ColorRange:
    """Inclusive HSV range, OpenCV convention (H 0-179, S/V 0-255)."""

    lower: List[int]
    upper: List[int]

    def as_tuples(self):
        return tuple(self.lower), tuple(self.upper)


@dataclass
class Config:
    # Screen rectangle to capture, in pixels on the primary monitor.
    # Should tightly bracket the horizontal fishing bar.
    region: dict = field(
        default_factory=lambda: {"left": 600, "top": 80, "width": 760, "height": 120}
    )

    # Color of the green "safe zone" you control with the mouse button.
    # Default centered on the Palworld bar color #74faa1 (HSV ~70,137,250),
    # widened in S/V to tolerate lighting/scene changes.
    green: ColorRange = field(
        default_factory=lambda: ColorRange([56, 52, 115], [84, 255, 255])
    )
    # Color of the fish / line marker you must keep inside the green zone.
    # Default centered on the marker color #fdf289 (HSV ~27,117,253).
    fish: ColorRange = field(
        default_factory=lambda: ColorRange([13, 45, 118], [41, 255, 255])
    )

    # --- Control tuning (predictive tracking controller) ----------------
    # Look-ahead horizons in seconds: how far ahead to predict the bar (damps
    # overshoot) and how far to lead the moving fish by its own velocity.
    control_kd: float = 0.14
    control_lead: float = 0.09
    # Hold/release switching band in pixels (limits chatter).
    hysteresis_px: float = 3.0
    # Position / velocity smoothing (0..1, higher = more responsive, less smooth).
    pos_smooth: float = 0.6
    vel_smooth: float = 0.35
    # Reject single-frame fish jumps larger than this (px). 0 = auto from width.
    max_jump_px: float = 0.0
    # Self-calibrate the look-ahead to the measured bar/fish speeds while fishing.
    adapt: bool = True
    # Keep applying the last action through this many dropped-detection frames.
    dropout_grace: int = 6
    # Reject a frame whose green band suddenly balloons past this ratio of the
    # recent median width (a background-leak signature). <= 1.0 disables.
    band_stability_ratio: float = 1.6
    # Track the marker LINE inside the bar (restrict the search to the bar's
    # rows) rather than the fish icon hovering above it. Set False to track the
    # largest yellow blob anywhere in the region instead.
    track_in_bar: bool = True
    # The green bar must be at least this fraction of the captured region's height
    # — only to drop 1-2px specks. Kept very low because the bar is thin and the
    # capture is already a tight slice (vertical health bars are rejected by aspect
    # instead). Lower further if the real bar is missed; raise if specks sneak in.
    min_bar_h_frac: float = 0.015
    # Capture area as a fraction of the focused game window (x, y, w, h in 0..1).
    # Default: centre third horizontally; vertically the 2nd quarter from the top
    # (window split into 4 rows, the bar sits in the upper-middle). Adjust with F7.
    capture_frac: dict = field(default_factory=lambda: {
        "x": 0.33, "y": 0.25, "w": 0.34, "h": 0.25})
    # Downscale the captured area before detection (1.0 = native). 0.5 quarters
    # the pixel work; the bar/line are still found fine. Lower if CPU is high.
    capture_scale: float = 0.5
    # Minimum matching pixels for a detection to count (filters noise).
    min_band_pixels: int = 150
    min_fish_pixels: int = 12
    # Loop rate cap (the controller is time-based, so this trades CPU for
    # reaction granularity, not stability). 30 tracks well at well under 1% CPU
    # with capture_scale=0.5; drop to ~20 for even less, raise if tracking feels
    # coarse.
    target_fps: int = 30
    # If the bot pushes the bar the WRONG way, flip this.
    invert_control: bool = False

    # --- Engagement -----------------------------------------------------
    # When True the bot only sends clicks while a green bar is on screen.
    auto_detect: bool = True
    # Frames of agreement before engaging / disengaging (debounce).
    engage_frames: int = 2
    disengage_frames: int = 6

    # When sampling/learning colors, require the fish marker near a green band to
    # accept it as the fishing bar (rejects other green HUD).
    require_marker: bool = True

    # Only act while a window whose title contains this is focused (so the bot
    # pauses when you tab away). Empty string (default) disables the check —
    # enable it with --focus-window once you've confirmed the title in --debug.
    focus_title: str = ""

    # --- Hotkeys --------------------------------------------------------
    arm_hotkey: str = "f6"
    quit_hotkey: str = "f8"
    # Remembered overlay position [x, y] after dragging (F7). None = use keyword.
    overlay_xy: list = None

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        defaults = cls()
        green = data.get("green", asdict(defaults.green))
        fish = data.get("fish", asdict(defaults.fish))
        return cls(
            region={**defaults.region, **data.get("region", {})},
            green=ColorRange(list(green["lower"]), list(green["upper"])),
            fish=ColorRange(list(fish["lower"]), list(fish["upper"])),
            control_kd=float(data.get("control_kd", defaults.control_kd)),
            control_lead=float(data.get("control_lead", defaults.control_lead)),
            hysteresis_px=float(data.get("hysteresis_px", defaults.hysteresis_px)),
            pos_smooth=float(data.get("pos_smooth", defaults.pos_smooth)),
            vel_smooth=float(data.get("vel_smooth", defaults.vel_smooth)),
            max_jump_px=float(data.get("max_jump_px", defaults.max_jump_px)),
            adapt=bool(data.get("adapt", defaults.adapt)),
            dropout_grace=int(data.get("dropout_grace", defaults.dropout_grace)),
            band_stability_ratio=float(
                data.get("band_stability_ratio", defaults.band_stability_ratio)),
            track_in_bar=bool(data.get("track_in_bar", defaults.track_in_bar)),
            min_bar_h_frac=float(data.get("min_bar_h_frac", defaults.min_bar_h_frac)),
            capture_frac={**defaults.capture_frac, **data.get("capture_frac", {})},
            capture_scale=float(data.get("capture_scale", defaults.capture_scale)),
            min_band_pixels=int(data.get("min_band_pixels", defaults.min_band_pixels)),
            min_fish_pixels=int(data.get("min_fish_pixels", defaults.min_fish_pixels)),
            target_fps=int(data.get("target_fps", defaults.target_fps)),
            invert_control=bool(data.get("invert_control", defaults.invert_control)),
            auto_detect=bool(data.get("auto_detect", defaults.auto_detect)),
            engage_frames=int(data.get("engage_frames", defaults.engage_frames)),
            disengage_frames=int(data.get("disengage_frames", defaults.disengage_frames)),
            require_marker=bool(data.get("require_marker", defaults.require_marker)),
            focus_title=str(data.get("focus_title", defaults.focus_title)),
            arm_hotkey=str(data.get("arm_hotkey", defaults.arm_hotkey)),
            quit_hotkey=str(data.get("quit_hotkey", defaults.quit_hotkey)),
            overlay_xy=data.get("overlay_xy", defaults.overlay_xy),
        )

    def to_dict(self) -> dict:
        return {
            "region": self.region,
            "green": asdict(self.green),
            "fish": asdict(self.fish),
            "control_kd": self.control_kd,
            "control_lead": self.control_lead,
            "hysteresis_px": self.hysteresis_px,
            "pos_smooth": self.pos_smooth,
            "vel_smooth": self.vel_smooth,
            "max_jump_px": self.max_jump_px,
            "adapt": self.adapt,
            "dropout_grace": self.dropout_grace,
            "band_stability_ratio": self.band_stability_ratio,
            "track_in_bar": self.track_in_bar,
            "min_bar_h_frac": self.min_bar_h_frac,
            "capture_frac": self.capture_frac,
            "capture_scale": self.capture_scale,
            "min_band_pixels": self.min_band_pixels,
            "min_fish_pixels": self.min_fish_pixels,
            "target_fps": self.target_fps,
            "invert_control": self.invert_control,
            "auto_detect": self.auto_detect,
            "engage_frames": self.engage_frames,
            "disengage_frames": self.disengage_frames,
            "require_marker": self.require_marker,
            "focus_title": self.focus_title,
            "arm_hotkey": self.arm_hotkey,
            "quit_hotkey": self.quit_hotkey,
            "overlay_xy": self.overlay_xy,
        }

    @staticmethod
    def _read(path):
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    @classmethod
    def load(cls, path: str = DEFAULT_PATH, calib_path: str = CALIB_PATH) -> "Config":
        # defaults < shared calibration.json < local config.json
        data = cls._read(calib_path)
        data.update(cls._read(path))
        return cls.from_dict(data)

    def save(self, path: str = DEFAULT_PATH) -> None:
        """Write the local settings (everything except the shared calibration)."""
        data = {k: v for k, v in self.to_dict().items() if k not in CALIB_FIELDS}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    def save_calibration(self, path: str = CALIB_PATH) -> None:
        """Write the shared, committed calibration (colors + tracking flags)."""
        full = self.to_dict()
        data = {k: full[k] for k in CALIB_FIELDS}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)

    @staticmethod
    def strip_calibration_from_local(path: str = DEFAULT_PATH) -> None:
        """Drop calibration keys from an existing config.json so it no longer
        shadows calibration.json (migration for pre-split configs)."""
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if any(k in data for k in CALIB_FIELDS):
            for k in CALIB_FIELDS:
                data.pop(k, None)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)

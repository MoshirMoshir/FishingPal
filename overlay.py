"""Optional on-screen status overlay for FishingPal.

A small, always-on-top, click-through window (top-right) showing ARMED/IDLE and
FISHING/idle status, plus — in debug mode — the last few log lines, fading out
with age. Built on tkinter (stdlib) + a touch of ctypes for the Windows
click-through style, and wrapped so any failure just disables the overlay rather
than crashing the bot.

Call only from the main thread; `update()` pumps the GUI event loop.
"""
from __future__ import annotations

import time


class Overlay:
    def __init__(self, debug: bool = False, fade_seconds: float = 4.0):
        self.ok = False
        self.debug = debug
        self.fade = fade_seconds
        self._logs = []  # list of (text, timestamp)
        try:
            import tkinter as tk

            self._tk = tk
            self.root = tk.Tk()
            self.root.overrideredirect(True)          # no title bar
            self.root.attributes("-topmost", True)
            try:
                self.root.attributes("-alpha", 0.88)  # window translucency
            except Exception:
                pass
            self.bg = "#0b0b10"
            self.root.config(bg=self.bg)

            sw = self.root.winfo_screenwidth()
            width = 300
            height = 210 if debug else 66
            self.root.geometry(f"{width}x{height}+{sw - width - 24}+24")

            self._arm = tk.Label(self.root, text="DISARMED", fg="#ff5d5d", bg=self.bg,
                                 font=("Consolas", 14, "bold"), anchor="w")
            self._arm.pack(fill="x", padx=10, pady=(8, 0))
            self._status = tk.Label(self.root, text="idle", fg="#9aa0aa", bg=self.bg,
                                    font=("Consolas", 11), anchor="w")
            self._status.pack(fill="x", padx=10)
            self._log = None
            if debug:
                self._log = tk.Text(self.root, bg=self.bg, bd=0, highlightthickness=0,
                                    font=("Consolas", 8), wrap="none", height=9)
                self._log.pack(fill="both", expand=True, padx=10, pady=(4, 8))
                self._log.config(state="disabled")

            self._make_clickthrough()
            self.root.update_idletasks()
            self.root.update()
            self.ok = True
        except Exception:
            self.ok = False

    def _make_clickthrough(self):
        """Windows: let mouse clicks pass through and never steal focus."""
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd, GWL_EXSTYLE,
                style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        except Exception:
            pass  # non-Windows or no ctypes: overlay still shows, just not click-through

    # -- updates (main thread only) --------------------------------------
    def set_armed(self, armed: bool):
        if not self.ok:
            return
        try:
            self._arm.config(text="ARMED" if armed else "DISARMED",
                             fg="#56e06a" if armed else "#ff5d5d")
        except Exception:
            self.ok = False

    def set_status(self, text: str):
        if not self.ok:
            return
        try:
            self._status.config(text=text)
        except Exception:
            self.ok = False

    def log_line(self, text: str):
        if not self.ok or not self.debug:
            return
        self._logs.append((text, time.monotonic()))
        self._logs = self._logs[-12:]

    def _render_logs(self):
        if self._log is None:
            return
        now = time.monotonic()
        self._logs = [(t, ts) for (t, ts) in self._logs if now - ts <= self.fade]
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        for i, (txt, ts) in enumerate(self._logs):
            age = min(1.0, (now - ts) / self.fade)       # 0 new .. 1 old
            v = int(230 * (1 - age) + 45 * age)          # fade brightness
            self._log.insert("end", txt + "\n")
            tag = f"l{i}"
            self._log.tag_add(tag, f"{i + 1}.0", f"{i + 1}.end")
            self._log.tag_config(tag, foreground="#%02x%02x%02x" % (0, v, int(v * 0.35)))
        self._log.config(state="disabled")

    def update(self):
        if not self.ok:
            return
        try:
            if self.debug:
                self._render_logs()
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.ok = False

    def close(self):
        if not self.ok:
            return
        try:
            self.root.destroy()
        except Exception:
            pass
        self.ok = False

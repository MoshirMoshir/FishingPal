"""Optional on-screen status overlay for FishingPal.

A small, always-on-top, click-through window showing ARMED/IDLE and FISHING/idle,
plus — in debug mode — the last few log lines, fading with age. Position it with
a keyword (top-right, center-left, …) or drag it: the bot toggles "move mode"
(F7), which makes the window clickable so you can drag it, then locks it back to
click-through and remembers where you put it.

Built on tkinter (stdlib) + a little ctypes for the Windows click-through style,
and wrapped so any failure just disables the overlay rather than crashing the
bot. Call only from the main thread; `update()` pumps the GUI event loop.
"""
from __future__ import annotations

import time

POSITIONS = ("top-right", "top-left", "bottom-right", "bottom-left",
             "center-right", "center-left", "top-center", "bottom-center", "center")
_LONGEST_STATUS = "fishing (no marker)"  # widest text, so the box never resizes


class Overlay:
    def __init__(self, debug: bool = False, pos: str = "top-right",
                 start_xy=None, fade_seconds: float = 4.0):
        self.ok = False
        self.debug = debug
        self.fade = fade_seconds
        self._logs = []
        self._move = False
        self._visible = True
        self._off = (0, 0)
        try:
            import tkinter as tk

            self._tk = tk
            self.root = tk.Tk()
            self.root.overrideredirect(True)
            self.root.attributes("-topmost", True)
            try:
                self.root.attributes("-alpha", 0.88)
            except Exception:
                pass
            self.bg = "#0b0b10"
            self.move_bg = "#243049"
            self.root.config(bg=self.bg)

            self._arm = tk.Label(self.root, text="DISARMED", fg="#ff5d5d", bg=self.bg,
                                 font=("Consolas", 14, "bold"), anchor="w")
            self._arm.pack(fill="x", padx=10, pady=(8, 0))
            self._status = tk.Label(self.root, text=_LONGEST_STATUS, fg="#9aa0aa",
                                    bg=self.bg, font=("Consolas", 11), anchor="w")
            self._status.pack(fill="x", padx=10)
            self._log = None
            if debug:
                self._log = tk.Text(self.root, bg=self.bg, bd=0, highlightthickness=0,
                                    font=("Consolas", 8), wrap="none", height=9, width=46)
                self._log.pack(fill="both", expand=True, padx=10, pady=(4, 8))
                self._log.config(state="disabled")

            # Size to content (so non-debug doesn't have a wide empty right side),
            # then place by keyword or at a remembered drag position.
            self.root.update_idletasks()
            w = max(self.root.winfo_reqwidth(), 140)
            h = self.root.winfo_reqheight()
            self._status.config(text="idle")
            x, y = self._place(pos, w, h, start_xy)
            self.root.geometry(f"{w}x{h}+{x}+{y}")

            self._set_clickthrough(True)
            self.root.bind("<Button-1>", self._on_press)
            self.root.bind("<B1-Motion>", self._on_drag)
            self.root.update()
            self.ok = True
        except Exception:
            self.ok = False

    def _place(self, pos, w, h, start_xy):
        if start_xy:
            return int(start_xy[0]), int(start_xy[1])
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        m = 24
        if pos not in POSITIONS:
            pos = "top-right"
        if pos == "center":
            vert, horiz = "center", "center"
        else:
            vert, _, horiz = pos.partition("-")
        y = m if vert == "top" else (sh - h - m if vert == "bottom" else (sh - h) // 2)
        x = m if horiz == "left" else (sw - w - m if horiz == "right" else (sw - w) // 2)
        return x, y

    def _set_clickthrough(self, on):
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            GWL_EXSTYLE = -20
            LAYERED, TRANSP, TOOL, NOACT = 0x80000, 0x20, 0x80, 0x8000000
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= LAYERED | TOOL | NOACT
            style = (style | TRANSP) if on else (style & ~TRANSP)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception:
            pass  # non-Windows: still shows, just not click-through

    # -- drag (move mode) ------------------------------------------------
    def _on_press(self, e):
        self._off = (e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y())

    def _on_drag(self, e):
        if not self._move:
            return
        try:
            self.root.geometry(f"+{e.x_root - self._off[0]}+{e.y_root - self._off[1]}")
        except Exception:
            pass

    def set_move_mode(self, on):
        if not self.ok or on == self._move:
            return
        self._move = on
        try:
            self._set_clickthrough(not on)
            bg = self.move_bg if on else self.bg
            self.root.config(bg=bg)
            for wdg in (self._arm, self._status):
                wdg.config(bg=bg)
            if self._log is not None:
                self._log.config(bg=bg)
            self._status.config(text="DRAG me - F7 to lock" if on else "idle")
        except Exception:
            self.ok = False

    def xy(self):
        try:
            return [self.root.winfo_x(), self.root.winfo_y()]
        except Exception:
            return None

    def set_visible(self, show):
        """Show/hide the overlay (used to hide it when you tab away)."""
        if not self.ok or show == self._visible:
            return
        try:
            if show:
                self.root.deiconify()
                self.root.attributes("-topmost", True)
            else:
                self.root.withdraw()
            self._visible = show
        except Exception:
            self.ok = False

    # -- status / logs (main thread only) --------------------------------
    def set_armed(self, armed):
        if not self.ok:
            return
        try:
            self._arm.config(text="ARMED" if armed else "DISARMED",
                             fg="#56e06a" if armed else "#ff5d5d")
        except Exception:
            self.ok = False

    def set_status(self, text):
        if not self.ok or self._move:  # don't clobber the drag hint
            return
        try:
            self._status.config(text=text)
        except Exception:
            self.ok = False

    def log_line(self, text):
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
            age = min(1.0, (now - ts) / self.fade)
            v = int(230 * (1 - age) + 45 * age)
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

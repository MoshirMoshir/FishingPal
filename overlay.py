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

import logging
import time

log = logging.getLogger(__name__)  # silent unless --debug turns it on

POSITIONS = ("top-right", "top-left", "bottom-right", "bottom-left",
             "center-right", "center-left", "top-center", "bottom-center", "center")
_LONGEST_STATUS = "Press F5 to set window"  # widest text, so the box never resizes
PREVIEW_W, PREVIEW_H = 240, 96  # size of the --live detection preview (px)


class Overlay:
    def __init__(self, debug: bool = False, pos: str = "top-right",
                 start_xy=None, fade_seconds: float = 4.0, live: bool = False):
        self.ok = False
        self.debug = debug
        self.live = live
        self.fade = fade_seconds
        self._logs = []
        self._move = False
        self._visible = True
        self._off = (0, 0)
        self._box = None        # capture-area Toplevel (built lazily below)
        self._box_off = (0, 0)
        self._grip_start = (0, 0, 0, 0)
        try:
            import tkinter as tk

            self._tk = tk
            self.root = tk.Tk()
            self.root.overrideredirect(True)
            self.root.attributes("-topmost", True)
            try:
                self.root.attributes("-alpha", 0.88)
            except Exception:
                log.debug("__init__ failed (ignored)", exc_info=True)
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
                                    font=("Consolas", 8), wrap="none", height=9, width=56)
                self._log.pack(fill="both", expand=True, padx=10, pady=(4, 4))
                self._log.config(state="disabled")

            # --live: a scaled-down view of what detection sees (masks), below the
            # log. Reserve its space with a blank image so the box sizes correctly.
            self._preview = None
            self._preview_img = None
            if live:
                tk.Label(self.root, text="detection view (green=zone  white=line)",
                         fg="#6b7280", bg=self.bg, font=("Consolas", 7),
                         anchor="w").pack(fill="x", padx=10)
                self._preview_img = tk.PhotoImage(width=PREVIEW_W, height=PREVIEW_H)
                self._preview = tk.Label(self.root, image=self._preview_img,
                                         bg=self.bg, bd=0)
                self._preview.pack(padx=10, pady=(2, 8))

            # Size to content (so non-debug doesn't have a wide empty right side),
            # then place by keyword or at a remembered drag position.
            self.root.update_idletasks()
            w = max(self.root.winfo_reqwidth(), 140)
            h = self.root.winfo_reqheight()
            self._status.config(text="idle")
            x, y = self._place(pos, w, h, start_xy)
            self.root.geometry(f"{w}x{h}+{x}+{y}")

            self._build_capture_box()
            self._set_clickthrough(True)
            self.root.bind("<Button-1>", self._on_press)
            self.root.bind("<B1-Motion>", self._on_drag)
            self.root.update()
            self.ok = True
        except Exception:
            log.debug("__init__ failed (overlay disabled)", exc_info=True)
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

    def _set_clickthrough(self, on, win=None):
        try:
            import ctypes

            win = win or self.root
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
            GWL_EXSTYLE = -20
            LAYERED, TRANSP, TOOL, NOACT = 0x80000, 0x20, 0x80, 0x8000000
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= LAYERED | TOOL | NOACT
            style = (style | TRANSP) if on else (style & ~TRANSP)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
        except Exception:
            log.debug("_set_clickthrough failed (ignored)", exc_info=True)
            # non-Windows: still shows, just not click-through

    # -- drag (move mode) ------------------------------------------------
    def _on_press(self, e):
        self._off = (e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y())

    def _on_drag(self, e):
        if not self._move:
            return
        try:
            self.root.geometry(f"+{e.x_root - self._off[0]}+{e.y_root - self._off[1]}")
        except Exception:
            log.debug("_on_drag failed (ignored)", exc_info=True)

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
            log.debug("set_move_mode failed (overlay disabled)", exc_info=True)
            self.ok = False

    def xy(self):
        try:
            return [self.root.winfo_x(), self.root.winfo_y()]
        except Exception:
            log.debug("xy failed (ignored)", exc_info=True)
            return None

    # -- capture-area box (shown in move mode so you can size the scan) ---
    def _build_capture_box(self):
        """A translucent, draggable + resizable rectangle marking the screen
        slice the bot captures. Hidden until move mode shows it."""
        try:
            tk = self._tk
            box = tk.Toplevel(self.root)
            box.overrideredirect(True)
            box.attributes("-topmost", True)
            try:
                box.attributes("-alpha", 0.32)
            except Exception:
                log.debug("_build_capture_box failed (ignored)", exc_info=True)
            fill, strip = "#23d18b", "#0b6b46"
            box.config(bg=fill)
            label = tk.Label(box, text="CAPTURE AREA  —  drag • resize ↘ • F7 to lock",
                             fg="#ffffff", bg=strip, font=("Consolas", 9, "bold"))
            label.pack(side="top", fill="x")
            grip = tk.Label(box, text="↘", fg="#ffffff", bg=strip,
                            font=("Consolas", 13, "bold"), cursor="bottom_right_corner")
            grip.place(relx=1.0, rely=1.0, anchor="se")
            for w in (box, label):
                w.bind("<Button-1>", self._box_press)
                w.bind("<B1-Motion>", self._box_move)
            grip.bind("<Button-1>", self._grip_press)
            grip.bind("<B1-Motion>", self._grip_resize)
            box.withdraw()
            self._box = box
        except Exception:
            log.debug("_build_capture_box failed (ignored)", exc_info=True)
            self._box = None

    def _box_press(self, e):
        self._box_off = (e.x_root - self._box.winfo_x(), e.y_root - self._box.winfo_y())

    def _box_move(self, e):
        try:
            self._box.geometry(f"+{e.x_root - self._box_off[0]}+{e.y_root - self._box_off[1]}")
        except Exception:
            log.debug("_box_move failed (ignored)", exc_info=True)

    def _grip_press(self, e):
        self._grip_start = (e.x_root, e.y_root,
                            self._box.winfo_width(), self._box.winfo_height())

    def _grip_resize(self, e):
        try:
            x0, y0, w0, h0 = self._grip_start
            w = max(60, w0 + (e.x_root - x0))
            h = max(40, h0 + (e.y_root - y0))
            self._box.geometry(f"{int(w)}x{int(h)}")
        except Exception:
            log.debug("_grip_resize failed (ignored)", exc_info=True)

    def show_capture_box(self, left, top, w, h):
        if not self.ok or self._box is None:
            return
        try:
            self._box.geometry(f"{max(60, int(w))}x{max(40, int(h))}+{int(left)}+{int(top)}")
            self._box.deiconify()
            self._box.attributes("-topmost", True)
            self._set_clickthrough(False, self._box)  # interactive while configuring
        except Exception:
            log.debug("show_capture_box failed (ignored)", exc_info=True)

    def hide_capture_box(self):
        if not self.ok or self._box is None:
            return
        try:
            self._box.withdraw()
        except Exception:
            log.debug("hide_capture_box failed (ignored)", exc_info=True)

    def capture_box_rect(self):
        """Current (left, top, width, height) of the box in screen pixels."""
        if not self.ok or self._box is None:
            return None
        try:
            self._box.update_idletasks()
            return (self._box.winfo_x(), self._box.winfo_y(),
                    self._box.winfo_width(), self._box.winfo_height())
        except Exception:
            log.debug("capture_box_rect failed (ignored)", exc_info=True)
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
            log.debug("set_visible failed (overlay disabled)", exc_info=True)
            self.ok = False

    # -- status / logs (main thread only) --------------------------------
    def set_armed(self, armed):
        if not self.ok:
            return
        try:
            self._arm.config(text="ARMED" if armed else "DISARMED",
                             fg="#56e06a" if armed else "#ff5d5d")
        except Exception:
            log.debug("set_armed failed (overlay disabled)", exc_info=True)
            self.ok = False

    def set_status(self, text):
        if not self.ok or self._move:  # don't clobber the drag hint
            return
        try:
            self._status.config(text=text)
        except Exception:
            log.debug("set_status failed (overlay disabled)", exc_info=True)
            self.ok = False

    def set_preview(self, data_b64):
        """Swap in a new --live detection image (base64-encoded PNG)."""
        if not self.ok or self._preview is None or not data_b64:
            return
        try:
            img = self._tk.PhotoImage(data=data_b64)
            self._preview.config(image=img)
            self._preview_img = img  # keep a ref or tk garbage-collects it
        except Exception:
            log.debug("set_preview failed (ignored)", exc_info=True)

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
            self._log.tag_config(tag, foreground=f"#00{v:02x}{int(v * 0.35):02x}")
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
            log.debug("update failed (overlay disabled)", exc_info=True)
            self.ok = False

    def close(self):
        if not self.ok:
            return
        try:
            self.root.destroy()
        except Exception:
            log.debug("close failed (overlay disabled)", exc_info=True)
        self.ok = False

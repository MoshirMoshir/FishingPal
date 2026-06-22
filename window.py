"""Foreground-window check so the bot pauses when you tab away from the game.

Pure ctypes (Windows); on other platforms — or if the title can't be read — it
reports "focused" so the gate never blocks by accident. This is what keeps the
bot from clicking on a browser when you alt-tab to look something up.
"""
from __future__ import annotations


def active_window_title():
    """Title of the current foreground window, or None if it can't be read."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        # Declare types so 64-bit window handles aren't truncated to 32 bits
        # (which would point at the wrong window and read the wrong title).
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    except Exception:
        return None


def foreground_rect():
    """(left, top, width, height) of the foreground window in screen coords, or
    None. Used to scan just the game window instead of the whole desktop."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
        if w <= 0 or h <= 0:
            return None
        return int(rect.left), int(rect.top), w, h
    except Exception:
        return None


def is_focused(title_substr: str) -> bool:
    """True if the foreground window title contains `title_substr`.

    Fails open: an empty `title_substr`, or a title we can't read, returns True so
    a genuine fishing session is never blocked — it only returns False when we
    positively see a *different* window in front.
    """
    if not title_substr:
        return True
    title = active_window_title()
    if not title:  # None or empty -> can't tell; don't block
        return True
    return title_substr.lower() in title.lower()

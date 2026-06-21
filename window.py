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

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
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

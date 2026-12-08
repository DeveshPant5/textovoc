"""Typing into whichever window has focus.

Text goes through a virtual keyboard created with /dev/uinput. The kernel
treats it like a real USB keyboard, so it works on Wayland, X11, terminals and
browsers alike. Characters a US keyboard can't type (Hindi, emoji, accents)
are pasted through the clipboard instead.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time

from . import keys
from .config import TypingConfig
from .textproc import fix_typography

log = logging.getLogger(__name__)


class VirtualKeyboard:
    def __init__(self, key_delay_ms: float = 5.0, name: str = "txttovc virtual keyboard"):
        from evdev import UInput, ecodes

        try:
            self.ui = UInput({ecodes.EV_KEY: keys.all_codes()}, name=name)
        except PermissionError as exc:
            raise PermissionError(
                "no permission to use /dev/uinput. Fix: create /etc/udev/rules.d/60-uinput.rules "
                'containing  KERNEL=="uinput", TAG+="uaccess"  then reboot (see README).'
            ) from exc
        self._ev_key = ecodes.EV_KEY
        self.codes = set(keys.all_codes())
        self.delay = key_delay_ms / 1000
        self.lock = threading.RLock()
        time.sleep(0.35)  # give the compositor time to pick up the new device

    def _emit(self, code: int, value: int) -> None:
        self.ui.write(self._ev_key, code, value)
        self.ui.syn()

    def tap(self, code: int, shift: bool = False) -> None:
        with self.lock:
            shift_code = keys.MODIFIERS["shift"]
            if shift:
                self._emit(shift_code, 1)
            self._emit(code, 1)
            self._emit(code, 0)
            if shift:
                self._emit(shift_code, 0)
            time.sleep(self.delay)

    def combo(self, combo: str, times: int = 1) -> None:
        mods, key = keys.parse_combo(combo)
        mod_codes = [keys.MODIFIERS[m] for m in mods]
        key_code = keys.code_for(key)
        with self.lock:
            for _ in range(times):
                for c in mod_codes:
                    self._emit(c, 1)
                self._emit(key_code, 1)
                self._emit(key_code, 0)
                for c in reversed(mod_codes):
                    self._emit(c, 0)
                time.sleep(max(self.delay, 0.012))

    def type_text(self, text: str) -> None:
        with self.lock:
            for ch in text:
                code, shift = keys.US_CHARMAP[ch]
                self.tap(code, shift)

    def forward(self, code: int, value: int) -> None:
        """Re-emit a key event from a grabbed device (e.g. EarPods volume buttons)."""
        if code in self.codes:
            with self.lock:
                self._emit(code, value)

    def close(self) -> None:
        self.ui.close()


class Clipboard:
    """wl-clipboard on Wayland, xclip on X11."""

    def __init__(self):
        self.wayland = bool(os.environ.get("WAYLAND_DISPLAY")) and shutil.which("wl-copy") is not None
        self.x11 = not self.wayland and shutil.which("xclip") is not None

    @property
    def available(self) -> bool:
        return self.wayland or self.x11

    def get_text(self) -> str | None:
        try:
            if self.wayland:
                types = subprocess.run(["wl-paste", "--list-types"], capture_output=True,
                                       text=True, timeout=1).stdout.split()
                if not any(t.startswith("text/") or t in ("UTF8_STRING", "STRING", "TEXT") for t in types):
                    return None  # empty, or an image: leave it alone
                res = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, timeout=1)
            elif self.x11:
                res = subprocess.run(["xclip", "-selection", "clipboard", "-o"],
                                     capture_output=True, timeout=1)
            else:
                return None
        except (subprocess.TimeoutExpired, OSError):
            return None
        return res.stdout.decode("utf-8", "replace") if res.returncode == 0 else None

    def set_text(self, text: str, primary: bool = False) -> None:
        if self.wayland:
            cmd = ["wl-copy", "--primary"] if primary else ["wl-copy"]
        elif self.x11:
            cmd = ["xclip", "-selection", "primary" if primary else "clipboard"]
        else:
            return
        subprocess.run(cmd, input=text.encode(), timeout=2, check=False)


class Injector:
    def __init__(self, cfg: TypingConfig, keyboard: VirtualKeyboard | None = None,
                 clipboard: Clipboard | None = None):
        self.cfg = cfg
        self.kb = keyboard or VirtualKeyboard(cfg.key_delay_ms)
        self.clipboard = clipboard or Clipboard()
        self.history: list[int] = []  # length of each recent insertion, for "scratch that"
        self.tail = ""  # end of the text typed in this session
        if cfg.paste_non_ascii and not self.clipboard.available:
            log.warning("wl-copy/xclip not found: non-English characters can't be typed")

    def reset_session(self) -> None:
        self.history.clear()
        self.tail = ""

    def insert(self, text: str) -> None:
        text = fix_typography(text)
        if not text:
            return
        if keys.typeable(text):
            self.kb.type_text(text)
        elif self.cfg.paste_non_ascii and self.clipboard.available:
            self._paste(text)
        else:
            text = "".join(ch for ch in text if keys.typeable(ch))
            self.kb.type_text(text)
        self.history = (self.history + [len(text)])[-50:]
        self.tail = (self.tail + text)[-300:]

    def key(self, combo: str, times: int = 1) -> None:
        self.kb.combo(combo, times)
        # The cursor may have moved: "scratch that" can no longer know what to erase.
        self.history.clear()
        self.tail = ""

    def scratch(self) -> bool:
        if not self.history:
            return False
        n = self.history.pop()
        self.kb.combo("backspace", n)
        self.tail = self.tail[:-n] if n < len(self.tail) else ""
        return True

    def _paste(self, text: str) -> None:
        old = self.clipboard.get_text() if self.cfg.restore_clipboard else None
        self.clipboard.set_text(text)
        self.clipboard.set_text(text, primary=True)  # Shift+Insert in terminals pastes this
        time.sleep(0.1)
        self.kb.combo(self.cfg.paste_key)
        if old is not None:
            threading.Timer(0.8, self.clipboard.set_text, (old,)).start()

    def close(self) -> None:
        self.kb.close()

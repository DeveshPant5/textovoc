"""Read a hardware button (EarPods centre button, mouse side button) directly.

Needs read access to the device's /dev/input/event* node. The README shows a
udev rule that grants access to just that device.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable

from .config import HotkeyConfig

log = logging.getLogger(__name__)


def readable_devices() -> list[tuple[str, str]]:
    import evdev

    out = []
    for path in evdev.list_devices():
        try:
            out.append((path, evdev.InputDevice(path).name))
        except OSError:
            pass
    return out


class HardwareButton:
    def __init__(self, cfg: HotkeyConfig, on_press: Callable[[], None],
                 on_release: Callable[[], None], forward: Callable[[int, int], None] | None = None):
        self.cfg = cfg
        self.on_press = on_press
        self.on_release = on_release
        self.forward = forward

    def start(self) -> bool:
        import evdev
        from evdev import ecodes

        code = ecodes.ecodes.get(self.cfg.key)
        if code is None:
            log.warning("[hotkey] unknown key %r", self.cfg.key)
            return False
        needle = self.cfg.device.lower()
        devices = []
        for path in evdev.list_devices():
            try:
                dev = evdev.InputDevice(path)
            except OSError:
                continue
            if needle in dev.name.lower() and code in dev.capabilities().get(ecodes.EV_KEY, []):
                devices.append(dev)
        if not devices:
            log.warning(
                "[hotkey] no readable input device named %r with %s. "
                "See README: 'Hardware button' (udev rule).", self.cfg.device, self.cfg.key,
            )
            return False
        for dev in devices:
            if self.cfg.grab:
                try:
                    dev.grab()
                except OSError as exc:
                    log.warning("[hotkey] could not grab %s: %s", dev.name, exc)
            threading.Thread(target=self._loop, args=(dev, code), daemon=True,
                             name=f"hotkey:{dev.path}").start()
            log.info("[hotkey] listening to %s (%s) for %s", dev.name, dev.path, self.cfg.key)
        return True

    def _loop(self, dev, code: int) -> None:
        from evdev import ecodes

        try:
            for event in dev.read_loop():
                if event.type != ecodes.EV_KEY:
                    continue
                if event.code == code:
                    if event.value == 1:
                        self.on_press()
                    elif event.value == 0:
                        self.on_release()
                elif self.cfg.grab and self.forward is not None:
                    self.forward(event.code, event.value)  # e.g. volume buttons keep working
        except OSError as exc:
            log.warning("[hotkey] %s stopped: %s", dev.name, exc)

"""A KDE Plasma global shortcut (default Meta+H) registered with kglobalaccel.

The shortcut then shows up in System Settings > Shortcuts > "Voice typing
(txttovc)", where it can be changed, e.g. to the EarPods "Media Play" key.
kglobalaccel reports both press and release, so hold-to-talk works too.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Callable

log = logging.getLogger(__name__)

SERVICE = "org.kde.kglobalaccel"
COMPONENT = "txttovc"
ACTION = "toggle-dictation"
ACTION_ID = [COMPONENT, ACTION, "Voice typing (txttovc)", "Start / stop dictation"]
IS_DEFAULT, SET_PRESENT = 1, 2


def _busctl(*args: str) -> str:
    res = subprocess.run(
        ["busctl", "--user", "call", SERVICE, *args],
        capture_output=True, text=True, timeout=5,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "busctl failed")
    return res.stdout.strip()


def _qt_key(keys: str) -> int:
    from PyQt6.QtGui import QKeySequence

    seq = QKeySequence(keys)
    if seq.isEmpty():
        raise ValueError(f"can't understand shortcut {keys!r}")
    return seq[0].toCombined()


def _key_text(code: int) -> str:
    from PyQt6.QtGui import QKeySequence

    return QKeySequence(code).toString()


def available() -> bool:
    if shutil.which("busctl") is None:
        return False
    try:
        subprocess.run(["busctl", "--user", "status", SERVICE], capture_output=True, timeout=3, check=True)
        return True
    except (subprocess.SubprocessError, OSError):
        return False


def register(keys: str) -> tuple[str, str]:
    """Register the action; returns (component D-Bus path, active shortcut text)."""
    key = _qt_key(keys)
    action = ["as", "4", *ACTION_ID]
    _busctl("/kglobalaccel", "org.kde.KGlobalAccel", "doRegister", *action)
    _busctl("/kglobalaccel", "org.kde.KGlobalAccel", "setShortcut",
            "asaiu", "4", *ACTION_ID, "1", str(key), str(IS_DEFAULT))
    # Without NoAutoloading, a shortcut the user picked in System Settings wins.
    out = _busctl("/kglobalaccel", "org.kde.KGlobalAccel", "setShortcut",
                  "asaiu", "4", *ACTION_ID, "1", str(key), str(SET_PRESENT))
    active = [int(x) for x in out.split()[2:]]  # "ai 1 268435528"
    path = _busctl("/kglobalaccel", "org.kde.KGlobalAccel", "getComponent", "s", COMPONENT).split('"')[1]
    return path, ", ".join(_key_text(k) for k in active if k) or "(none: conflicts with another shortcut?)"


def unregister() -> None:
    _busctl("/kglobalaccel", "org.kde.KGlobalAccel", "unregister", "ss", COMPONENT, ACTION)


def make_listener(path: str, on_press: Callable[[], None], on_release: Callable[[], None]):
    """A QObject that receives kglobalaccel's press/release signals (needs a Qt event loop)."""
    from PyQt6.QtCore import QObject, pyqtSlot
    from PyQt6.QtDBus import QDBusConnection

    class _Listener(QObject):
        @pyqtSlot(str, str, "qlonglong")
        def pressed(self, component, action, timestamp):
            if component == COMPONENT and action == ACTION:
                on_press()

        @pyqtSlot(str, str, "qlonglong")
        def released(self, component, action, timestamp):
            if component == COMPONENT and action == ACTION:
                on_release()

    listener = _Listener()
    bus = QDBusConnection.sessionBus()
    iface = "org.kde.kglobalaccel.Component"
    ok1 = bus.connect(SERVICE, path, iface, "globalShortcutPressed", listener.pressed)
    ok2 = bus.connect(SERVICE, path, iface, "globalShortcutReleased", listener.released)
    if not (ok1 and ok2):
        raise RuntimeError("could not subscribe to kglobalaccel signals")
    return listener

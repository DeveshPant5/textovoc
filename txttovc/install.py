"""Desktop integration: launcher on PATH, app-menu entries, autostart, config."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import config

HOME = Path.home()
DATA = Path(os.environ.get("XDG_DATA_HOME") or HOME / ".local/share")
CONF = Path(os.environ.get("XDG_CONFIG_HOME") or HOME / ".config")
BIN_LINK = HOME / ".local/bin/txttovc"
APP_FILE = DATA / "applications/txttovc.desktop"
TOGGLE_FILE = DATA / "applications/txttovc-toggle.desktop"
AUTOSTART_FILE = CONF / "autostart/txttovc.desktop"


def _entry_point() -> Path:
    exe = Path(sys.prefix) / "bin" / "txttovc"
    if not exe.exists():
        raise FileNotFoundError(f"{exe} not found: run `uv sync` in the project first")
    return exe


def _desktop(name: str, comment: str, exec_line: str, extra: str = "") -> str:
    return (
        "[Desktop Entry]\nType=Application\n"
        f"Name={name}\nComment={comment}\nExec={exec_line}\n"
        "Icon=audio-input-microphone\nTerminal=false\nCategories=Utility;Accessibility;\n"
        f"{extra}"
    )


def install(autostart: bool = True) -> None:
    exe = _entry_point()
    if config.write_default():
        print(f"wrote default settings: {config.CONFIG_PATH}")

    BIN_LINK.parent.mkdir(parents=True, exist_ok=True)
    if BIN_LINK.is_symlink() or BIN_LINK.exists():
        BIN_LINK.unlink()
    BIN_LINK.symlink_to(exe)
    print(f"command: {BIN_LINK} -> {exe}")

    APP_FILE.parent.mkdir(parents=True, exist_ok=True)
    APP_FILE.write_text(_desktop("Voice Typing", "Type anywhere with your voice (txttovc)", f"{exe} run",
                                 "StartupNotify=false\n"))
    TOGGLE_FILE.write_text(_desktop("Voice Typing: Start/Stop", "Start or stop dictation",
                                    f"{exe} toggle", "StartupNotify=false\n"))
    print(f"app menu: {APP_FILE.name}, {TOGGLE_FILE.name}")

    if autostart:
        AUTOSTART_FILE.parent.mkdir(parents=True, exist_ok=True)
        AUTOSTART_FILE.write_text(_desktop("Voice Typing", "Start txttovc at login", f"{exe} run",
                                           "X-GNOME-Autostart-enabled=true\nStartupNotify=false\n"))
        print(f"autostart: {AUTOSTART_FILE}")


def uninstall() -> None:
    for path in (BIN_LINK, APP_FILE, TOGGLE_FILE, AUTOSTART_FILE):
        if path.is_symlink() or path.exists():
            path.unlink()
            print(f"removed {path}")
    try:
        from . import kde_shortcut

        if kde_shortcut.available():
            kde_shortcut.unregister()
            print("removed the KDE global shortcut")
    except Exception as exc:
        print(f"could not remove the KDE shortcut: {exc}")
    print(f"settings kept: {config.CONFIG_PATH}")

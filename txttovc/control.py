"""Unix-socket control channel: `txttovc toggle` talks to the running app.

Kept free of heavy imports so the CLI client starts instantly (it is run by
keyboard shortcuts).
"""

from __future__ import annotations

import logging
import os
import socket
import threading
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

COMMANDS = ("toggle", "start", "stop", "cancel", "status", "ping", "quit")


def socket_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/txttovc-{os.getuid()}"
    Path(runtime).mkdir(mode=0o700, exist_ok=True)
    return Path(runtime) / "txttovc.sock"


class NotRunning(Exception):
    pass


def send(command: str, timeout: float = 3.0) -> str:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(socket_path()))
            sock.sendall(command.encode() + b"\n")
            chunks = []
            while chunk := sock.recv(4096):
                chunks.append(chunk)
            return b"".join(chunks).decode().strip()
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        raise NotRunning("txttovc is not running (start it with: txttovc run)") from exc


def is_running() -> bool:
    try:
        return send("ping", timeout=1.0) == "pong"
    except (NotRunning, OSError):
        return False


class Server:
    def __init__(self, handler: Callable[[str], str]):
        self.handler = handler
        self.path = socket_path()
        self._sock: socket.socket | None = None

    def start(self) -> None:
        if self.path.exists():
            if is_running():
                raise RuntimeError("txttovc is already running")
            self.path.unlink()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(self.path))
        os.chmod(self.path, 0o600)
        sock.listen(8)
        self._sock = sock
        threading.Thread(target=self._serve, daemon=True, name="control").start()

    def _serve(self) -> None:
        assert self._sock is not None
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return  # socket closed
            with conn:
                try:
                    conn.settimeout(2.0)
                    command = conn.recv(1024).decode().strip().lower()
                    reply = "pong" if command == "ping" else self.handler(command)
                    conn.sendall(reply.encode())
                except Exception as exc:
                    log.warning("control command failed: %s", exc)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

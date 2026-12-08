"""Short, soft chimes for start / stop / error."""

from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger(__name__)
RATE = 24_000


def _chime(freqs: list[float], note_s: float = 0.075, volume: float = 0.12) -> np.ndarray:
    notes = []
    for f in freqs:
        t = np.arange(int(RATE * note_s)) / RATE
        env = np.minimum(1.0, t / 0.008) * np.exp(-t * 28)  # quick attack, soft decay
        tone = np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)
        notes.append((tone * env * volume).astype(np.float32))
    return np.concatenate(notes)


SOUNDS = {
    "start": _chime([660.0, 990.0]),
    "stop": _chime([990.0, 660.0]),
    "error": _chime([330.0, 247.0], note_s=0.12),
}


def play(name: str) -> None:
    def run():
        try:
            import sounddevice as sd

            sd.play(SOUNDS[name], RATE, blocking=True)
        except Exception as exc:  # no output device etc. — never fatal
            log.debug("sound failed: %s", exc)

    threading.Thread(target=run, daemon=True, name="sound").start()

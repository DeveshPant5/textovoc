"""Microphone capture: delivers 512-sample float32 frames at 16 kHz (32 ms each)."""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME = 512  # samples per frame; the size Silero VAD expects at 16 kHz
FRAME_MS = FRAME * 1000 / SAMPLE_RATE


def input_devices() -> list[dict]:
    out = []
    for index, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            out.append({"index": index, "name": dev["name"], "rate": dev["default_samplerate"]})
    return out


def find_device(name: str) -> int | None:
    """Index of the first input device whose name contains ``name``; None = system default."""
    if not name:
        return None
    needle = name.lower()
    for dev in input_devices():
        if needle in dev["name"].lower():
            return dev["index"]
    raise ValueError(f"no microphone matching {name!r} (see: txttovc devices)")


class LinearResampler:
    """Streaming linear-interpolation resampler (only used if 16 kHz can't be opened)."""

    def __init__(self, src_rate: float, dst_rate: float):
        self.step = src_rate / dst_rate
        self.pos = 0.0
        self.prev = np.zeros(0, np.float32)
        taps = max(1, round(self.step))
        self.kernel = np.ones(taps, np.float32) / taps  # crude anti-alias low-pass

    def __call__(self, x: np.ndarray) -> np.ndarray:
        data = np.concatenate([self.prev, x])
        if len(self.kernel) > 1:
            data_f = np.convolve(data, self.kernel, mode="same")
        else:
            data_f = data
        n = len(data)
        positions = np.arange(self.pos, n - 1, self.step)
        out = np.interp(positions, np.arange(n), data_f).astype(np.float32)
        next_pos = positions[-1] + self.step if len(positions) else self.pos
        keep = int(next_pos)
        self.prev = data[keep:]
        self.pos = next_pos - keep
        return out


class Microphone:
    def __init__(self, on_frame: Callable[[np.ndarray], None], device: str = ""):
        self.on_frame = on_frame
        self.device = device
        self._stream: sd.InputStream | None = None
        self._resampler: LinearResampler | None = None
        self._pending = np.zeros(0, np.float32)

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None:
            return
        index = find_device(self.device)
        self._pending = np.zeros(0, np.float32)
        self._resampler = None
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=FRAME, device=index, callback=self._callback,
            )
        except sd.PortAudioError:
            native = sd.query_devices(index, "input")["default_samplerate"]
            log.info("mic can't do 16 kHz; recording at %d Hz and resampling", native)
            self._resampler = LinearResampler(native, SAMPLE_RATE)
            stream = sd.InputStream(
                samplerate=native, channels=1, dtype="float32",
                device=index, callback=self._callback,
            )
        stream.start()
        self._stream = stream

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()

    def _callback(self, indata, frames, time_info, status) -> None:  # PortAudio thread
        if status:
            log.debug("audio status: %s", status)
        x = indata[:, 0].copy()
        if self._resampler is not None:
            x = self._resampler(x)
        if len(x) == FRAME and not len(self._pending):
            self.on_frame(x)
            return
        self._pending = np.concatenate([self._pending, x])
        while len(self._pending) >= FRAME:
            frame, self._pending = self._pending[:FRAME], self._pending[FRAME:]
            self.on_frame(frame)


def rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(frame), dtype=np.float64)))

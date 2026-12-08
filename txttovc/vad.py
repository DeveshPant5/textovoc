"""Voice activity detection: decides where spoken phrases start and end.

``SileroVAD`` runs the Silero model that ships with faster-whisper, one 32 ms
frame at a time, carrying its LSTM state between frames. ``Segmenter`` turns
the per-frame speech probabilities into complete phrases.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from pathlib import Path

import numpy as np

from .audio import FRAME_MS, rms

log = logging.getLogger(__name__)


def _silero_path() -> Path | None:
    try:
        import faster_whisper
    except ImportError:
        return None
    path = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"
    return path if path.exists() else None


class SileroVAD:
    CONTEXT = 64  # samples of the previous frame the model sees

    def __init__(self, model_path: Path | None = None):
        import onnxruntime

        path = model_path or _silero_path()
        if path is None:
            raise FileNotFoundError("Silero VAD model not found")
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), np.float32)
        self._c = np.zeros((1, 1, 128), np.float32)
        self._context = np.zeros(self.CONTEXT, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.astype(np.float32, copy=False)])[None, :]
        prob, self._h, self._c = self.session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = x[0, -self.CONTEXT:]
        return float(prob.reshape(-1)[0])


class EnergyVAD:
    """Fallback when Silero is unavailable: loudness above an adaptive noise floor."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.noise = 0.003

    def __call__(self, frame: np.ndarray) -> float:
        level = rms(frame)
        if level < self.noise * 2:
            self.noise = 0.95 * self.noise + 0.05 * level
        ratio = level / max(self.noise, 1e-4)
        return float(min(1.0, max(0.0, (ratio - 2.0) / 4.0)))


def make_vad():
    try:
        return SileroVAD()
    except Exception as exc:  # pragma: no cover - only without onnxruntime/model
        log.warning("Silero VAD unavailable (%s); using a simple loudness detector", exc)
        return EnergyVAD()


class Segmenter:
    """Collects frames into phrases using speech probabilities (with hysteresis)."""

    def __init__(
        self,
        threshold: float = 0.5,
        silence_ms: int = 700,
        min_speech_ms: int = 250,
        max_phrase_s: float = 25.0,
        pre_roll_ms: int = 300,
        frame_ms: float = FRAME_MS,
    ):
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)
        self.silence_frames = max(1, math.ceil(silence_ms / frame_ms))
        self.min_speech_frames = max(1, math.ceil(min_speech_ms / frame_ms))
        self.max_frames = max(1, int(max_phrase_s * 1000 / frame_ms))
        self.keep_tail_frames = math.ceil(200 / frame_ms)  # silence kept after the last word
        self.pre_roll: deque[np.ndarray] = deque(maxlen=max(0, math.ceil(pre_roll_ms / frame_ms)))
        self.reset()

    def reset(self) -> None:
        self.frames: list[np.ndarray] = []
        self.in_speech = False
        self.silence_run = 0
        self.speech_frames = 0
        self.pre_roll.clear()

    def push(self, frame: np.ndarray, prob: float) -> np.ndarray | None:
        """Add one frame; returns a finished phrase (float32 audio) or None."""
        if not self.in_speech:
            if prob >= self.threshold:
                self.in_speech = True
                self.frames = [*self.pre_roll, frame]
                self.pre_roll.clear()
                self.speech_frames = 1
                self.silence_run = 0
            else:
                self.pre_roll.append(frame)
            return None

        self.frames.append(frame)
        if prob >= self.threshold:
            self.speech_frames += 1
            self.silence_run = 0
        elif prob < self.neg_threshold or self.silence_run > 0:
            self.silence_run += 1

        if self.silence_run >= self.silence_frames:
            return self._finish()
        if len(self.frames) >= self.max_frames:
            return self._finish()
        return None

    def flush(self) -> np.ndarray | None:
        """End of recording: return whatever phrase is in progress."""
        if not self.in_speech:
            self.reset()
            return None
        return self._finish()

    def _finish(self) -> np.ndarray | None:
        drop = max(0, self.silence_run - self.keep_tail_frames)
        frames = self.frames[: len(self.frames) - drop] if drop else self.frames
        enough = self.speech_frames >= self.min_speech_frames
        audio = np.concatenate(frames) if frames and enough else None
        self.reset()
        return audio

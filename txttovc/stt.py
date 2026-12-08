"""Speech-to-text with faster-whisper (GPU when available, CPU fallback)."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import numpy as np

from . import cuda
from .audio import SAMPLE_RATE
from .config import SttConfig

log = logging.getLogger(__name__)


@dataclass
class Transcript:
    text: str
    duration: float  # seconds of audio
    elapsed: float  # seconds spent transcribing
    no_speech_prob: float
    avg_logprob: float
    language: str


class Transcriber:
    def __init__(self, cfg: SttConfig):
        self.cfg = cfg
        self.model = None
        self.device = ""
        self.model_name = ""

    def load(self) -> None:
        cuda.preload()
        import ctranslate2

        device = self.cfg.device
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        try:
            self._load(self.cfg.model, device)
        except Exception as exc:
            if device != "cuda":
                raise
            fallback = self.cfg.cpu_fallback_model or self.cfg.model
            log.warning("GPU unavailable (%s); falling back to %s on CPU", exc, fallback)
            self._load(fallback, "cpu")

    def _load(self, name: str, device: str) -> None:
        from faster_whisper import WhisperModel

        compute = self.cfg.compute_type
        if compute == "auto":
            compute = "int8_float16" if device == "cuda" else "int8"
        t0 = time.perf_counter()
        kwargs = dict(device=device, compute_type=compute, cpu_threads=min(8, os.cpu_count() or 4))
        try:
            # Use the downloaded copy without contacting the internet.
            self.model = WhisperModel(name, local_files_only=True, **kwargs)
        except Exception as exc:
            if device == "cuda" and "cuda" in str(exc).lower():
                raise
            log.info("downloading Whisper model %s (first run only)…", name)
            self.model = WhisperModel(name, **kwargs)
        self.device, self.model_name = device, name
        # The first run initialises CUDA kernels; do it now so the first phrase is fast.
        self.transcribe(np.zeros(SAMPLE_RATE, np.float32))
        log.info("loaded %s on %s (%s) in %.1fs", name, device, compute, time.perf_counter() - t0)

    def transcribe(self, audio: np.ndarray, prompt: str = "", vad_filter: bool = False,
                   language: str | None = None) -> Transcript:
        """Transcribe one phrase. ``language`` forces the output language;
        forcing "en" on Hindi speech gives an English translation."""
        if self.model is None:
            raise RuntimeError("model not loaded")
        t0 = time.perf_counter()
        initial_prompt = " ".join(p for p in (self.cfg.initial_prompt, prompt) if p).strip() or None
        lang = language or self.cfg.language or None
        segments, info = self._run(audio, lang, initial_prompt, vad_filter)
        if lang is None and self.cfg.languages:
            # Detection happens before decoding starts, so re-running with the
            # chosen language costs only the decoding we haven't done yet.
            chosen = pick_language(info.all_language_probs or [], self.cfg.languages)
            if chosen != info.language:
                segments, info = self._run(audio, chosen, initial_prompt, vad_filter)
        texts, no_speech, logprobs = [], [], []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue  # Whisper itself thinks this is silence
            if seg.text.strip():
                texts.append(seg.text.strip())
                no_speech.append(seg.no_speech_prob)
                logprobs.append(seg.avg_logprob)
        return Transcript(
            text=" ".join(texts),
            duration=len(audio) / SAMPLE_RATE,
            elapsed=time.perf_counter() - t0,
            no_speech_prob=max(no_speech, default=1.0),
            avg_logprob=float(np.mean(logprobs)) if logprobs else float("-inf"),
            language=info.language,
        )

    def _run(self, audio, language, initial_prompt, vad_filter):
        return self.model.transcribe(
            audio,
            language=language,
            beam_size=self.cfg.beam_size,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
            hotwords=self.cfg.hotwords or None,
            without_timestamps=True,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
        )


PREFERENCE_FACTOR = 2.0


def pick_language(probs: list[tuple[str, float]], allowed: list[str]) -> str:
    """Choose among ``allowed`` languages. The first is preferred: another one
    wins only if Whisper is at least 2x as confident in it.

    Restricting the choice matters: Whisper often labels Hindi as Urdu (and
    would then write Urdu script).
    """
    p = dict(probs)
    preferred = allowed[0]
    best = max(allowed, key=lambda lang: p.get(lang, 0.0))
    if best != preferred and p.get(best, 0.0) < PREFERENCE_FACTOR * p.get(preferred, 0.0):
        return preferred
    return best

"""The dictation pipeline: mic -> VAD -> Whisper -> commands -> typing.

Threads:
  * PortAudio callback: pushes 32 ms frames onto ``frames``
  * vad thread:         speech detection, cuts phrases, pushes them onto ``jobs``
  * stt thread:         transcribes each phrase and types the result, in order
Start/stop requests can come from any thread (tray, socket, hotkeys).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import commands, sounds, translate
from .audio import SAMPLE_RATE, Microphone, rms
from .commands import Key, Pause, Special, Text
from .config import OUTPUTS, Config, save_setting
from .stt import Transcriber
from .vad import Segmenter, make_vad

log = logging.getLogger(__name__)

MAX_BATCH_S = 600  # batch mode keeps at most 10 minutes of audio


class Listener:
    """Receives engine events (the GUI implements these)."""

    def state_changed(self, state: str) -> None:  # loading | idle | listening | error
        pass

    def busy_changed(self, busy: bool) -> None:
        pass

    def level(self, value: float) -> None:
        pass

    def typed(self, text: str, is_command: bool) -> None:
        pass

    def error(self, message: str) -> None:
        pass

    def output_changed(self, output: str) -> None:  # hinglish | hindi | english
        pass

    def fix_changed(self, state: str) -> None:  # off | loading | on | failed
        pass


@dataclass
class Job:
    audio: np.ndarray
    batch: bool = False
    wake_only: bool = False


@dataclass
class LastPhrase:
    """The most recently typed phrase, so "convert into English" said on its
    own can replace it."""

    audio: np.ndarray
    language: str
    inserts: int  # how many insertions typed it (one per line break piece)
    batch: bool
    spoken: str = ""  # as Whisper wrote it (Hindi script for Hindi)
    recent_before: str = ""  # the typed text before it


class Engine:
    def __init__(
        self,
        cfg: Config,
        listener: Listener | None = None,
        *,
        transcriber: Transcriber | None = None,
        injector_factory: Callable[[], object] | None = None,
        mic_factory: Callable[..., Microphone] | None = None,
        vad=None,
        save_settings: bool = True,
        fixer_factory: Callable[[str, str], object] | None = None,
    ):
        self.cfg = cfg
        self._save_settings = save_settings
        self._fixer_factory = fixer_factory or self._default_fixer
        self.listener = listener or Listener()
        self.transcriber = transcriber or Transcriber(cfg.stt)
        self._injector_factory = injector_factory or self._default_injector
        self.injector = None
        self.mic = (mic_factory or Microphone)(self._on_frame, cfg.audio.device)
        self.vad = vad or make_vad()
        a = cfg.audio
        self.seg = Segmenter(a.vad_threshold, a.silence_ms, a.min_speech_ms, a.max_phrase_s, a.pre_roll_ms)
        self.frames: queue.Queue = queue.Queue()
        self.jobs: queue.Queue = queue.Queue()
        self.state = "loading"
        self.listening = False
        self.busy = False
        self.mode = cfg.behavior.mode
        self.context = ""  # recent dictated text, given to Whisper as context
        self.recent = ""  # recent typed text, given to the fixer as context
        self.fixer = None
        self.fix_state = "off"  # off | loading | on | failed
        self._last: LastPhrase | None = None
        self._batch: list[np.ndarray] = []
        self._lock = threading.RLock()
        self._threads: list[threading.Thread] = []
        for err in commands.validate_custom(cfg.commands):
            log.warning("%s", err)

    def _default_injector(self):
        from .injector import Injector

        return Injector(self.cfg.typing)

    def _default_fixer(self, model: str, device: str):
        from .fixer import Fixer, user_words

        return Fixer(model, device, user_words(self.cfg.stt.hotwords))

    # ----------------------------------------------------------------- lifecycle
    def load(self) -> bool:
        try:
            self.injector = self._injector_factory()
            self.transcriber.load()
        except Exception as exc:
            log.error("startup failed: %s", exc)
            self.listener.error(str(exc))
            self._set_state("error")
            return False
        for target, name in ((self._vad_loop, "vad"), (self._stt_loop, "stt")):
            t = threading.Thread(target=target, daemon=True, name=name)
            t.start()
            self._threads.append(t)
        self._set_state("idle")
        if self.cfg.fix.enabled:
            self._start_fixer()
        if self.cfg.behavior.voice_wake:
            self._open_mic()
        if self.cfg.behavior.start_listening:
            self.start()
        return True

    def shutdown(self) -> None:
        self.stop()
        self.mic.stop()
        self.frames.put(("quit",))
        self.jobs.put(None)
        for t in self._threads:
            t.join(timeout=5)
        if self.injector is not None:
            self.injector.close()

    # ------------------------------------------------------------------ control
    def start(self) -> str:
        with self._lock:
            if self.state != "idle":
                return self.state
            self.mode = self.cfg.behavior.mode
            self.listening = True
            self.frames.put(("start",))
            try:
                self._open_mic()
            except Exception as exc:
                self.listening = False
                log.error("could not open the microphone: %s", exc)
                self.listener.error(f"Microphone error: {exc}")
                if self.cfg.behavior.sounds:
                    sounds.play("error")
                return "error"
            self._set_state("listening")
        if self.cfg.behavior.sounds:
            sounds.play("start")
        return "listening"

    def stop(self, discard: bool = False) -> str:
        with self._lock:
            if not self.listening:
                return self.state
            self.listening = False
            if not self.cfg.behavior.voice_wake:
                self.mic.stop()  # waits for the last audio callback
            self.frames.put(("stop", discard))
            self._set_state("idle")
        if self.cfg.behavior.sounds:
            sounds.play("stop")
        return "idle"

    def toggle(self) -> str:
        return self.stop() if self.listening else self.start()

    def cancel(self) -> str:
        """Stop and throw away anything not yet typed."""
        state = self.stop(discard=True)
        self._drain_jobs()
        return state

    def set_mode(self, mode: str) -> None:
        """Takes effect from the next time dictation starts."""
        if mode in ("live", "batch"):
            self.cfg.behavior.mode = mode

    def set_output(self, output: str, save: bool = True) -> str:
        """What Hindi speech is typed as: hinglish, hindi or english. Applies
        to the next phrase and is remembered in the settings file."""
        if output not in OUTPUTS:
            return f"unknown output {output!r} (use: {', '.join(OUTPUTS)})"
        self.cfg.behavior.output = output
        log.info("typing in: %s", OUTPUTS[output])
        if save and self._save_settings:
            try:
                save_setting("behavior", "output", output)
            except OSError as exc:
                log.warning("couldn't save the choice: %s", exc)
        self.listener.output_changed(output)
        return output

    def set_fix(self, enabled: bool, save: bool = True) -> str:
        """Turn the fixer (misheard words, English from Hindi) on or off."""
        self.cfg.fix.enabled = enabled
        log.info("fixing misheard words: %s", "on" if enabled else "off")
        if save and self._save_settings:
            try:
                save_setting("fix", "enabled", enabled)
            except OSError as exc:
                log.warning("couldn't save the choice: %s", exc)
        if enabled and self.fixer is None and self.fix_state != "loading" and self.state != "loading":
            self._start_fixer()
        elif not enabled and self.fixer is not None:  # give its GPU memory back
            fixer, self.fixer = self.fixer, None
            if hasattr(fixer, "unload"):
                fixer.unload()
        self._set_fix_state(self._fix_status())
        return self.fix_state

    def _fix_status(self) -> str:
        if not self.cfg.fix.enabled:
            return "off"
        if self.fixer is not None:
            return "on"
        return self.fix_state if self.fix_state in ("loading", "failed") else "off"

    def _set_fix_state(self, state: str) -> None:
        self.fix_state = state
        self.listener.fix_changed(state)

    def _start_fixer(self) -> None:
        device = self.cfg.fix.device
        if device == "auto":
            device = "cuda" if self.transcriber.device == "cuda" else ""
        if not device:
            log.info("not fixing misheard words: Whisper isn't on the GPU (set [fix] device = \"cpu\" to force)")
            self._set_fix_state("failed")
            return
        self._set_fix_state("loading")
        threading.Thread(target=self._load_fixer, args=(device,), daemon=True, name="fixer").start()

    def _load_fixer(self, device: str) -> None:
        try:
            fixer = self._fixer_factory(self.cfg.fix.model, device)
            fixer.load()
        except Exception as exc:
            log.error("couldn't load the fixer model (%s); typing what Whisper hears", exc)
            self.listener.error(f"Couldn't load the model that fixes misheard words: {exc}")
            self._set_fix_state("failed")
            return
        if not self.cfg.fix.enabled:  # turned off while it was loading
            fixer.unload()
        else:
            self.fixer = fixer
        self._set_fix_state(self._fix_status())

    def _drop_fixer(self, why: str) -> None:
        log.error("stopped fixing misheard words: %s", why)
        fixer, self.fixer = self.fixer, None
        if fixer is not None and hasattr(fixer, "unload"):
            fixer.unload()
        self.listener.error("Stopped fixing misheard words: the GPU ran out of memory. "
                            "Turn it back on from the tray menu when the GPU is free.")
        self._set_fix_state("failed")

    def _active_fixer(self):
        return self.fixer if self.cfg.fix.enabled else None

    def status(self) -> str:
        parts = [self.state]
        if self.busy:
            parts.append("transcribing")
        parts.append(f"output={self.cfg.behavior.output}")
        parts.append(f"fix={self._fix_status()}")
        parts.append(f"mode={self.cfg.behavior.mode}")
        if self.transcriber.model_name:
            parts.append(f"model={self.transcriber.model_name}@{self.transcriber.device}")
        return " ".join(parts)

    def handle_command(self, command: str) -> str:
        """For the control socket."""
        if command.startswith("output"):
            parts = command.split()
            return self.set_output(parts[1]) if len(parts) == 2 else self.cfg.behavior.output
        if command.startswith("fix"):
            parts = command.split()
            if len(parts) == 2 and parts[1] in ("on", "off"):
                return self.set_fix(parts[1] == "on")
            return self._fix_status()
        actions = {"toggle": self.toggle, "start": self.start, "stop": self.stop,
                   "cancel": self.cancel, "status": self.status}
        fn = actions.get(command)
        return fn() if fn else f"unknown command {command!r}"

    # ----------------------------------------------------------------- internals
    def _open_mic(self) -> None:
        if not self.mic.active:
            self.mic.start()

    def _set_state(self, state: str) -> None:
        self.state = state
        self.listener.state_changed(state)

    def _set_busy(self, busy: bool) -> None:
        if busy != self.busy:
            self.busy = busy
            self.listener.busy_changed(busy)

    def _drain_jobs(self) -> None:
        markers = []
        while True:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                break
            if job is None or isinstance(job, str):  # keep control markers, in order
                markers.append(job)
        for marker in markers:
            self.jobs.put(marker)

    def _on_frame(self, frame: np.ndarray) -> None:  # PortAudio thread: keep it cheap
        self.frames.put(("frame", frame, self.listening))

    def _vad_loop(self) -> None:
        while True:
            item = self.frames.get()
            kind = item[0]
            if kind == "quit":
                return
            if kind == "start":
                self.seg.reset()
                self.vad.reset()
                self._batch = []
                self.jobs.put("reset")  # after any phrase still queued from the last session
                continue
            if kind == "stop":
                self._finish_recording(discard=item[1])
                continue
            _, frame, active = item
            try:
                prob = self.vad(frame)
            except Exception:
                log.exception("VAD failed")
                continue
            if active:
                self.listener.level(rms(frame))
                if self.mode == "batch":
                    if len(self._batch) * len(frame) < MAX_BATCH_S * SAMPLE_RATE:
                        self._batch.append(frame)
                elif (audio := self.seg.push(frame, prob)) is not None:
                    self.jobs.put(Job(audio))
            elif self.cfg.behavior.voice_wake:
                audio = self.seg.push(frame, prob)
                if audio is not None and len(audio) < 4 * SAMPLE_RATE:
                    self.jobs.put(Job(audio, wake_only=True))

    def _finish_recording(self, discard: bool) -> None:
        if self.mode == "batch":
            audio = np.concatenate(self._batch) if self._batch else None
            self._batch = []
            if not discard and audio is not None and len(audio) > 0.3 * SAMPLE_RATE:
                self.jobs.put(Job(audio, batch=True))
        else:
            audio = self.seg.flush()
            if not discard and audio is not None:
                self.jobs.put(Job(audio))
        self.seg.reset()
        self.vad.reset()
        self.listener.level(0.0)

    def _stt_loop(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            if isinstance(job, str):  # "reset": a new dictation session, forget the old context
                self.context = ""
                self.recent = ""
                self._last = None
                if self.injector is not None:
                    self.injector.reset_session()
                continue
            self._set_busy(True)
            try:
                self._handle(job)
            except Exception as exc:
                log.exception("failed to process a phrase")
                self.listener.error(str(exc))
            finally:
                if self.jobs.empty():
                    self._set_busy(False)

    def _handle(self, job: Job) -> None:
        behavior = self.cfg.behavior
        prompt = self.context[-200:] if self.cfg.stt.use_context and not job.wake_only else ""
        fixer = None if job.wake_only else self._active_fixer()
        try:
            heard = translate.recognize(self.transcriber, job.audio, self.cfg, prompt, vad_filter=job.batch,
                                        fixer=fixer, recent=self.recent)
        except RuntimeError as exc:
            if self.fixer is None or "out of memory" not in str(exc).lower():
                raise
            # Whisper comes first: give it the fixer's GPU memory and try again.
            self._drop_fixer(f"the GPU ran out of memory ({exc})")
            heard = translate.recognize(self.transcriber, job.audio, self.cfg, prompt, vad_filter=job.batch,
                                        recent=self.recent)
        if heard is None:
            return
        if job.wake_only:
            if commands.is_wake(heard.text):
                self.start()
            return
        if heard.to_english and not heard.text:  # "convert into English" said on its own
            self._convert_last_to_english()
            return

        self._last = None  # anything typed or run from here on makes it stale
        text = heard.text
        spoken = heard.spoken or text  # commands match what was said, before Hinglish conversion
        actions = None
        if behavior.voice_commands and not heard.to_english:
            actions = commands.parse(spoken, self.cfg.commands, self.cfg.sites)
        is_command = actions is not None
        recent_before = self.recent
        if actions is None:
            actions = commands.dictation(text, self.injector.tail, behavior.spoken_punctuation)
            # Whisper's context stays in the script it writes, not in Hinglish.
            self.context = (self.context + " " + spoken).strip()[-400:]
            self.recent = (self.recent + " " + text).strip()[-400:]
        else:
            log.info("command: %s", actions)
        self._run(actions)
        if not is_command:
            self._last = LastPhrase(job.audio, heard.language, len(actions), job.batch, spoken, recent_before)
        self.listener.typed(text, is_command)

    def _convert_last_to_english(self) -> None:
        last = self._last
        if last is None:
            log.info('"convert into English": no phrase to convert')
            return
        if last.language == "en":
            log.info('"convert into English": the last phrase is already English')
            return
        if len(self.injector.history) < last.inserts:
            self.listener.error("Can't convert to English: the text changed after it was typed")
            return
        english = translate.to_english(self.transcriber, last.audio, self.cfg, last.batch,
                                       fixer=self._active_fixer(), hindi=last.spoken,
                                       recent=last.recent_before)
        if not english:
            self.listener.error("Couldn't convert that to English")
            return
        for _ in range(last.inserts):  # erase the phrase as typed...
            self.injector.scratch()
        actions = commands.dictation(english, self.injector.tail, self.cfg.behavior.spoken_punctuation)
        self._run(actions)  # ...and type the English version in its place
        self._last = LastPhrase(last.audio, "en", len(actions), last.batch, english, last.recent_before)
        self.context = (self.context + " " + english).strip()[-400:]
        self.recent = (last.recent_before + " " + english).strip()[-400:]
        self.listener.typed(english, False)

    def _run(self, actions: list) -> None:
        for action in actions:
            if isinstance(action, Text):
                self.injector.insert(action.text)
            elif isinstance(action, Key):
                self.injector.key(action.combo, action.times)
            elif isinstance(action, Pause):
                time.sleep(action.seconds)
            elif isinstance(action, Special):
                if action.name == "scratch":
                    self.injector.scratch()
                elif action.name == "stop":
                    self.stop()
                elif action.name == "start":
                    self.start()
                elif action.name.startswith("output:"):
                    self.set_output(action.name.split(":", 1)[1])

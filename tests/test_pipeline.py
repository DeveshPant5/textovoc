"""Segmenter and Engine tests with fake audio, a fake Whisper and a fake keyboard."""

import threading
import time

import numpy as np

from txttovc.audio import FRAME, SAMPLE_RATE
from txttovc.config import Config
from txttovc.engine import Engine
from txttovc.injector import Injector
from txttovc.stt import Transcript
from txttovc.vad import Segmenter

SPEECH = np.full(FRAME, 0.1, np.float32)
SILENCE = np.zeros(FRAME, np.float32)


# ---------------------------------------------------------------- segmenter
def feed(seg, pattern):
    """pattern: list of (prob, n_frames); returns phrases with frame counts."""
    out = []
    for prob, n in pattern:
        for _ in range(n):
            frame = SPEECH if prob >= 0.5 else SILENCE
            if (audio := seg.push(frame, prob)) is not None:
                out.append(len(audio) // FRAME)
    return out


def test_segmenter_cuts_on_pause():
    seg = Segmenter(silence_ms=320, pre_roll_ms=96, min_speech_ms=96)  # 10 frames silence, 3 pre-roll
    phrases = feed(seg, [(0.0, 20), (0.9, 30), (0.0, 12), (0.9, 15), (0.0, 12)])
    # pre-roll + speech + 7 tail frames (200 ms kept). The second phrase's pre-roll only
    # has the 2 silent frames left after the first phrase ended.
    assert phrases == [3 + 30 + 7, 2 + 15 + 7]


def test_segmenter_ignores_blips_and_flushes():
    seg = Segmenter(silence_ms=320, min_speech_ms=250, pre_roll_ms=0)
    assert feed(seg, [(0.9, 2), (0.0, 15)]) == []  # 64 ms blip < 250 ms
    feed(seg, [(0.9, 20), (0.0, 3)])
    audio = seg.flush()
    assert audio is not None and len(audio) // FRAME == 23


def test_segmenter_hysteresis_and_max_length():
    seg = Segmenter(threshold=0.5, silence_ms=320, max_phrase_s=1.0, pre_roll_ms=0, min_speech_ms=32)
    # probabilities between 0.35 and 0.5 don't end the phrase on their own
    assert feed(seg, [(0.9, 5), (0.4, 20)]) == []
    seg.reset()
    assert feed(seg, [(0.9, 40)]) == [31]  # forced cut at 1 s


# ------------------------------------------------------------------- engine
class FakeMic:
    def __init__(self, on_frame, device=""):
        self.on_frame = on_frame
        self.active = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False


class FakeVAD:
    def reset(self):
        pass

    def __call__(self, frame):
        return 0.9 if frame.max() > 0.05 else 0.0


class FakeTranscriber:
    """Returns scripted text for each phrase, in order."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.prompts = []
        self.model_name, self.device = "fake", "cpu"

    def load(self):
        pass

    def transcribe(self, audio, prompt="", vad_filter=False, language=None):
        if language is None:  # a new phrase; a forced language re-reads the last one
            self.prompts.append(prompt)
            self.last = self.texts.pop(0)
        return Transcript(self.last, len(audio) / SAMPLE_RATE, 0.01, 0.01, -0.2, language or "en")


class FakeKeyboard:
    def __init__(self):
        self.events = []

    def type_text(self, text):
        self.events.append(("type", text))

    def combo(self, combo, times=1):
        self.events.append(("key", combo, times))

    def close(self):
        pass


class NoClipboard:
    available = False


def make_engine(texts, mode="live"):
    cfg = Config()
    cfg.behavior.sounds = False
    cfg.behavior.mode = mode
    cfg.audio.silence_ms = 320
    kb = FakeKeyboard()
    engine = Engine(cfg, transcriber=FakeTranscriber(texts), mic_factory=FakeMic, vad=FakeVAD(),
                    save_settings=False,
                    injector_factory=lambda: Injector(cfg.typing, keyboard=kb, clipboard=NoClipboard()))
    assert engine.load()
    return engine, kb


def speak(engine, frames_speech=20, frames_silence=15):
    for _ in range(frames_speech):
        engine._on_frame(SPEECH)
    for _ in range(frames_silence):
        engine._on_frame(SILENCE)


def wait_idle(engine, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if engine.frames.empty() and engine.jobs.empty() and not engine.busy:
            time.sleep(0.05)
            if engine.frames.empty() and engine.jobs.empty() and not engine.busy:
                return
        time.sleep(0.01)
    raise TimeoutError


def test_engine_live_dictation_commands_and_scratch():
    engine, kb = make_engine([
        "Hello there.", "How are you?", "Scratch that.", "New line", "Select all.", "Thanks for watching!",
    ])
    assert engine.start() == "listening"
    for _ in range(6):
        speak(engine)
    wait_idle(engine)
    assert kb.events == [
        ("type", "Hello there."),
        ("type", " How are you?"),
        ("key", "backspace", 13),   # scratch that: removes " How are you?"
        ("type", "\n"),
        ("key", "ctrl+a", 1),
        ("type", "Thanks for watching!"),  # clear speech (no_speech 0.01) is kept
    ]
    # Whisper got the previous phrase as context
    assert engine.transcriber.prompts[1] == "Hello there."
    engine.shutdown()


def test_engine_flushes_last_phrase_on_stop_and_ignores_audio_when_idle():
    engine, kb = make_engine(["Final words."])
    engine.start()
    for _ in range(20):
        engine._on_frame(SPEECH)  # still talking when stop is pressed
    engine.stop()
    speak(engine)  # after stop: must be ignored
    wait_idle(engine)
    assert kb.events == [("type", "Final words.")]
    engine.shutdown()


def test_engine_batch_mode_types_once_on_stop():
    engine, kb = make_engine(["One long dictation in a single go."], mode="batch")
    engine.start()
    speak(engine)
    speak(engine)
    wait_idle(engine)
    assert kb.events == []  # nothing typed while recording
    engine.stop()
    wait_idle(engine)
    assert kb.events == [("type", "One long dictation in a single go.")]
    engine.shutdown()


def test_engine_cancel_discards():
    engine, kb = make_engine(["Should not appear."])
    engine.start()
    for _ in range(20):
        engine._on_frame(SPEECH)
    engine.cancel()
    wait_idle(engine)
    assert kb.events == []
    engine.shutdown()


def test_voice_stop_command_and_control_commands():
    engine, kb = make_engine(["Stop listening."])
    assert engine.handle_command("toggle") == "listening"
    speak(engine)
    wait_idle(engine)
    assert engine.state == "idle" and not engine.listening
    assert engine.handle_command("status").startswith("idle")
    assert "unknown" in engine.handle_command("dance")
    engine.shutdown()


def test_new_session_resets_spacing():
    engine, kb = make_engine(["First.", "Second."])
    engine.start()
    speak(engine)
    engine.stop()
    engine.start()
    speak(engine)
    engine.stop()
    wait_idle(engine)
    assert kb.events == [("type", "First."), ("type", "Second.")]
    engine.shutdown()


def test_control_socket_roundtrip(tmp_path, monkeypatch):
    from txttovc import control

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    got = []
    server = control.Server(lambda cmd: got.append(cmd) or f"ok {cmd}")
    server.start()
    try:
        assert control.is_running()
        assert control.send("toggle") == "ok toggle"
    finally:
        server.close()
    assert got == ["toggle"]
    assert not control.is_running()


def test_engine_is_thread_safe_under_concurrent_toggles():
    engine, _ = make_engine(["x."] * 50)
    threads = [threading.Thread(target=engine.toggle) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert engine.state in ("idle", "listening")
    assert engine.listening == (engine.state == "listening")
    engine.shutdown()

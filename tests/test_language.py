"""Hindi stays Hindi; "convert into English" at the end switches a phrase to English."""

import numpy as np
import pytest

from txttovc import config, textproc, translate
from txttovc.audio import FRAME, SAMPLE_RATE
from txttovc.config import Config
from txttovc.engine import Engine
from txttovc.injector import Injector
from txttovc.stt import Transcript, pick_language

from test_pipeline import FakeKeyboard, FakeMic, FakeVAD, SILENCE, wait_idle


# ------------------------------------------------------------- trigger words
@pytest.mark.parametrize("text, rest", [
    ("मैं कल आऊँगा, convert into English.", "मैं कल आऊँगा,"),
    ("मैं कल आऊँगा। Translate it to English please", "मैं कल आऊँगा।"),
    ("मैं कल आऊँगा कन्वर्ट इनटू इंग्लिश", "मैं कल आऊँगा"),
    ("मैं कल आऊँगा, इसे इंग्लिश में कन्वर्ट करो।", "मैं कल आऊँगा,"),
    ("मैं कल आऊँगा अंग्रेज़ी में लिखो", "मैं कल आऊँगा"),
    ("मैं कल आऊँगा अंग्रेजी में ट्रांसलेट कर दो", "मैं कल आऊँगा"),
    ("main kal aaunga, english mein likh do", "main kal aaunga,"),
    ("I'll be late. Write it in English.", "I'll be late."),
    ("Convert into English.", ""),
    ("इंग्लिश में कन्वर्ट करो", ""),
    # real large-v3-turbo output for "...station. Convert it into English."
    ("I will meet you tomorrow evening near the station. Converted into English.",
     "I will meet you tomorrow evening near the station."),
])
def test_trigger_found(text, rest):
    cut = translate.find_trigger(text)
    assert cut >= 0
    assert text[:cut].rstrip() == rest


@pytest.mark.parametrize("text", [
    "मुझे इंग्लिश में बात करनी है।",          # "I have to talk in English"
    "मैं इंग्लिश में लिखता हूँ।",              # "I write in English"
    "Can you convert this file into PDF?",
    "I speak English.",
    "I can write English.",
    "Convert into English is what he said yesterday.",
    "नमस्ते, आप कैसे हैं?",
    "The whole book was converted into English.",
])
def test_no_trigger(text):
    assert translate.find_trigger(text) == -1


def test_custom_trigger_phrase():
    assert translate.find_trigger("कल मिलते हैं, english please", ["English please"]) > 0
    assert translate.find_trigger("कल मिलते हैं, english please") == -1


def test_strip_request_from_english_version():
    s = translate.strip_request
    assert s("I will meet you tomorrow. Convert it into English.") == "I will meet you tomorrow."
    assert s("I will meet you tomorrow, convert to English") == "I will meet you tomorrow"
    assert s("I will meet you tomorrow. Change this to English.") == "I will meet you tomorrow."
    assert s("I will meet you tomorrow.") == "I will meet you tomorrow."


# ---------------------------------------------------------- language choice
def test_pick_language_prefers_hindi():
    assert pick_language([("hi", 0.5), ("en", 0.3)], ["hi", "en"]) == "hi"
    assert pick_language([("en", 0.5), ("hi", 0.3)], ["hi", "en"]) == "hi"  # not 2x more sure
    assert pick_language([("en", 0.8), ("hi", 0.1)], ["hi", "en"]) == "en"
    # Hindi is often labelled Urdu: never pick a language outside the list
    assert pick_language([("ur", 0.7), ("hi", 0.2), ("en", 0.05)], ["hi", "en"]) == "hi"
    assert pick_language([], ["hi", "en"]) == "hi"


def test_normalize_keeps_hindi_words_whole():
    assert textproc.normalize_words("धन्यवाद।") == "धन्यवाद"
    assert textproc.normalize_words("इसे इंग्लिश में, कन्वर्ट करो!") == "इसे इंग्लिश में कन्वर्ट करो"
    assert textproc.is_hallucination("धन्यवाद।", no_speech_prob=0.4, avg_logprob=-0.3)


def test_config_languages():
    cfg = config.from_dict({"stt": {"languages": ["en", "hi"]},
                            "behavior": {"english_triggers": ["english please"]}})
    assert cfg.stt.languages == ["en", "hi"]
    assert cfg.behavior.english_triggers == ["english please"]
    assert Config().stt.language == "" and Config().stt.languages == ["hi", "en"]
    with pytest.raises(ValueError):
        config.from_dict({"stt": {"languages": "hi"}})


# -------------------------------------------------------------------- engine
class FakeBilingualWhisper:
    """Each phrase's audio carries its index in its loudness. ``phrases[i]`` is
    (text as heard, language, text when forced to English[, text when forced
    to Hindi]). The last one is for Hindi that Whisper mislabels as English."""

    def __init__(self, phrases):
        self.phrases = phrases
        self.calls = []
        self.model_name, self.device = "fake", "cpu"

    def load(self):
        pass

    def transcribe(self, audio, prompt="", vad_filter=False, language=None):
        i = round((float(audio.max()) - 0.1) / 0.01)
        heard, lang, english, *hindi = self.phrases[i]
        self.calls.append((i, language))
        text = heard
        if language == "en" and lang != "en":
            text = english
        elif language == "hi" and hindi:
            text = hindi[0]
        return Transcript(text, len(audio) / SAMPLE_RATE, 0.01, 0.01, -0.2, language or lang)


class FakeClipboard:
    available = True

    def __init__(self):
        self.pasted = []

    def get_text(self):
        return None

    def set_text(self, text, primary=False):
        if not primary:
            self.pasted.append(text)


def make(phrases, output="hindi"):
    cfg = Config()
    cfg.behavior.sounds = False
    cfg.behavior.output = output
    cfg.audio.silence_ms = 320
    kb, clip = FakeKeyboard(), FakeClipboard()
    engine = Engine(cfg, transcriber=FakeBilingualWhisper(phrases), mic_factory=FakeMic, vad=FakeVAD(),
                    save_settings=False,
                    injector_factory=lambda: Injector(cfg.typing, keyboard=kb, clipboard=clip))
    assert engine.load()
    engine.start()
    return engine, kb, clip


def say(engine, index):
    frame = np.full(FRAME, 0.1 + index * 0.01, np.float32)
    for _ in range(20):
        engine._on_frame(frame)
    for _ in range(15):
        engine._on_frame(SILENCE)


def typed(kb, clip):
    """What ended up on screen, replaying typing, pastes and backspaces."""
    out, pastes = "", iter(clip.pasted)
    for event in kb.events:
        if event[0] == "type":
            out += event[1]
        elif event[1] == "shift+insert":
            out += next(pastes)
        elif event[1] == "backspace":
            out = out[: len(out) - event[2]]
    return out


def test_hindi_is_typed_in_hindi():
    engine, kb, clip = make([("मैं कल आऊँगा।", "hi", "I will come tomorrow.")])
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "मैं कल आऊँगा।"
    assert engine.transcriber.calls == [(0, None)]  # never forced to English
    engine.shutdown()


def test_request_at_the_end_types_english_instead():
    engine, kb, clip = make([
        ("मैं कल आऊँगा, इसे इंग्लिश में कन्वर्ट करो।", "hi", "I will come tomorrow, convert it into English."),
    ])
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "I will come tomorrow."
    assert clip.pasted == []  # nothing Hindi was ever typed
    engine.shutdown()


def test_request_on_its_own_replaces_the_previous_phrase():
    engine, kb, clip = make([
        ("ठीक है।", "hi", "Okay."),
        ("मैं कल आऊँगा।", "hi", "I will come tomorrow."),
        ("Convert into English.", "en", ""),
    ])
    for i in range(3):
        say(engine, i)
    wait_idle(engine)
    assert typed(kb, clip) == "ठीक है। I will come tomorrow."
    assert engine.transcriber.calls[-1] == (1, "en")  # re-read phrase 1 in English
    engine.shutdown()


def test_request_does_nothing_after_english_or_a_command():
    engine, kb, clip = make([
        ("See you tomorrow.", "en", ""),
        ("Convert into English.", "en", ""),
        ("Select all.", "en", ""),
        ("Convert into English.", "en", ""),
    ])
    for i in range(4):
        say(engine, i)
    wait_idle(engine)
    assert kb.events == [("type", "See you tomorrow."), ("key", "ctrl+a", 1)]
    engine.shutdown()


def test_english_speech_still_works_and_commands_in_english():
    engine, kb, clip = make([("Hello there.", "en", ""), ("New line", "en", ""), ("नमस्ते", "hi", "Hello")])
    for i in range(3):
        say(engine, i)
    wait_idle(engine)
    assert typed(kb, clip) == "Hello there.\nनमस्ते"
    engine.shutdown()

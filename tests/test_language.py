"""Hindi stays Hindi; "convert into English" at the end switches a phrase to English."""

import pytest

from txttovc import config, textproc, translate
from txttovc.config import Config
from txttovc.stt import pick_language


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

import string

import pytest

from txttovc import config, keys, textproc


# ------------------------------------------------------------------- config
def test_default_config_file_matches_defaults():
    import tomllib

    data = tomllib.loads(config.default_config_text())
    assert config.from_dict(data) == config.Config()


def test_config_overrides_and_errors():
    cfg = config.from_dict({"stt": {"model": "small.en", "beam_size": 1},
                            "commands": {"Open Terminal": "ctrl+alt+t"}})
    assert cfg.stt.model == "small.en" and cfg.stt.beam_size == 1
    assert cfg.commands == {"open terminal": ["ctrl+alt+t"]}
    with pytest.raises(ValueError):
        config.from_dict({"behavior": {"mode": "fast"}})
    with pytest.raises(ValueError):
        config.from_dict({"audio": {"silence_ms": "long"}})


# --------------------------------------------------------------------- keys
def test_every_printable_ascii_char_is_typeable():
    for ch in string.printable:
        if ch not in "\r\x0b\x0c":
            assert ch in keys.US_CHARMAP, repr(ch)
    assert keys.US_CHARMAP["A"][1] is True and keys.US_CHARMAP["a"][1] is False
    assert keys.US_CHARMAP["?"] == (keys.KEYS["slash"], True)


def test_parse_combo():
    assert keys.parse_combo("Ctrl+Shift+T") == (["ctrl", "shift"], "t")
    assert keys.parse_combo("control+escape") == (["ctrl"], "esc")
    assert keys.parse_combo("f5") == ([], "f5")
    with pytest.raises(ValueError):
        keys.parse_combo("ctrl+banana")
    with pytest.raises(ValueError):
        keys.parse_combo("t+ctrl")


# ----------------------------------------------------------------- textproc
def test_clean_removes_fillers_and_annotations():
    assert textproc.clean("Um, so I think, uh, we should go.") == "So I think, we should go."
    assert textproc.clean("Hello. um, how are you?") == "Hello. How are you?"
    assert textproc.clean("[Music] Let's start ♪") == "Let's start"
    assert textproc.clean("It’s “quoted” — fine…") == "It's \"quoted\" - fine..."
    assert textproc.clean("Umbrella and hummus") == "Umbrella and hummus"  # not fillers


def test_hallucination_filter():
    assert textproc.is_hallucination("Thank you.", no_speech_prob=0.4, avg_logprob=-0.3)
    assert not textproc.is_hallucination("Thank you.", no_speech_prob=0.01, avg_logprob=-0.2)
    assert textproc.is_hallucination("Subtitles by the Amara.org community", 0.0, -0.1)
    assert not textproc.is_hallucination("Thank you for the update on the project.", 0.5, -0.9)


def test_split_newlines():
    assert textproc.split_newlines("Dear John, new line. how are you?") == ["Dear John", "\n", "How are you?"]
    assert textproc.split_newlines("First point. New paragraph. Second point.") == \
        ["First point.", "\n\n", "Second point."]
    assert textproc.split_newlines("no markers here") == ["no markers here"]


def test_join_phrase():
    assert textproc.join_phrase("", "Hello") == "Hello"
    assert textproc.join_phrase("Hello.", "World") == " World"
    assert textproc.join_phrase("line\n", "Next") == "Next"
    assert textproc.join_phrase("Hello", ", world") == ", world"


def test_spoken_punctuation():
    assert textproc.apply_spoken_punctuation("Is it ready question mark") == "Is it ready?"
    assert textproc.apply_spoken_punctuation("Hello comma world period") == "Hello, world."

import string

import pytest

from txttovc import config, keys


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

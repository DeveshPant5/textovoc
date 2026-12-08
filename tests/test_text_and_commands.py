import pytest

from txttovc import config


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

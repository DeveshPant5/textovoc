"""Settings: built-in defaults, overridden by ~/.config/txttovc/config.toml."""

from __future__ import annotations

import logging
import os
import re
import tomllib
from dataclasses import dataclass, field, fields
from importlib import resources
from pathlib import Path

log = logging.getLogger(__name__)

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "txttovc"
CONFIG_PATH = CONFIG_DIR / "config.toml"


@dataclass
class AudioConfig:
    device: str = ""  # "" = system default mic, otherwise part of the device name
    vad_threshold: float = 0.5  # 0..1, how sure the VAD must be that it hears speech
    silence_ms: int = 700  # pause that ends a phrase (live mode)
    min_speech_ms: int = 250  # shorter blips are ignored
    max_phrase_s: float = 25.0  # force a cut after this long without a pause
    pre_roll_ms: int = 300  # audio kept from before speech starts


@dataclass
class SttConfig:
    model: str = "large-v3-turbo"
    device: str = "auto"  # auto | cuda | cpu
    compute_type: str = "auto"  # auto = int8_float16 on GPU, int8 on CPU
    cpu_fallback_model: str = "small"  # used if the GPU can't be used (multilingual)
    language: str = ""  # "" = detect each phrase among `languages`; or force one, e.g. "hi"
    # Languages to detect between. The first one wins unless Whisper is clearly
    # (2x) more confident in another, so mixed Hinglish stays Hindi.
    languages: list[str] = field(default_factory=lambda: ["hi", "en"])
    beam_size: int = 5
    hotwords: str = ""  # names / jargon Whisper should prefer
    initial_prompt: str = ""
    use_context: bool = True  # give Whisper the previous phrase as context


@dataclass
class TypingConfig:
    key_delay_ms: float = 5.0  # pause after each typed character
    paste_non_ascii: bool = True  # paste text the virtual keyboard can't type
    paste_key: str = "shift+insert"  # pastes in GUI apps *and* terminals
    restore_clipboard: bool = True


OUTPUTS = {
    "hinglish": "Hinglish (Hindi in English letters)",
    "hindi": "हिंदी (Hindi script)",
    "english": "English (translate Hindi)",
}


@dataclass
class BehaviorConfig:
    # What Hindi speech is typed as (English speech is always typed as English):
    # hinglish = "main kal aaunga", hindi = "मैं कल आऊँगा", english = "I will come tomorrow"
    output: str = "hinglish"
    mode: str = "live"  # live = type each phrase after a pause; batch = type everything when you stop
    start_listening: bool = False  # start dictating as soon as the app starts
    voice_wake: bool = False  # keep the mic open while paused and react to "start listening"
    sounds: bool = True
    overlay: bool = True
    remove_fillers: bool = True  # drop "um", "uh", ...
    voice_commands: bool = True
    spoken_punctuation: bool = False  # "comma" -> ",", "question mark" -> "?"
    # Extra phrases that, said at the end, turn the phrase into English
    # (built in: "convert into English", "इंग्लिश में कन्वर्ट करो", "English mein likho", ...).
    english_triggers: list[str] = field(default_factory=list)


@dataclass
class FixConfig:
    """A small language model that fixes words Whisper misheard (see fixer.py)."""

    enabled: bool = True
    model: str = "jncraton/Qwen3-1.7B-ct2-int8"  # Hugging Face id or a local folder (CTranslate2 format)
    device: str = "auto"  # auto = on the GPU when Whisper runs there, else off | cuda | cpu


@dataclass
class ShortcutConfig:
    keys: str = "Meta+H"  # KDE global shortcut; "" disables it
    action: str = "toggle"  # toggle | hold


@dataclass
class HotkeyConfig:
    """A button read straight from an input device (EarPods button, mouse button).

    Needs read access to /dev/input/event*: see README ("Hardware button").
    """

    device: str = ""  # part of the device name, e.g. "EarPods"; "" = disabled
    key: str = "KEY_PLAYPAUSE"
    action: str = "toggle"  # toggle | hold
    grab: bool = False  # take the device exclusively (other buttons are passed through)


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: SttConfig = field(default_factory=SttConfig)
    typing: TypingConfig = field(default_factory=TypingConfig)
    behavior: BehaviorConfig = field(default_factory=BehaviorConfig)
    fix: FixConfig = field(default_factory=FixConfig)
    shortcut: ShortcutConfig = field(default_factory=ShortcutConfig)
    hotkey: HotkeyConfig = field(default_factory=HotkeyConfig)
    commands: dict[str, list[str]] = field(default_factory=dict)  # "phrase" = ["ctrl+t", "type:hi", "enter"]
    sites: dict[str, str] = field(default_factory=dict)  # "open <name>" targets (added to the defaults)


SECTIONS = ("audio", "stt", "typing", "behavior", "fix", "shortcut", "hotkey")


def _coerce(value, default, where: str):
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
    elif isinstance(default, int) and not isinstance(default, bool):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif isinstance(default, float):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif isinstance(default, str):
        if isinstance(value, str):
            return value
    elif isinstance(default, list):
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return list(value)
        raise ValueError(f"{where}: expected a list of strings, got {value!r}")
    raise ValueError(f"{where}: expected {type(default).__name__}, got {value!r}")


def from_dict(data: dict) -> Config:
    cfg = Config()
    for key, value in data.items():
        if key in SECTIONS:
            section = getattr(cfg, key)
            if not isinstance(value, dict):
                raise ValueError(f"[{key}] must be a table")
            known = {f.name for f in fields(section)}
            for name, v in value.items():
                if name not in known:
                    log.warning("config: unknown setting [%s] %s (ignored)", key, name)
                    continue
                setattr(section, name, _coerce(v, getattr(section, name), f"[{key}] {name}"))
        elif key == "commands":
            if not isinstance(value, dict):
                raise ValueError("[commands] must be a table")
            for phrase, steps in value.items():
                if isinstance(steps, str):
                    steps = [steps]
                if not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
                    raise ValueError(f"[commands] {phrase!r}: expected a string or a list of strings")
                cfg.commands[phrase.lower().strip()] = steps
        elif key == "sites":
            if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
                raise ValueError("[sites] entries must be strings")
            cfg.sites.update({k.lower().strip(): v for k, v in value.items()})
        else:
            log.warning("config: unknown section [%s] (ignored)", key)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    if cfg.behavior.mode not in ("live", "batch"):
        raise ValueError("[behavior] mode must be 'live' or 'batch'")
    if cfg.behavior.output not in OUTPUTS:
        raise ValueError(f"[behavior] output must be one of: {', '.join(OUTPUTS)}")
    for name, device in (("stt", cfg.stt.device), ("fix", cfg.fix.device)):
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"[{name}] device must be 'auto', 'cuda' or 'cpu'")
    for name, section in (("shortcut", cfg.shortcut), ("hotkey", cfg.hotkey)):
        if section.action not in ("toggle", "hold"):
            raise ValueError(f"[{name}] action must be 'toggle' or 'hold'")
    if not 0.0 < cfg.audio.vad_threshold < 1.0:
        raise ValueError("[audio] vad_threshold must be between 0 and 1")


def load(path: Path | None = None) -> Config:
    path = path or CONFIG_PATH
    if not path.exists():
        return Config()
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return from_dict(data)


def default_config_text() -> str:
    return resources.files("txttovc").joinpath("default_config.toml").read_text()


def save_setting(section: str, key: str, value: str | bool, path: Path | None = None) -> None:
    """Set ``key = value`` in one [section] of the config file, keeping its comments."""
    path = path or CONFIG_PATH
    write_default(path)
    lines = path.read_text().splitlines(keepends=True)
    shown = ("true" if value else "false") if isinstance(value, bool) else f'"{value}"'
    new_line = f"{key} = {shown}"
    current = None
    header_at = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("["):
            current = stripped.strip("[]").strip()
            if current == section:
                header_at = i
            continue
        if current == section and re.match(rf"{re.escape(key)}\s*=", stripped):
            comment = re.search(r"\s+#.*$", line.rstrip("\n"))
            lines[i] = new_line + (comment.group() if comment else "") + "\n"
            break
    else:
        if header_at is None:
            lines.append(f"\n[{section}]\n")
            header_at = len(lines) - 1
        lines.insert(header_at + 1, new_line + "\n")
    path.write_text("".join(lines))


def write_default(path: Path | None = None) -> bool:
    """Write the commented default config if none exists. Returns True if written."""
    path = path or CONFIG_PATH
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(default_config_text())
    return True

"""Key names, key combos and the US-layout character map."""

from __future__ import annotations

import string

from evdev import ecodes as e

MODIFIERS = {
    "ctrl": e.KEY_LEFTCTRL,
    "shift": e.KEY_LEFTSHIFT,
    "alt": e.KEY_LEFTALT,
    "meta": e.KEY_LEFTMETA,
}

KEYS: dict[str, int] = {
    "enter": e.KEY_ENTER, "esc": e.KEY_ESC, "tab": e.KEY_TAB, "space": e.KEY_SPACE,
    "backspace": e.KEY_BACKSPACE, "delete": e.KEY_DELETE, "insert": e.KEY_INSERT,
    "home": e.KEY_HOME, "end": e.KEY_END, "pageup": e.KEY_PAGEUP, "pagedown": e.KEY_PAGEDOWN,
    "up": e.KEY_UP, "down": e.KEY_DOWN, "left": e.KEY_LEFT, "right": e.KEY_RIGHT,
    "menu": e.KEY_COMPOSE, "printscreen": e.KEY_SYSRQ,
    "playpause": e.KEY_PLAYPAUSE, "mute": e.KEY_MUTE,
    "volumeup": e.KEY_VOLUMEUP, "volumedown": e.KEY_VOLUMEDOWN,
    "nextsong": e.KEY_NEXTSONG, "previoussong": e.KEY_PREVIOUSSONG,
    "minus": e.KEY_MINUS, "equal": e.KEY_EQUAL, "comma": e.KEY_COMMA, "dot": e.KEY_DOT,
    "slash": e.KEY_SLASH, "semicolon": e.KEY_SEMICOLON, "apostrophe": e.KEY_APOSTROPHE,
    "grave": e.KEY_GRAVE, "leftbrace": e.KEY_LEFTBRACE, "rightbrace": e.KEY_RIGHTBRACE,
    "backslash": e.KEY_BACKSLASH,
}
KEYS.update({f"f{i}": getattr(e, f"KEY_F{i}") for i in range(1, 13)})
KEYS.update({c: getattr(e, f"KEY_{c.upper()}") for c in string.ascii_lowercase})
KEYS.update({d: getattr(e, f"KEY_{d}") for d in string.digits})

ALIASES = {
    "control": "ctrl", "ctl": "ctrl", "super": "meta", "win": "meta", "windows": "meta",
    "cmd": "meta", "option": "alt", "return": "enter", "escape": "esc", "del": "delete",
    "ins": "insert", "pgup": "pageup", "page_up": "pageup", "pgdn": "pagedown",
    "page_down": "pagedown", "pagedn": "pagedown", "bksp": "backspace", "spacebar": "space",
    "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
    "period": "dot", "-": "minus", "=": "equal", ",": "comma", ".": "dot", "/": "slash",
    ";": "semicolon", "'": "apostrophe", "`": "grave", "[": "leftbrace", "]": "rightbrace",
    "\\": "backslash",
}

# Characters the virtual keyboard can type on a US layout: char -> (key, needs shift)
US_CHARMAP: dict[str, tuple[int, bool]] = {"\n": (e.KEY_ENTER, False), "\t": (e.KEY_TAB, False),
                                           " ": (e.KEY_SPACE, False)}
for _c in string.ascii_lowercase:
    US_CHARMAP[_c] = (KEYS[_c], False)
    US_CHARMAP[_c.upper()] = (KEYS[_c], True)
for _d, _shifted in zip("1234567890", "!@#$%^&*()", strict=True):
    US_CHARMAP[_d] = (KEYS[_d], False)
    US_CHARMAP[_shifted] = (KEYS[_d], True)
for _plain, _shifted, _name in [
    ("-", "_", "minus"), ("=", "+", "equal"), ("[", "{", "leftbrace"), ("]", "}", "rightbrace"),
    ("\\", "|", "backslash"), (";", ":", "semicolon"), ("'", '"', "apostrophe"),
    ("`", "~", "grave"), (",", "<", "comma"), (".", ">", "dot"), ("/", "?", "slash"),
]:
    US_CHARMAP[_plain] = (KEYS[_name], False)
    US_CHARMAP[_shifted] = (KEYS[_name], True)


def canonical(name: str) -> str:
    name = name.strip().lower()
    name = ALIASES.get(name, name)
    if name in MODIFIERS or name in KEYS:
        return name
    raise ValueError(f"unknown key {name!r}")


def parse_combo(combo: str) -> tuple[list[str], str]:
    """'ctrl+shift+t' -> (['ctrl', 'shift'], 't')."""
    combo = combo.strip().lower()
    if combo in ("+", "plus"):
        return ["shift"], "equal"
    names = [canonical(p) for p in combo.split("+") if p.strip()]
    if not names:
        raise ValueError(f"empty key combo {combo!r}")
    *mods, key = names
    for m in mods:
        if m not in MODIFIERS:
            raise ValueError(f"{m!r} is not a modifier in {combo!r}")
    return mods, key


def code_for(name: str) -> int:
    return MODIFIERS.get(name) or KEYS[name]


def typeable(text: str) -> bool:
    return all(ch in US_CHARMAP for ch in text)


def all_codes() -> list[int]:
    return sorted(set(MODIFIERS.values()) | set(KEYS.values()) | {c for c, _ in US_CHARMAP.values()})

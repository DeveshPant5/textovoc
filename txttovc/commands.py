"""Voice commands.

A command only fires when the *whole* utterance is the command ("select all"),
so a sentence that merely contains the words ("I will select all of them") is
typed normally. Start an utterance with "type ..." to force literal typing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote_plus

from . import keys
from .textproc import apply_spoken_punctuation, join_phrase, normalize_words, split_newlines


@dataclass(frozen=True)
class Key:
    combo: str
    times: int = 1


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Pause:
    seconds: float


@dataclass(frozen=True)
class Special:
    name: str  # scratch | stop | start


Action = Key | Text | Pause | Special


def _k(*combos: str) -> list[Action]:
    return [Key(c) for c in combos]


FIXED: dict[str, list[Action]] = {}


def _add(phrases: str, actions: list[Action]) -> None:
    for phrase in phrases.split("|"):
        FIXED[phrase.strip()] = actions


# Editing
_add("new line|newline|next line|line break", [Text("\n")])
_add("new paragraph|next paragraph", [Text("\n\n")])
_add("press enter|hit enter|enter|submit|send|send it|send message|press return", _k("enter"))
_add("tab|press tab|next field", _k("tab"))
_add("previous field|shift tab", _k("shift+tab"))
_add("escape|press escape|close menu|dismiss", _k("esc"))
_add("space|press space|spacebar", [Text(" ")])
_add("select all|select everything", _k("ctrl+a"))
_add("copy|copy that|copy it|copy this", _k("ctrl+c"))
_add("cut|cut that|cut it|cut this", _k("ctrl+x"))
_add("paste|paste that|paste it|paste here", _k("ctrl+v"))
_add("undo|undo it", _k("ctrl+z"))
_add("redo|redo that|redo it", _k("ctrl+shift+z"))
_add("save|save file|save it|save this", _k("ctrl+s"))
_add("find|find in page|search page|search in page", _k("ctrl+f"))
_add("delete word|delete last word|delete previous word|remove last word", _k("ctrl+backspace"))
_add("delete line|delete this line|clear line|remove line", _k("end", "shift+home", "backspace"))
_add("clear all|clear everything|delete everything|erase everything", _k("ctrl+a", "backspace"))
_add("select word|select last word|select previous word", _k("ctrl+shift+left"))
_add("select line|select this line", _k("home", "shift+end"))
_add("scratch that|delete that|strike that|erase that|remove that|undo last", [Special("scratch")])
# Navigation
_add("go to top|top of page|top of document|go to the top|go to start", _k("ctrl+home"))
_add("go to bottom|bottom of page|end of document|go to the bottom", _k("ctrl+end"))
_add("start of line|go to start of line|beginning of line|line start|home", _k("home"))
_add("end of line|go to end of line|line end", _k("end"))
_add("page up|scroll up", _k("pageup"))
_add("page down|scroll down", _k("pagedown"))
_add("word left|previous word", _k("ctrl+left"))
_add("word right|next word", _k("ctrl+right"))
# Browser and windows
_add("address bar|go to address bar|focus address bar|url bar|search bar", _k("ctrl+l"))
_add("new tab|open new tab|open a new tab", _k("ctrl+t"))
_add("close tab|close this tab|close the tab", _k("ctrl+w"))
_add("next tab|switch tab", _k("ctrl+tab"))
_add("previous tab|last tab", _k("ctrl+shift+tab"))
_add("reopen tab|reopen closed tab|restore tab", _k("ctrl+shift+t"))
_add("new window|open new window", _k("ctrl+n"))
_add("close window|close this window|close app", _k("alt+f4"))
_add("go back|navigate back|back page", _k("alt+left"))
_add("go forward|navigate forward", _k("alt+right"))
_add("refresh|reload|refresh page|reload page|refresh the page", _k("f5"))
_add("switch window|next window|switch app|switch apps", _k("alt+tab"))
_add("full screen|fullscreen|toggle full screen|exit full screen", _k("f11"))
# Media
_add("play|pause|play pause|play video|pause video|play music|pause music|resume video",
     _k("playpause"))
_add("next song|next track", _k("nextsong"))
_add("previous song|previous track", _k("previoussong"))
_add("mute|unmute|mute sound|toggle mute", _k("mute"))
_add("volume up|louder|turn it up", _k("volumeup", "volumeup"))
_add("volume down|quieter|turn it down", _k("volumedown", "volumedown"))
# Dictation control
_add("stop listening|stop dictation|stop dictating|go to sleep|pause dictation|"
     "pause listening|stop typing", [Special("stop")])
_add("start listening|start dictation|wake up|resume dictation|resume listening",
     [Special("start")])

WAKE_PHRASES = {p for p, a in FIXED.items() if a == [Special("start")]}

# Switch what Hindi speech is typed as (same choice as the tray menu's "Type in").
OUTPUT_SWITCH: dict[str, str] = {}
for _mode, _phrases in {
    "english": "english mode|type in english|switch to english|translate mode|"
               "इंग्लिश मोड|अंग्रेज़ी मोड|अंग्रेजी मोड|इंग्लिश में टाइप करो",
    "hindi": "hindi mode|type in hindi|switch to hindi|hindi script mode|devanagari mode|"
             "हिंदी मोड|हिन्दी मोड|हिंदी में टाइप करो|हिंदी में लिखो",
    "hinglish": "hinglish mode|type in hinglish|switch to hinglish|roman hindi|roman mode|"
                "hindi in english letters|हिंग्लिश मोड|हिंग्लिश में टाइप करो|रोमन हिंदी",
}.items():
    for _p in _phrases.split("|"):
        OUTPUT_SWITCH[normalize_words(_p)] = _mode

DEFAULT_SITES = {
    "youtube": "youtube.com", "google": "google.com", "gmail": "mail.google.com",
    "github": "github.com", "claude": "claude.ai", "chatgpt": "chatgpt.com",
    "chat gpt": "chatgpt.com", "wikipedia": "wikipedia.org", "maps": "maps.google.com",
    "google maps": "maps.google.com", "drive": "drive.google.com",
    "google drive": "drive.google.com", "netflix": "netflix.com", "reddit": "reddit.com",
}

NUMBERS = {
    "one": 1, "won": 1, "two": 2, "to": 2, "too": 2, "three": 3, "four": 4, "for": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "once": 1, "twice": 2,
}
REPEATABLE = {
    "backspace": "backspace", "back space": "backspace", "delete": "delete", "tab": "tab",
    "enter": "enter", "up": "up", "down": "down", "left": "left", "right": "right",
    "page up": "pageup", "page down": "pagedown", "undo": "ctrl+z", "redo": "ctrl+shift+z",
}
REPEAT_RE = re.compile(
    r"^(?:press |hit |go |move |arrow |cursor )?(" + "|".join(sorted(REPEATABLE, key=len, reverse=True))
    + r")(?: (\w+))?(?: times)?$"
)
DELETE_WORDS_RE = re.compile(r"^(?:delete|remove|erase) (?:the )?(?:last )?(\w+) words?$")

# Spoken key names for "press ..." (multi-word names first).
SPOKEN_KEYS = {
    "page up": "pageup", "page down": "pagedown", "back space": "backspace",
    "space bar": "space", "caps lock": None, "print screen": "printscreen",
    "control": "ctrl", "ctrl": "ctrl", "ctl": "ctrl", "shift": "shift", "alt": "alt", "alter": "alt",
    "super": "meta", "windows": "meta", "meta": "meta", "command": "meta",
    "enter": "enter", "return": "enter", "escape": "esc", "esc": "esc", "tab": "tab",
    "space": "space", "backspace": "backspace", "delete": "delete", "insert": "insert",
    "home": "home", "end": "end", "up": "up", "down": "down", "left": "left", "right": "right",
    "minus": "minus", "dash": "minus", "equals": "equal", "plus": "equal", "slash": "slash",
    "comma": "comma", "dot": "dot", "period": "dot",
}
DIGIT_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
               "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
               "eleven": "11", "twelve": "12"}


def _count(word: str | None) -> int | None:
    if word is None:
        return 1
    if word.isdigit():
        n = int(word)
    else:
        n = NUMBERS.get(word)
    if n is None or not 1 <= n <= 50:
        return None
    return n


def spoken_combo(words: str) -> str | None:
    """'control shift t' -> 'ctrl+shift+t'; None if any word isn't a key."""
    tokens = words.split()
    names: list[str] = []
    i = 0
    while i < len(tokens):
        two = " ".join(tokens[i:i + 2])
        if two in SPOKEN_KEYS and len(tokens) > i + 1:
            name, i = SPOKEN_KEYS[two], i + 2
        elif tokens[i] == "f" and i + 1 < len(tokens):
            num = DIGIT_WORDS.get(tokens[i + 1], tokens[i + 1])
            name, i = f"f{num}", i + 2
        elif re.fullmatch(r"f\d{1,2}", tokens[i]):
            name, i = tokens[i], i + 1
        elif tokens[i] in SPOKEN_KEYS:
            name, i = SPOKEN_KEYS[tokens[i]], i + 1
        elif len(tokens[i]) == 1 and tokens[i].isalnum():
            name, i = tokens[i], i + 1
        elif tokens[i] in DIGIT_WORDS and len(DIGIT_WORDS[tokens[i]]) == 1:
            name, i = DIGIT_WORDS[tokens[i]], i + 1
        else:
            return None
        if name is None:
            return None
        names.append(name)
    if not names:
        return None
    combo = "+".join(names)
    try:
        keys.parse_combo(combo)
    except ValueError:
        return None
    return combo


def _custom(steps: list[str]) -> list[Action]:
    actions: list[Action] = []
    for step in steps:
        if step.startswith("type:"):
            actions.append(Text(step[5:]))
        elif step.startswith("wait:"):
            actions.append(Pause(float(step[5:])))
        else:
            keys.parse_combo(step)  # raises on typos
            actions.append(Key(step))
    return actions


def validate_custom(commands: dict[str, list[str]]) -> list[str]:
    errors = []
    for phrase, steps in commands.items():
        try:
            _custom(steps)
        except ValueError as exc:
            errors.append(f"[commands] {phrase!r}: {exc}")
    return errors


def _url_actions(url: str) -> list[Action]:
    return [Key("ctrl+l"), Pause(0.15), Text(url), Key("enter")]


def parse(text: str, custom: dict[str, list[str]] | None = None,
          sites: dict[str, str] | None = None) -> list[Action] | None:
    """Actions for a command utterance, or None if it should be typed as text."""
    raw = text.strip()
    switch = OUTPUT_SWITCH.get(re.sub(r"^(?:please|okay|ok|hey) ", "", normalize_words(raw)))
    if switch:
        return [Special(f"output:{switch}")]
    m = re.match(r"^(?:type|literally)[\s,:]+(.+)$", raw, re.I | re.S)
    if m:
        return [Text(m.group(1).strip())]

    norm = normalize_words(raw)
    norm = re.sub(r"^(?:please|okay|ok|hey) ", "", norm)
    norm = re.sub(r" please$", "", norm)
    if not norm:
        return None

    if custom and norm in custom:
        return _custom(custom[norm])
    if norm in FIXED:
        return list(FIXED[norm])

    m = REPEAT_RE.match(norm)
    if m and (n := _count(m.group(2))) is not None:
        return [Key(REPEATABLE[m.group(1)], n)]
    m = DELETE_WORDS_RE.match(norm)
    if m and (n := _count(m.group(1))) is not None:
        return [Key("ctrl+backspace", n)]

    m = re.match(r"^(?:press|hit|push|key) (.+)$", norm)
    if m and (combo := spoken_combo(m.group(1))):
        return [Key(combo)]

    # "search youtube for cats" / "search for cats" / "google cats"
    m = re.match(r"^(?:search youtube(?: for)?|youtube search(?: for)?|search on youtube(?: for)?)\s+(.+)$",
                 raw, re.I)
    if m:
        query = m.group(1).strip().rstrip(".!?")
        return _url_actions("youtube.com/results?search_query=" + quote_plus(query))
    m = re.match(r"^(?:search for|search google for|google search(?: for)?|search the web for)\s+(.+)$",
                 raw, re.I)
    if m:
        query = m.group(1).strip().rstrip(".!?")
        return [Key("ctrl+l"), Pause(0.15), Text(query), Key("enter")]

    # "open youtube", "go to github", "open example dot com"
    m = re.match(r"^(?:open|go to|launch|visit) (.+)$", norm)
    if m:
        target = m.group(1).strip()
        all_sites = {**DEFAULT_SITES, **(sites or {})}
        if target in all_sites:
            return _url_actions(all_sites[target])
        dom = re.fullmatch(r"([a-z0-9-]+(?: dot [a-z0-9-]+)+)", target)
        if dom:
            return _url_actions(dom.group(1).replace(" dot ", "."))
    m = re.match(r"^(?:open|go to|visit) ([a-z0-9-]+\.[a-z]{2,}(?:\.[a-z]{2,})?)\.?$", raw.lower())
    if m:
        return _url_actions(m.group(1))
    return None


def is_wake(text: str) -> bool:
    norm = re.sub(r"^(?:please|okay|ok|hey) ", "", normalize_words(text))
    return norm in WAKE_PHRASES


def dictation(text: str, prev_tail: str, spoken_punctuation: bool = False) -> list[Action]:
    """Actions that type ordinary dictated text (with inline "new line")."""
    if spoken_punctuation:
        text = apply_spoken_punctuation(text)
    actions: list[Action] = []
    tail = prev_tail
    for part in split_newlines(text):
        piece = part if part.endswith("\n") else join_phrase(tail, part)
        actions.append(Text(piece))
        tail += piece
    return actions

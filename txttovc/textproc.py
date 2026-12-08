"""Turning raw Whisper output into the text that gets typed."""

from __future__ import annotations

import re
import unicodedata

# Phrases Whisper tends to invent from silence or noise (learned from subtitle data).
SUSPICIOUS = {
    "thank you", "thank you very much", "thank you so much", "thanks",
    "thanks for watching", "thank you for watching", "thanks for watching bye",
    "thank you for watching bye", "thanks for listening", "please subscribe",
    "subscribe", "like and subscribe", "you", "bye", "bye bye", "the end", "okay",
    "so", "oh", "uh", "um", "hmm", "mm", "i", "ah",
    # Hindi
    "धन्यवाद", "शुक्रिया", "बहुत बहुत धन्यवाद", "देखने के लिए धन्यवाद",
    "सब्सक्राइब करें", "चैनल को सब्सक्राइब करें", "हाँ", "हां",
}
ALWAYS_DROP = [
    re.compile(p, re.I)
    for p in (
        r"amara\.org", r"subtitles? (?:by|created)", r"transcri(?:bed|ption) by",
        r"captions? by", r"^\W*$",
    )
]
ANNOTATION_RE = re.compile(
    r"\[[^\]]*\]|\(\s*(?:music|laughs?|laughter|applause|silence|inaudible|blank_audio|"
    r"no audio|static|noise|sighs?|coughs?)\s*\)|\*[^*]{1,30}\*|♪+",
    re.I,
)
FILLER_RE = re.compile(r"(?<![\w'])(?:u+m+|u+h+|e+r+m+|h+m+|m{2,})(?![\w'])[,.]?\s*", re.I)
TYPOGRAPHY = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "–": "-", "—": "-", "−": "-", " ": " ", " ": " ", " ": " ",
})
NEWLINE_RE = re.compile(r"[ \t]*[,;:]?[ \t]*\b(new[ -]?paragraph|new[ -]?line)\b[,.;:!?]*[ \t]*", re.I)
SPOKEN_PUNCTUATION = [
    (r"question mark", "?"), (r"exclamation (?:mark|point)", "!"), (r"full stop", "."),
    (r"period", "."), (r"comma", ","), (r"semicolon", ";"), (r"colon", ":"),
    (r"(?:hyphen|dash)", "-"), (r"ellipsis", "..."),
]


def normalize_words(text: str) -> str:
    """Lowercase words only, for comparing phrases.

    Removes punctuation and symbols by Unicode category rather than with ``\\w``,
    which doesn't count Hindi vowel signs (matras) as word characters.
    """
    text = unicodedata.normalize("NFC", text).lower().replace("+", " ").replace("-", " ")
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue  # zero-width joiners inside Hindi words
        out.append(" " if (cat[0] in "PSZ" or cat == "Cc") and ch != "'" else ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


SUSPICIOUS = {normalize_words(s) for s in SUSPICIOUS}


def fix_typography(text: str) -> str:
    return text.translate(TYPOGRAPHY).replace("…", "...")


def strip_annotations(text: str) -> str:
    return re.sub(r"\s{2,}", " ", ANNOTATION_RE.sub(" ", text)).strip()


def remove_fillers(text: str) -> str:
    if not text:
        return text
    capital = text[0].isupper()
    out = FILLER_RE.sub("", text).strip()
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    out = re.sub(r"^[,.;:]\s*", "", out)
    if out and capital:
        out = out[0].upper() + out[1:]
    # "Hello. um, how are you" -> "Hello. How are you"
    out = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)
    return out


def apply_spoken_punctuation(text: str) -> str:
    for words, mark in SPOKEN_PUNCTUATION:
        text = re.sub(rf"[\s,]*\b{words}\b[.,]?", mark, text, flags=re.I)
    # "hello ? world" spacing and "?." duplicates
    text = re.sub(r"([?!.,;:])(?=[^\s?!.,;:\d\"')])", r"\1 ", text)
    text = re.sub(r"([?!])\.", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def clean(text: str, fillers: bool = True) -> str:
    text = strip_annotations(fix_typography(text))
    if fillers:
        text = remove_fillers(text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def is_hallucination(text: str, no_speech_prob: float, avg_logprob: float) -> bool:
    if any(p.search(text) for p in ALWAYS_DROP):
        return True
    norm = normalize_words(text)
    if not norm:
        return True
    return norm in SUSPICIOUS and (no_speech_prob > 0.15 or avg_logprob < -0.5)


def split_newlines(text: str) -> list[str]:
    """Split dictated text at spoken "new line" / "new paragraph" markers.

    Returns a list of text pieces and "\\n" / "\\n\\n" pieces.
    """
    parts: list[str] = []
    pos = 0
    for m in NEWLINE_RE.finditer(text):
        before = text[pos:m.start()].strip()
        if before:
            parts.append(before)
        parts.append("\n\n" if "paragraph" in m.group(1).lower() else "\n")
        pos = m.end()
    rest = text[pos:].strip()
    if rest:
        parts.append(rest)
    # Text right after a line break starts a new sentence.
    for i in range(1, len(parts)):
        if parts[i - 1].endswith("\n") and not parts[i].endswith("\n") and parts[i][:1].islower():
            parts[i] = parts[i][0].upper() + parts[i][1:]
    return parts


def join_phrase(prev_tail: str, text: str) -> str:
    """Add the space needed between what was typed before and the new phrase."""
    if not prev_tail or prev_tail[-1] in " \t\n" or not text:
        return text
    if text[0] in ",.!?;:)]}" or text.startswith("'s"):
        return text
    return " " + text

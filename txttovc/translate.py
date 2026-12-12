"""Type what was said in the language it was said in; English only on request.

Ending a phrase with "convert into English" (or "इंग्लिश में कन्वर्ट करो",
"English mein likho", ...) types that phrase in English instead. Whisper's own
translate task doesn't work with large-v3-turbo, so its English version comes
from decoding the same audio with the language forced to English. With the
fixer (fixer.py) on, that is only a rough guess: the English is written from
it and the Hindi reading together, and English speech has misheard words fixed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from . import commands, textproc
from .config import Config
from .romanize import count_hindi_words, has_devanagari, romanize
from .stt import Transcript

log = logging.getLogger(__name__)


def _alt(words: str) -> str:
    """Regex alternation of words (written in any script), longest first."""
    items = {textproc.normalize_words(w) for w in words.split("|")}
    return "(?:" + "|".join(re.escape(w) for w in sorted(items, key=len, reverse=True)) + ")"


ENGLISH = _alt("english|inglish|angrezi|angreji|इंग्लिश|इंगलिश|इन्ग्लिश|इंग्लीश|इंग्लिस|अंग्रेजी|अंग्रेज़ी|"
               "अँग्रेजी|अँग्रेज़ी")
CONVERT = _alt("convert|translate|कन्वर्ट|कनवर्ट|कॉन्वर्ट|कन्वर्टेड|ट्रांसलेट|ट्रान्सलेट|ट्रांस्लेट")
# Whisper sometimes hears the request as "Converted into English." That only
# counts when it starts its own sentence, so "it was converted into English"
# stays dictation.
CONVERTED = _alt("converted|translated|converting|translating|converts|translates")
OBJECT = _alt("it|this|that|everything|all|इट|दिस|दैट|इसे|इसको|इस|को|ये|यह|ise|isse|isko|ye|yeh|is|ko")
INTO = _alt("in|into|to|इन|इनटू|इंटू|टू|intu")
POSTPOSITION = _alt("में|मे|मैं|mein|me|main|mai|mei")
DO = _alt("करो|कर|दो|दीजिए|दीजिये|दें|करें|कीजिए|कीजिये|करिए|करिये|करना|लिखो|लिख|लिखिए|लिखिये|लिखें|"
          "बदलो|बदल|बदलें|प्लीज|प्लीज़|karo|kar|do|dijiye|kijiye|karna|likho|likh|likhiye|badlo|badal|please")
PLEASE = _alt("please|प्लीज|प्लीज़")

# (pattern, must start a sentence). Each pattern matches the *end* of the
# phrase, written as normalised words separated by single spaces.
TRIGGERS = [
    # "convert into English", "translate it to English", "कन्वर्ट इनटू इंग्लिश"
    (re.compile(rf"(?:^| )((?:{PLEASE} )?{CONVERT}(?: {OBJECT})?(?: {INTO}){{0,2}} {ENGLISH}(?: {PLEASE})?)$"),
     False),
    # "Converted into English."
    (re.compile(rf"(?:^| )({CONVERTED}(?: {OBJECT})?(?: {INTO}){{1,2}} {ENGLISH}(?: {PLEASE})?)$"), True),
    # "write it in English", "put this into English"
    (re.compile(rf"(?:^| )((?:make|put|write|type|say) {OBJECT} {INTO} {ENGLISH}(?: {PLEASE})?)$"), False),
    # "इसे इंग्लिश में कन्वर्ट करो", "अंग्रेज़ी में लिखो", "English mein likh do"
    (re.compile(rf"(?:^| )((?:{OBJECT} ){{0,2}}{ENGLISH} {POSTPOSITION}(?: {CONVERT})?(?: {DO}){{1,3}})$"),
     False),
]
_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
_REQUEST_VERBS = {"convert", "translate", "change", "write", "type", "put", "make", "turn", "say"}


def _trigger_words(words: str, extra: list[str]) -> list[tuple[int, bool]]:
    """Candidate requests at the end of ``words``: (word count, must start a sentence)."""
    found = []
    for pattern, sentence_start in TRIGGERS:
        if m := pattern.search(words):
            found.append((m.group(1).count(" ") + 1, sentence_start))
    for phrase in extra:
        p = textproc.normalize_words(phrase)
        if p and (words == p or words.endswith(" " + p)):
            found.append((p.count(" ") + 1, False))
    return found


def find_trigger(text: str, extra: list[str] | None = None) -> int:
    """Index in ``text`` where a trailing "convert into English" starts, or -1."""
    words: list[str] = []
    owner: list[int] = []  # start of the original token each word came from
    for m in re.finditer(r"\S+", text):
        for w in textproc.normalize_words(m.group()).split():
            words.append(w)
            owner.append(m.start())
    for n, sentence_start in _trigger_words(" ".join(words), extra or []):
        cut = owner[len(words) - n]
        before = text[:cut].rstrip()
        if not sentence_start or not before or before[-1] in ".!?।,;:":
            return cut
    return -1


def _trim(text: str) -> str:
    return text.rstrip(" \t,;:-–—")


def _finish_sentence(text: str) -> str:
    text = _trim(text)
    return text + "." if text and text[-1].isalnum() else text


def strip_request(text: str, extra: list[str] | None = None) -> str:
    """Remove the spoken request from the English version of a phrase."""
    cut = find_trigger(text, extra)
    if cut >= 0:
        return _trim(text[:cut])
    # Forced-English decoding words the request its own way ("Change it to English.")
    sentences = _SENTENCE_END.split(text)
    last = set(textproc.normalize_words(sentences[-1]).split())
    if len(sentences) > 1 and "english" in last and last & _REQUEST_VERBS:
        return _trim(" ".join(sentences[:-1]))
    return text


@dataclass
class Heard:
    text: str  # what to type ("" when the phrase was only the request)
    language: str  # language of ``text`` (Hinglish counts as "hi")
    to_english: bool  # the phrase ended with an "into English" request
    raw: Transcript
    spoken: str = ""  # the cleaned transcript in the script Whisper wrote it in


def to_english(transcriber, audio: np.ndarray, cfg: Config, vad_filter: bool = False,
               english: Transcript | None = None, fixer=None, hindi: str = "", recent: str = "") -> str:
    """The phrase in English. ``english``: an English reading of it we already
    have; ``hindi``: what was heard in Hindi, for the fixer."""
    t = english or transcriber.transcribe(audio, prompt="", vad_filter=vad_filter, language="en")
    rough = strip_request(textproc.clean(t.text, fillers=cfg.behavior.remove_fillers),
                          cfg.behavior.english_triggers)
    log.info("in English (%.2fs): %r", t.elapsed, rough)
    text = rough
    if fixer is not None and hindi:
        text = fixer.to_english(hindi, rough, recent) or rough
    return _finish_sentence(text)


def _fix(fixer, text: str, recent: str) -> str:
    return fixer.fix(text, recent) if fixer is not None and text else text


def recognize(transcriber, audio: np.ndarray, cfg: Config, prompt: str = "",
              vad_filter: bool = False, fixer=None, recent: str = "") -> Heard | None:
    """Transcribe a phrase; None if it was silence or noise.

    ``cfg.behavior.output`` decides what Hindi speech becomes: Hinglish
    (English letters), Hindi script, or an English translation. ``fixer``
    (optional) fixes misheard words, judging by ``recent``: the text typed
    before this phrase.
    """
    output = cfg.behavior.output
    # Without the fixer, English mode reads everything as English (Hindi speech
    # read as English comes out translated). With it, Hindi is read as Hindi
    # first and the fixer writes the English from both readings.
    forced = "en" if output == "english" and fixer is None else None
    t = transcriber.transcribe(audio, prompt=prompt, vad_filter=vad_filter, language=forced)
    log.info("%.1fs of speech -> %.2fs [%s]: %r", t.duration, t.elapsed, t.language, t.text)
    text = textproc.clean(t.text, fillers=cfg.behavior.remove_fillers)
    if not text or textproc.is_hallucination(text, t.no_speech_prob, t.avg_logprob):
        if t.text:
            log.info("ignored (probably not speech): %r", t.text)
        return None

    # Whisper often labels Hindi mixed with English words as English, and
    # reading Hindi speech as English translates it. Read it as Hindi too (in
    # English mode only with the fixer, which then writes the English from both).
    english_reading = None
    if ((output != "english" or fixer is not None) and t.language == "en" and not cfg.stt.language
            and "hi" in cfg.stt.languages):
        hindi = transcriber.transcribe(audio, prompt=prompt, vad_filter=vad_filter, language="hi")
        if really_hindi(hindi, t):
            log.info("labelled English but it's Hindi (%.2fs): %r", hindi.elapsed, hindi.text)
            english_reading, t = t, hindi
            text = textproc.clean(t.text, fillers=cfg.behavior.remove_fillers)
        else:
            log.info("English confirmed (%.2fs; as Hindi: %r)", hindi.elapsed, hindi.text)

    if (fixer is not None and cfg.behavior.voice_commands
            and commands.parse(text, cfg.commands, cfg.sites) is not None):
        return Heard(text, t.language, False, t, text)  # a command: run it as heard, at once

    if output == "english":  # type English; just drop a spoken "convert into English"
        if t.language != "en":  # Hindi speech, read as Hindi (only with the fixer)
            cut = find_trigger(text, cfg.behavior.english_triggers)
            asked = cut >= 0
            hindi = _trim(text[:cut]) if asked else text
            if not hindi:
                return Heard("", "en", True, t, text)
            english = to_english(transcriber, audio, cfg, vad_filter, english_reading, fixer, hindi, recent)
            return Heard(english, "en", asked, t, text)
        rest = strip_request(text, cfg.behavior.english_triggers)
        asked = rest != text
        rest = _fix(fixer, rest, recent)
        return Heard(_finish_sentence(rest) if asked and rest else rest, "en", asked, t, text)

    cut = find_trigger(text, cfg.behavior.english_triggers)
    if cut < 0:
        if t.language == "en":
            return Heard(_fix(fixer, text, recent), "en", False, t, text)
        return Heard(_as_output(text, t.language, output), t.language, False, t, text)
    rest = _trim(text[:cut])
    if not rest:  # only the request: the caller converts the previous phrase
        return Heard("", t.language, True, t, text)
    if t.language == "en":
        return Heard(_finish_sentence(_fix(fixer, rest, recent)), "en", True, t, text)
    english = to_english(transcriber, audio, cfg, vad_filter, english_reading, fixer, rest, recent)
    if not english:
        log.warning("couldn't get an English version; typing it as spoken")
        return Heard(_as_output(rest, t.language, output), t.language, True, t, text)
    return Heard(english, "en", True, t, text)


HINDI_SHARE = 0.2  # this share of everyday Hindi words (है, मेरा, का, ...) means Hindi


def really_hindi(hindi: Transcript, english: Transcript) -> bool:
    """Whisper labelled a phrase English. Given the same audio read as Hindi
    and as English, was it Hindi after all?

    Told to write Hindi, Whisper still writes real English speech in English
    letters, or spells it out in Hindi letters ("सिलेक तोल") with less
    confidence than its English reading. Real Hindi speech comes out as Hindi
    words, read more confidently than the English (which is a translation).
    """
    if not has_devanagari(hindi.text):
        return False
    common, total = count_hindi_words(hindi.text)
    if common and common >= HINDI_SHARE * total:
        return True
    return hindi.avg_logprob > english.avg_logprob


def _as_output(text: str, language: str, output: str) -> str:
    if output == "hinglish" and language != "en":
        return romanize(text)
    return text

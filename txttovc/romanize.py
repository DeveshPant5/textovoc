"""Hindi in Devanagari -> Hinglish in English letters, the way people chat.

    मैं कल आऊँगा, तुम कहाँ हो?  ->  Main kal aaunga, tum kahan ho?

Rule-based: each letter gets its usual chat spelling, the silent inherent "a"
is dropped (कल -> kal, समझना -> samajhna), long vowels are doubled only in a
word's first syllable (आज -> aaj, हमारा -> hamara), and very common words use
their usual spelling (में -> mein, नहीं -> nahi).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

VIRAMA, NUKTA = "्", "़"
NASALS = {"ँ", "ं"}  # chandrabindu, anusvara
VISARGA = "ः"

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j",
    "झ": "jh", "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh",
    "म": "m", "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v", "श": "sh", "ष": "sh",
    "स": "s", "ह": "h",
}
WITH_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f", "य": "y"}
VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e",
    "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e", "ऎ": "e", "ऒ": "o",
}
MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai",
    "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e", "ॆ": "e", "ॊ": "o",
}
DIGITS = {chr(0x966 + i): str(i) for i in range(10)}
LABIALS = {"p", "ph", "b", "bh", "m", "f"}

# Common words whose usual chat spelling the rules wouldn't produce.
WORDS = {
    "में": "mein", "नहीं": "nahi", "नहि": "nahi", "हूँ": "hoon", "हूं": "hoon", "क्यों": "kyun",
    "क्यूँ": "kyun", "क्यूं": "kyun", "क्योंकि": "kyunki", "यह": "yeh", "वह": "woh", "वो": "wo",
    "माँ": "maa", "मां": "maa", "हां": "haan", "हाँ": "haan", "वाला": "wala", "वाली": "wali",
    "वाले": "wale", "वहाँ": "wahan", "वहां": "wahan", "तुम्हें": "tumhe", "उन्हें": "unhe",
    "हमें": "hume", "इन्हें": "inhe", "चाहिए": "chahiye", "चाहिये": "chahiye", "ज़रूर": "zaroor",
    "जरूर": "zaroor", "ज़्यादा": "zyada", "ज्यादा": "zyada", "सवाल": "sawal", "जवाब": "jawab",
    "वैसे": "waise", "वक़्त": "waqt", "वक्त": "waqt", "बहुत": "bahut", "रहा": "raha",
    "कहाँ": "kahan", "कहां": "kahan", "यहाँ": "yahan", "यहां": "yahan", "जहाँ": "jahan",
    "मुँह": "muh", "भाई": "bhai", "दिया": "diya", "किया": "kiya", "लिया": "liya", "गया": "gaya",
    "पिया": "piya", "हुआ": "hua", "हुई": "hui", "हुए": "hue", "कुछ": "kuch", "सच": "sach",
    "यार": "yaar", "प्यार": "pyaar", "अभी": "abhi", "कभी": "kabhi", "सभी": "sabhi",
    "शुक्रिया": "shukriya", "धन्यवाद": "dhanyavaad", "ठीक": "theek", "मुझे": "mujhe",
    "हम": "hum", "पहले": "pehle", "कहना": "kehna", "रहना": "rehna", "बहन": "behen",
    # English words Whisper writes in Devanagari when you mix languages
    "फोन": "phone", "फ़ोन": "phone", "ऑफिस": "office", "ऑफ़िस": "office", "मीटिंग": "meeting",
    "कॉल": "call", "मैसेज": "message", "टाइम": "time", "ओके": "ok", "सॉरी": "sorry",
    "थैंक्स": "thanks", "थैंक": "thank", "प्लीज": "please", "प्लीज़": "please", "वीडियो": "video",
    "फोटो": "photo", "फ़ोटो": "photo", "गुड": "good", "नाइट": "night", "मॉर्निंग": "morning",
    "लव": "love", "बाय": "bye", "हेलो": "hello", "हैलो": "hello", "हाय": "hi", "बर्थडे": "birthday",
    "हैप्पी": "happy", "कॉलेज": "college", "स्कूल": "school", "क्लास": "class", "ट्रेन": "train",
    "टिकट": "ticket", "होटल": "hotel", "डॉक्टर": "doctor", "ऑनलाइन": "online", "वेट": "wait",
    "ब्रो": "bro", "डन": "done", "ऑर्डर": "order", "लिंक": "link", "प्रोजेक्ट": "project",
    "लैपटॉप": "laptop", "कंप्यूटर": "computer", "मोबाइल": "mobile", "इंटरनेट": "internet",
    "व्हाट्सएप": "WhatsApp", "यूट्यूब": "YouTube", "गूगल": "Google", "फिल्म": "film",
    "फ़िल्म": "film", "फ्री": "free", "फ़्री": "free", "फ्रेंड": "friend", "फ़्रेंड": "friend",
    "फैमिली": "family", "फ़ैमिली": "family", "ऑफर": "offer", "ऑफ़र": "offer",
    # studies
    "क्वेश्चन": "question", "क्वेशन": "question", "आंसर": "answer", "इक्वेशन": "equation",
    "एक्वेशन": "equation", "डिफरेंशियल": "differential", "डिफेरेंशियल": "differential",
    "डिफेरेंशल": "differential", "डिफरेंशल": "differential", "डिफ्रेंशियल": "differential",
    "इंटीग्रेशन": "integration", "सॉल्व": "solve", "सॉल्व्ड": "solved", "प्रॉब्लम": "problem",
    "प्रॉब्लेम": "problem", "एग्जाम": "exam", "एक्जाम": "exam", "टेस्ट": "test",
    "असाइनमेंट": "assignment", "चैप्टर": "chapter", "सिलेबस": "syllabus", "नोट": "note",
    "लेक्चर": "lecture", "टीचर": "teacher", "मैम": "ma'am", "मैथ्स": "maths", "मैथ": "math",
    "फिजिक्स": "physics", "केमिस्ट्री": "chemistry", "सेमेस्टर": "semester", "मार्क": "mark",
    "रिजल्ट": "result", "प्रैक्टिस": "practice", "टॉपिक": "topic", "फॉर्मूला": "formula",
    "मेथड": "method", "एग्जांपल": "example", "एग्जाम्पल": "example", "पेपर": "paper",
    "बुक": "book", "डाउट": "doubt", "कॉन्सेप्ट": "concept", "बेसिक": "basic", "लेवल": "level",
    "पॉइंट": "point", "नंबर": "number", "ग्राफ": "graph", "फंक्शन": "function",
    "मैट्रिक्स": "matrix", "इंजीनियरिंग": "engineering", "यूनिवर्सिटी": "university",
    "हॉस्टल": "hostel", "इंटरव्यू": "interview", "जॉब": "job", "इंटर्नशिप": "internship",
    "कंपनी": "company", "प्लेसमेंट": "placement", "पीडीई": "PDE", "ओडीई": "ODE",
    "पीडीएफ": "PDF",
    # tech
    "कोड": "code", "कोडिंग": "coding", "ऐप": "app", "एप": "app", "सॉफ्टवेयर": "software",
    "कीबोर्ड": "keyboard", "स्क्रीन": "screen", "फाइल": "file", "फोल्डर": "folder",
    "डाउनलोड": "download", "अपलोड": "upload", "अपडेट": "update", "इंस्टॉल": "install",
    "पासवर्ड": "password", "ईमेल": "email", "वेबसाइट": "website", "डेटा": "data", "डाटा": "data",
    "एरर": "error", "बग": "bug", "क्रोम": "Chrome", "सर्वर": "server", "चार्ज": "charge",
    "चार्जर": "charger", "बैटरी": "battery", "वाईफाई": "WiFi", "स्टेटस": "status",
    "ग्रुप": "group", "चैट": "chat", "रिप्लाई": "reply", "सेंड": "send", "शेयर": "share",
    "पोस्ट": "post", "रील": "reel", "स्टोरी": "story", "इंस्टाग्राम": "Instagram",
    # everyday
    "एक्चुअली": "actually", "बेसिकली": "basically", "सीरियसली": "seriously", "रियली": "really",
    "एग्जैक्टली": "exactly", "श्योर": "sure", "प्लान": "plan", "पार्टी": "party",
    "वीकेंड": "weekend", "बिजी": "busy", "टेंशन": "tension", "आइडिया": "idea", "चांस": "chance",
    "हेल्प": "help", "रूम": "room", "मार्केट": "market", "शॉप": "shop", "अकाउंट": "account",
    "पेमेंट": "payment", "डिलीवरी": "delivery", "एड्रेस": "address", "लोकेशन": "location",
    "वीक": "week", "मंथ": "month", "मिनट": "minute", "सेकंड": "second", "मूवी": "movie",
    "सीरीज": "series", "एपिसोड": "episode", "गेम": "game", "मैच": "match", "क्रिकेट": "cricket",
    "जिम": "gym", "गिफ्ट": "gift", "केक": "cake", "डिनर": "dinner", "लंच": "lunch",
    "ब्रेकफास्ट": "breakfast", "कॉफी": "coffee", "वेलकम": "welcome", "बेस्ट": "best",
    "नाइस": "nice", "कूल": "cool", "ऑसम": "awesome", "फाइन": "fine", "मूड": "mood",
    "लाइफ": "life", "फील": "feel", "मिस": "miss", "कॉन्टैक्ट": "contact", "नॉर्मल": "normal",
    "सिंपल": "simple", "डिफरेंट": "different", "इंपॉर्टेंट": "important", "सिस्टम": "system",
    "प्रोसेस": "process", "स्टार्ट": "start", "फिनिश": "finish", "कंप्लीट": "complete",
    "रेडी": "ready", "चेंज": "change", "चेक": "check", "कन्फर्म": "confirm", "कैंसल": "cancel",
    "पिक": "pick", "ड्रॉप": "drop", "ट्रैफिक": "traffic", "स्टेशन": "station",
    "एयरपोर्ट": "airport", "फ्लाइट": "flight", "टेलीग्राम": "Telegram", "आईफोन": "iPhone",
    "इंग्लिश": "English", "हिंदी": "Hindi", "हिंग्लिश": "Hinglish",
}

# Everyday Hindi words. Finding them in what Whisper wrote means the speech
# really was Hindi, not English written in Hindi letters. Left out: words that
# English also makes (से "say", की "key", इस "is", हर "her", ही "he", बस "bus",
# और "or", दी/दे "the", आई "I", ये "yeah", जो "Joe", सब "sub", मिल "meal", काम "calm").
COMMON_HINDI = set("""
    है हैं था थी थे हो होगा होगी होंगे हूँ हूं होता होती होते
    मैं मेरा मेरी मेरे मुझे मुझको तू तुम तुम्हारा तुम्हारी तुम्हारे तुम्हें तेरा तेरी तेरे तुझे
    आप आपका आपकी आपके आपको हम हमारा हमारी हमारे हमें वह वो उसका उसकी उसके उसे
    उसको उन्हें उनका उनकी इसका इसकी इसके इसे इसको कोई कुछ सबको खुद अपना अपनी अपने
    में को का के ने पर तक साथ लिए बारे वाला वाली वाले
    नहीं मत क्या क्यों कैसे कैसा कैसी कहाँ कहां कब कौन कितना कितनी कितने
    कर करो करना करता करती करते किया करेगा करेगी करूँगा करूंगा करने करके करें
    रहा रही रहे रह गया गई गए दिया लिया जा जाओ जाना जाता जाती जाएगा आओ आना आया आता
    चल चलो देख देखो देखा बता बताओ बोल बोलो सकता सकती सकते चाहिए लगेगा लगता लगा मिला
    भी अभी अब फिर बहुत थोड़ा थोड़ी ज्यादा यहाँ यहां वहाँ वहां आज कल जब तब अगर लेकिन क्योंकि
    मतलब अच्छा अच्छी ठीक हाँ हां जी यार भाई सही पता बात घर
    नमस्ते नमस्कार धन्यवाद शुक्रिया
""".split())

# Whisper spells the same word in several ways (फ़ाइल / फाइल, डिफरेंशियल / डिफ़रेन्शियल):
# look words up with those small differences ignored.
_FOLD = str.maketrans({"\u093c": None,  # nukta
                       "ॉ": "ो", "ऑ": "ओ", "ॅ": "े", "ऍ": "ए", "ँ": "ं",
                       "ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ"})
_HALF_NASAL = re.compile("[नमणङञ]्(?=[क-ह])")  # न्श -> ंश


def _key(word: str) -> str:
    word = unicodedata.normalize("NFC", word)  # NFC splits ज़ into ज + nukta
    return _HALF_NASAL.sub("ं", word).translate(_FOLD)


LOOKUP: dict[str, str] = {}
for _k, _v in WORDS.items():
    LOOKUP.setdefault(_key(_k), _v)
_HINDI_KEYS = {_key(w) for w in COMMON_HINDI}


def _known(word: str) -> str | None:
    """The dictionary spelling of a word, including English plurals (प्रॉब्लम्स -> problems)."""
    key = _key(word)
    if key in LOOKUP:
        return LOOKUP[key]
    stems = []
    if key.endswith("्स"):
        stems.append(key[:-2])  # नोट्स
    elif key.endswith("ंस"):  # क्वेश्चन्स, प्रॉब्लम्स (the half न/म was folded to ं)
        stems += [key[:-2] + "न", key[:-2] + "म"]
    for stem in stems:
        if (english := LOOKUP.get(stem)) and english.isascii() and english.islower():
            return english + "s"
    return None

_DEVANAGARI_WORD = re.compile(r"[ऀ-ॣॱ-ॿ]+")


@dataclass
class _Unit:
    cons: str | None  # None for an independent vowel
    vowel: str  # "a" may be the silent inherent vowel; "" = none
    inherent: bool = False
    virama: bool = False
    independent: bool = False
    nasal: bool = False
    visarga: bool = False


def _parse(word: str) -> list[_Unit] | None:
    units: list[_Unit] = []
    i = 0
    while i < len(word):
        ch = word[i]
        if ch == "ज" and word[i + 1:i + 3] == VIRAMA + "ञ":  # ज्ञ is said "gy"
            units.append(_Unit("gy", "a", inherent=True))
            i += 3
        elif ch in CONSONANTS:
            cons = CONSONANTS[ch]
            if word[i + 1:i + 2] == NUKTA:
                cons = WITH_NUKTA.get(ch, cons)
                i += 1
            units.append(_Unit(cons, "a", inherent=True))
            i += 1
        elif ch in VOWELS:
            units.append(_Unit(None, VOWELS[ch], independent=True))
            i += 1
            continue
        elif ch == "ॐ":
            units.append(_Unit(None, "om", independent=True))
            i += 1
            continue
        elif ch in NASALS and units:
            units[-1].nasal = True
            i += 1
            continue
        elif ch == VISARGA and units:
            units[-1].visarga = True
            i += 1
            continue
        else:
            return None  # something we don't understand: leave the word alone
        # a consonant was added: its vowel sign, if any
        nxt = word[i:i + 1]
        if nxt == VIRAMA:
            units[-1].vowel, units[-1].inherent, units[-1].virama = "", False, True
            i += 1
        elif nxt in MATRAS:
            units[-1].vowel, units[-1].inherent = MATRAS[nxt], False
            i += 1
    return units


def _has_vowel(u: _Unit) -> bool:
    return bool(u.vowel)


def _word(word: str) -> str:
    if known := _known(word):
        return known
    units = _parse(word)
    if not units:
        return word
    n = len(units)

    # The inherent "a" is silent at the end of a word (कल -> kal), except after
    # a cluster ending in r/y/v (मित्र -> mitra, सत्य -> satya).
    last = units[-1]
    if n > 1 and last.inherent and not last.nasal:
        if not (units[-2].virama and last.cons in ("r", "y", "v")):
            last.vowel = ""
    # ...and between a vowel and a consonant+vowel (समझना -> samajhna), right to left.
    for i in range(n - 2, 0, -1):
        u = units[i]
        if u.inherent and u.vowel == "a" and not u.nasal:
            prev, nxt = units[i - 1], units[i + 1]
            if _has_vowel(prev) and nxt.cons and _has_vowel(nxt):
                u.vowel = ""

    vowel_units = [i for i, u in enumerate(units) if _has_vowel(u)]
    first = vowel_units[0] if vowel_units else -1
    one_syllable = len(vowel_units) == 1

    out = []
    for i, u in enumerate(units):
        v = u.vowel
        word_final = i == n - 1
        prev_vowel = i > 0 and _has_vowel(units[i - 1])
        if v == "aa":
            if u.independent and i == 0:
                pass  # आज -> aaj, आया -> aaya
            elif word_final:
                v = "aa" if one_syllable and u.nasal else "a"  # था -> tha, करना -> karna
            elif not one_syllable:
                v = "a"  # खाना -> khana, जाओ -> jao; but काम -> kaam
        elif v == "ee":
            v = "ee" if i == first and not word_final else "i"  # ठीक -> theek, पानी -> pani
        elif v == "oo":
            v = "oo" if i == first and not word_final else "u"  # दूर -> door, मिलूँगा -> milunga
        if u.independent and prev_vowel:
            if u.vowel == "ee":
                v = "yi"  # गई -> gayi
            elif u.vowel == "e":
                v = "ye"  # लिए -> liye
        piece = (u.cons or "") + v
        if u.nasal:
            nxt = units[i + 1] if i + 1 < n else None
            if nxt is None or nxt.cons != "n":  # मैंने -> maine
                piece += "m" if nxt is not None and nxt.cons in LABIALS else "n"
        if u.visarga:
            piece += "h"
        out.append(piece)
    text = "".join(out)
    return text.replace("chchh", "cch").replace("chch", "cch")  # अच्छा -> accha


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_WORD.search(text))


def count_hindi_words(text: str) -> tuple[int, int]:
    """(everyday Hindi words, all words) in ``text``."""
    words = re.findall(r"[ऀ-ॣॱ-ॿ]+|[^\W\d_]+", unicodedata.normalize("NFC", text))
    return sum(_key(w) in _HINDI_KEYS for w in words), len(words)


def romanize(text: str) -> str:
    """Devanagari words -> English letters; anything else is kept as it is."""
    if not has_devanagari(text):
        return text
    text = unicodedata.normalize("NFC", text)
    text = _DEVANAGARI_WORD.sub(lambda m: _word(m.group()), text)
    text = text.replace("॥", ".").replace("।", ".")
    text = "".join(DIGITS.get(ch, ch) for ch in text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([.!?])\1+", r"\1", text)
    # Sentence case, as Whisper writes English
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text.strip()

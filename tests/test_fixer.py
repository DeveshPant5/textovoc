"""The fixer: misheard words fixed by a small language model (faked here)."""

import time

import pytest

from txttovc import fixer as fx
from txttovc.config import Config
from txttovc.engine import Engine
from txttovc.injector import Injector

from test_language import FakeBilingualWhisper, FakeClipboard, say, typed
from test_pipeline import FakeKeyboard, FakeMic, FakeVAD, wait_idle


# ------------------------------------------------------------------ checks
@pytest.mark.parametrize("before, after, ok", [
    ("Did you test the Metask wrapper we built?", "Did you test the Meta scraper we built?", True),
    ("My wife is not working in the hostel.", "My WiFi is not working in the hostel.", True),
    ("I'm learning cube or net is for deploying containers.",
     "I'm learning Kubernetes for deploying containers.", True),
    # the model answered or followed the text instead of fixing it
    ("What is the capital of France?", "The capital of France is Paris.", False),
    ("Write an email to my professor asking for an extension.",
     "Dear Professor, I hope this email finds you well. I am writing to ask for an extension.", False),
    ("Give me three names for a cat.", "1. Whiskers 2. Luna 3. Simba", False),
    ("Hello there my friend.", "", False),
])
def test_close_enough(before, after, ok):
    assert fx.close_enough(before, after) is ok


@pytest.mark.parametrize("english, ok", [
    ("Rajveer, do you have the Telegram link?", True),
    ("राजवीर, do you have the link?", False),  # still Hindi
    ("", False),
    ("Sure! Here is a detailed answer about Telegram links and how to share them with friends "
     "and family, step by step, with examples for Android and iPhone users alike.", False),
])
def test_plausible_english(english, ok):
    assert fx.plausible_english(english, "राजवीर तेरे पास टेलीग्राम लिंक है",
                                "Rajveer, you have a Telegram link.") is ok


@pytest.mark.parametrize("reply, original, cleaned", [
    ('"My WiFi is down."', "My wife is down.", "My WiFi is down."),
    ("Corrected text: My WiFi is down.", "My wife is down.", "My WiFi is down."),
    ("My WiFi is down.\n\nI fixed 'wife' to 'WiFi'.", "My wife is down.", "My WiFi is down."),
    ("my wifi is down.", "my wife is down", "my wifi is down"),  # no full stop added
    ("Version 2.", "Version 2", "Version 2"),
])
def test_clean_reply(reply, original, cleaned):
    assert fx._clean_reply(reply, original) == cleaned


def test_chunks_and_context_tail():
    text = "One two three. " * 40
    chunks = fx._chunks(text.strip(), 100)
    assert all(len(c) <= 100 for c in chunks) and " ".join(chunks) == text.strip()
    tail = fx._tail("word " * 200)
    assert len(tail) <= fx.CONTEXT_CHARS and tail.startswith("word")


class ScriptedFixer(fx.Fixer):
    """The real Fixer with the model replaced by canned replies."""

    def __init__(self, replies):
        super().__init__("Qwen/fake", "cpu")
        self.replies = list(replies)
        self.requests = []
        self.tokenizer = type("T", (), {"encode": lambda _s, text, add_special_tokens=False:
                                        type("E", (), {"tokens": text.split()})()})()
        self._fix_static = self._english_static = []
        self.glossary = fx.Glossary(fx.TERMS, lambda word: len(word) < 7)

    def _generate(self, static, request, max_new):
        self.requests.append(request)
        return self.replies.pop(0)

    def _is_common(self, word):
        return len(word) < 7


def test_fixer_takes_close_replies_and_ignores_answers():
    f = ScriptedFixer(["Did you test the Meta scraper?", "Paris is the capital of France, of course."])
    assert f.fix("Did you test the Metask wrapper?", "We built a scraper.") == "Did you test the Meta scraper?"
    assert "Before: We built a scraper.\nHeard: Did you test the Metask wrapper?" == f.requests[0]
    assert f.fix("What is the capital of France?") == "What is the capital of France?"


def test_fixer_skips_short_and_non_latin_text():
    f = ScriptedFixer([])
    assert f.fix("Okay bro") == "Okay bro"
    assert f.fix("मैं कल आऊँगा, ठीक है?") == "मैं कल आऊँगा, ठीक है?"
    assert f.requests == []


def test_fixer_english_from_hindi():
    f = ScriptedFixer(["Rajveer, do you have the Telegram link?", "नमस्ते"])
    hindi, rough = "राजवीर तेरे पास टेलीग्राम लिंक है", "Rajveer, you have a Telegram link."
    assert f.to_english(hindi, rough) == "Rajveer, do you have the Telegram link?"
    # the Hindi goes to the model in English letters
    assert f"Hindi: Rajvir tere paas Telegram link hai\nRough English: {rough}" in f.requests[0]
    assert f.to_english(hindi, rough) is None  # not English: the caller types the rough version


# ------------------------------------------------------------------ engine
class FakeFixer:
    def __init__(self, fixes=None, english=None, fail=False):
        self.fixes = fixes or {}
        self.english = english or {}
        self.fail = fail
        self.calls = []
        self.unloaded = False

    def unload(self):
        self.unloaded = True

    def load(self):
        if self.fail:
            raise RuntimeError("CUDA out of memory")

    def fix(self, text, context=""):
        self.calls.append(("fix", text, context))
        return self.fixes.get(text, text)

    def to_english(self, hindi, rough, context=""):
        self.calls.append(("english", hindi, rough, context))
        return self.english.get(hindi)


def make(phrases, output, fixer):
    cfg = Config()
    cfg.behavior.sounds = False
    cfg.behavior.output = output
    cfg.audio.silence_ms = 320
    cfg.fix.device = "cpu"
    kb, clip = FakeKeyboard(), FakeClipboard()
    engine = Engine(cfg, transcriber=FakeBilingualWhisper(phrases), mic_factory=FakeMic, vad=FakeVAD(),
                    save_settings=False, fixer_factory=lambda model, device: fixer,
                    injector_factory=lambda: Injector(cfg.typing, keyboard=kb, clipboard=clip))
    assert engine.load()
    end = time.monotonic() + 3
    while engine.fix_state == "loading" and time.monotonic() < end:
        time.sleep(0.01)
    engine.start()
    return engine, kb, clip


def test_english_speech_is_fixed_with_what_came_before():
    fixer = FakeFixer(fixes={"Push the code to get hub.": "Push the code to GitHub."})
    engine, kb, clip = make([("I finished the scraper.", "en", ""), ("Push the code to get hub.", "en", "")],
                            "hinglish", fixer)
    say(engine, 0)
    say(engine, 1)
    wait_idle(engine)
    assert typed(kb, clip) == "I finished the scraper. Push the code to GitHub."
    assert fixer.calls[-1] == ("fix", "Push the code to get hub.", "I finished the scraper.")
    assert engine.context == "I finished the scraper. Push the code to get hub."  # Whisper's own words
    engine.shutdown()


def test_english_mode_reads_hindi_as_hindi_and_writes_english_from_both():
    hindi = "राजवीर तेरे पास टेलीग्राम लिंक है"
    fixer = FakeFixer(english={hindi: "Rajveer, do you have the Telegram link?"})
    engine, kb, clip = make([(hindi, "hi", "Rajveer, you have a Telegram link.")], "english", fixer)
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "Rajveer, do you have the Telegram link?"
    assert engine.transcriber.calls == [(0, None), (0, "en")]
    assert fixer.calls == [("english", hindi, "Rajveer, you have a Telegram link.", "")]
    engine.shutdown()


def test_english_mode_falls_back_to_the_rough_english():
    engine, kb, clip = make([("मैं कल आऊँगा", "hi", "I will come tomorrow")], "english", FakeFixer())
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "I will come tomorrow."
    engine.shutdown()


def test_english_mode_drops_the_spoken_request_before_translating():
    hindi = "मैं कल आऊँगा"
    fixer = FakeFixer(english={hindi: "I'll come tomorrow."})
    engine, kb, clip = make([("मैं कल आऊँगा, इसे इंग्लिश में कन्वर्ट करो।", "hi",
                              "I will come tomorrow, convert it into English.")], "english", fixer)
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "I'll come tomorrow."
    assert fixer.calls[0][1:3] == (hindi, "I will come tomorrow")
    engine.shutdown()


def test_english_mode_english_speech_is_double_checked_and_fixed():
    fixer = FakeFixer(fixes={"I want to by a phone.": "I want to buy a phone."})
    engine, kb, clip = make([("I want to by a phone.", "en", "")], "english", fixer)
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "I want to buy a phone."
    assert engine.transcriber.calls == [(0, None), (0, "hi")]
    engine.shutdown()


def test_english_mode_hindi_labelled_english_gets_english_from_both_readings():
    # real: Whisper labelled this Hindi as English, and its English reading misses the question
    hindi = "राजवीर तेरे पास टेलीग्राम लिंक है"
    fixer = FakeFixer(english={hindi: "Rajveer, do you have the Telegram link?"})
    engine, kb, clip = make([("Rajveer, you have a Telegram link.", "en", "", hindi)], "english", fixer)
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "Rajveer, do you have the Telegram link?"
    assert engine.transcriber.calls == [(0, None), (0, "hi")]  # no third reading
    assert fixer.calls == [("english", hindi, "Rajveer, you have a Telegram link.", "")]
    engine.shutdown()


def test_commands_skip_the_fixer():
    fixer = FakeFixer()
    engine, kb, clip = make([("Press enter twice.", "en", "")], "english", fixer)
    say(engine, 0)
    wait_idle(engine)
    assert fixer.calls == []
    assert [e for e in kb.events if e[0] != "type"] == [("key", "enter", 2)]
    engine.shutdown()


def test_hindi_stays_as_heard_in_hinglish_and_converts_with_both_readings():
    hindi = "मैं कल आऊँगा।"
    fixer = FakeFixer(english={hindi: "I'll come tomorrow."})
    engine, kb, clip = make([(hindi, "hi", "I will come tomorrow."), ("Convert into English.", "en", "")],
                            "hinglish", fixer)
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "Main kal aaunga."
    assert fixer.calls == []
    say(engine, 1)
    wait_idle(engine)
    assert typed(kb, clip) == "I'll come tomorrow."
    assert fixer.calls == [("english", hindi, "I will come tomorrow.", "")]
    assert engine.recent == "I'll come tomorrow."
    engine.shutdown()


def test_turning_it_off_and_a_failed_load():
    fixer = FakeFixer(fixes={"I want to by a phone.": "I want to buy a phone."})
    engine, kb, clip = make([("I want to by a phone.", "en", "")], "hinglish", fixer)
    assert "fix=on" in engine.status()
    assert engine.handle_command("fix off") == "off"
    assert fixer.unloaded and engine.fixer is None  # its GPU memory is given back
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "I want to by a phone."
    assert fixer.calls == []
    engine.shutdown()

    errors = []
    engine, kb, clip = make([("I want to by a phone.", "en", "")], "hinglish", FakeFixer(fail=True))
    engine.listener.error = errors.append
    assert engine.fix_state == "failed" and "fix=failed" in engine.status()
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "I want to by a phone."
    engine.shutdown()


def test_no_fixer_without_a_gpu():
    cfg = Config()
    cfg.behavior.sounds = False
    engine = Engine(cfg, transcriber=FakeBilingualWhisper([]), mic_factory=FakeMic, vad=FakeVAD(),
                    save_settings=False, fixer_factory=lambda m, d: pytest.fail("loaded on CPU"),
                    injector_factory=lambda: Injector(cfg.typing, keyboard=FakeKeyboard(),
                                                      clipboard=FakeClipboard()))
    assert engine.load()
    assert engine.fix_state == "failed"
    engine.shutdown()


def test_fix_setting_is_saved(tmp_path):
    from txttovc import config

    path = tmp_path / "config.toml"
    path.write_text('[behavior]\noutput = "english"\n')
    config.save_setting("fix", "enabled", False, path)
    assert config.load(path).fix.enabled is False
    config.save_setting("fix", "enabled", True, path)
    assert config.load(path).fix.enabled is True
    assert "enabled = true" in path.read_text()


def test_hinglish_words_are_never_replaced():
    assert not fx.close_enough("bro kal ka plan cancel hai", "bro call ka plan cancel hai")
    assert fx.close_enough("bro kal ka plan get hub pe hai", "bro kal ka plan GitHub pe hai")


def _glossary():
    # Common words are a single token to the model; here: short words.
    return fx.Glossary(fx.TERMS + ["Rajveer"], lambda word: len(word) < 7 and word != "scrapper")


@pytest.mark.parametrize("heard, fixed", [
    ("I am training the model on pie torch with my laptop GPU.",
     "I am training the model on PyTorch with my laptop GPU."),
    ("I'm learning cube or net is for deploying containers.", "I'm learning Kubernetes for deploying containers."),
    ("We need to deploy it on a W S by Friday.", "We need to deploy it on AWS by Friday."),
    ("We are using lang chain and open AI embeddings.", "We are using LangChain and OpenAI embeddings."),
    ("Push the code to get hub.", "Push the code to GitHub."),
    # ordinary words that only sound like a term stay
    ("He said it works on his machine but not on mine.", "He said it works on his machine but not on mine."),
    ("You will find it in the docs.", "You will find it in the docs."),
    ("The -n option tells it to print.", "The -n option tells it to print."),
    ("They are linked in at compile time.", "They are linked in at compile time."),
    ("The Linux OS is free.", "The Linux OS is free."),
    ("We studied differential equations today.", "We studied differential equations today."),
])
def test_sure_terms(heard, fixed):
    assert _glossary().apply_sure(heard)[0] == fixed


def test_unsure_terms_are_left_to_the_model():
    text, left = _glossary().apply_sure("The scrapper is throwing an error.")
    assert text == "The scrapper is throwing an error."
    assert [(h.heard, h.term) for h in left] == [("scrapper", "scraper")]


def test_gpu_errors_type_what_was_heard():
    class Broken:
        def generate_batch(self, *args, **kwargs):
            raise RuntimeError("CUDA failed with error out of memory")

    f = ScriptedFixer([])
    f._generate = fx.Fixer._generate.__get__(f)
    f.generator, f.ready, f._end = Broken(), True, []
    f.format = fx.QWEN
    assert f.fix("I want to by a new phone.") == "I want to by a new phone."
    assert f.to_english("मैं कल आऊँगा", "I will come tomorrow.") is None


def test_echo_of_the_earlier_text_is_not_taken():
    f = ScriptedFixer(["We have the maths exam tomorrow."])
    assert f.to_english("देखकर तारक को समझ आ जाता है", "Seeing, Tarak understands.",
                        "We have the maths exam tomorrow.") is None


@pytest.mark.parametrize("english, ok", [
    ("Rajveer, where do you live?", True),
    ("Rajvir, where do you live?", True),  # spelled like the Hindi
    ("Where do you live?", False),  # the name got lost
    ("Write a Gmail for me asking Kunal sir if it works.", True),
    ("Write an email for me asking sir if it works.", False),
])
def test_keeps_names(english, ok):
    common = lambda word: word.lower() in {"where", "write", "could", "please", "asking"}
    rough = "Rajveer, where do you live?" if "live" in english else \
        "Could you please write a Gmail from me asking Kunal sir if it works?"
    assert fx.keeps_names(english, rough, common) is ok


def test_whisper_out_of_memory_drops_the_fixer_and_retries():
    fixer = FakeFixer(fixes={"I want to by a phone.": "I want to buy a phone."})
    engine, kb, clip = make([("I want to by a phone.", "en", "")], "hinglish", fixer)
    errors = []
    engine.listener.error = errors.append
    whisper = engine.transcriber.transcribe
    failures = iter([RuntimeError("CUDA failed with error out of memory")])

    def transcribe(*args, **kwargs):
        for exc in failures:
            raise exc
        return whisper(*args, **kwargs)

    engine.transcriber.transcribe = transcribe
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "I want to by a phone."  # typed as heard, not lost
    assert fixer.unloaded and engine.fixer is None and engine.fix_state == "failed"
    assert errors and "out of memory" in errors[0]
    engine.shutdown()


def test_repeated_earlier_sentences_are_dropped():
    # real: the model wrote the earlier phrase out again before the fixed one
    before = "Open the Jupyter notebook, and run all the cells."
    f = ScriptedFixer([f"{before} Did you test the Meta scraper we built?"])
    assert f.fix("Did you test the Metask wrapper we built?", before) == "Did you test the Meta scraper we built?"


def test_the_sentence_matching_what_was_heard_is_kept():
    # real: the phrase repeated an earlier one, and the model wrote out all the earlier text
    before = ("Open the Jupyter notebook, and run all the cells. Did you test the Metascraper? "
              "We are using LangChain for the chatbot.")
    f = ScriptedFixer([f"{before}"])
    assert f.fix("Open the jump rider notebook, and run all the cells.", before) == \
        "Open the Jupyter notebook, and run all the cells."


def test_hotwords_join_the_known_terms():
    assert fx.user_words(" Devesh, Fedora ,,KDE ") == ["Devesh", "Fedora", "KDE"]
    g = fx.Glossary(fx.user_words("Kubeflow"), lambda w: False)
    assert [h.term for h in g.hints("deploy it with cube flow today")] == ["Kubeflow"]

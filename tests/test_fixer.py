"""The fixer: misheard words fixed by a small language model (faked here)."""

import pytest

from txttovc import fixer as fx


# ------------------------------------------------------------------ checks
@pytest.mark.parametrize("reply, original, cleaned", [
    ('"My WiFi is down."', "My wife is down.", "My WiFi is down."),
    ("Corrected text: My WiFi is down.", "My wife is down.", "My WiFi is down."),
    ("My WiFi is down.\n\nI fixed 'wife' to 'WiFi'.", "My wife is down.", "My WiFi is down."),
    ("my wifi is down.", "my wife is down", "my wifi is down"),  # no full stop added
    ("Version 2.", "Version 2", "Version 2"),
])
def test_clean_reply(reply, original, cleaned):
    assert fx._clean_reply(reply, original) == cleaned


class ScriptedFixer(fx.Fixer):
    """The real Fixer with the model replaced by canned replies."""

    def __init__(self, replies):
        super().__init__("Qwen/fake", "cpu")
        self.replies = list(replies)
        self.requests = []
        self.tokenizer = type("T", (), {"encode": lambda _s, text, add_special_tokens=False:
                                        type("E", (), {"tokens": text.split()})()})()
        self._fix_static = []

    def _generate(self, static, request, max_new):
        self.requests.append(request)
        return self.replies.pop(0)


def test_fixer_skips_short_and_non_latin_text():
    f = ScriptedFixer([])
    assert f.fix("Okay bro") == "Okay bro"
    assert f.fix("मैं कल आऊँगा, ठीक है?") == "मैं कल आऊँगा, ठीक है?"
    assert f.requests == []

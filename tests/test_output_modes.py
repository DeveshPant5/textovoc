"""Type in: Hinglish (English letters), हिंदी (Hindi script) or English."""

import pytest

from txttovc import commands, config
from txttovc.commands import Special
from txttovc.romanize import romanize

from test_language import make, say, typed
from test_pipeline import wait_idle


@pytest.mark.parametrize("hindi, hinglish", [
    ("मैं कल आऊँगा, तुम कहाँ हो?", "Main kal aaunga, tum kahan ho?"),
    ("क्या हाल है भाई? सब ठीक?", "Kya haal hai bhai? Sab theek?"),
    ("मुझे समझ नहीं आया कि तुम क्या कहना चाहते हो।", "Mujhe samajh nahi aaya ki tum kya kehna chahte ho."),
    ("अच्छा ठीक है, मैं थोड़ी देर में फोन करता हूँ।", "Accha theek hai, main thodi der mein phone karta hoon."),
    ("मेरी माँ ने खाना बना दिया है।", "Meri maa ne khana bana diya hai."),
    ("बच्चे स्कूल गए हैं और मैं अपना काम कर रहा हूँ।",
     "Bacche school gaye hain aur main apna kaam kar raha hoon."),
    ("आपको मेरी बात समझ में आई?", "Aapko meri baat samajh mein aayi?"),
    ("मैंने तुम्हें दो बार कॉल किया।", "Maine tumhe do baar call kiya."),
    ("मैं जाऊँगा और खाना खाऊँगा।", "Main jaunga aur khana khaunga."),
    ("कमरा साफ़ करना है।", "Kamra saaf karna hai."),
    ("उन्होंने ३ किताबें खरीदीं।", "Unhone 3 kitaben kharidin."),
    ("Meeting कल है", "Meeting kal hai"),  # Latin words are left alone
    ("Hello there.", "Hello there."),
])
def test_romanize(hindi, hinglish):
    assert romanize(hindi) == hinglish


@pytest.mark.parametrize("hindi, hinglish", [
    # real dictation: English words that Whisper wrote in Devanagari come back as English
    ("देखकर तरको डिफेरेंशल एक्वेशन समा जाता है तो अच्छा है",
     "Dekhkar tarko differential equation sama jata hai to accha hai"),
    ("मैंने डिफ़रेन्शियल इक्वेशंस के प्रॉब्लम्स कर लिए", "Maine differential equations ke problems kar liye"),
    ("मुझे पाँच क्वेश्चन्स सॉल्व करने हैं, फ़ाइल भेज दो", "Mujhe paanch questions solve karne hain, file bhej do"),
    ("कल एग्ज़ाम है और मेरे नोट्स नहीं मिल रहे", "Kal exam hai aur mere notes nahi mil rahe"),
    ("व्हाट्सएप पर पीडीएफ भेजो", "WhatsApp par PDF bhejo"),
])
def test_english_loanwords(hindi, hinglish):
    assert romanize(hindi) == hinglish


def test_word_list_spellings_do_not_clash():
    # spellings that differ only by nukta, ि/ी, ॉ/ो or half न must not map to different words
    from txttovc.romanize import LOOKUP, WORDS, _key
    assert {k: v for k, v in WORDS.items() if LOOKUP[_key(k)] != v} == {}


def test_hinglish_is_the_default_and_types_english_letters():
    assert config.Config().behavior.output == "hinglish"
    engine, kb, clip = make([("मैं कल आऊँगा।", "hi", "I will come tomorrow.")], output="hinglish")
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "Main kal aaunga."
    assert clip.pasted == []  # plain letters are typed, not pasted
    assert engine.context == "मैं कल आऊँगा।"  # Whisper's context stays in Hindi script
    engine.shutdown()


def test_hinglish_can_still_be_converted_to_english():
    engine, kb, clip = make([
        ("मैं कल आऊँगा।", "hi", "I will come tomorrow."),
        ("Convert into English.", "en", ""),
    ], output="hinglish")
    say(engine, 0)
    say(engine, 1)
    wait_idle(engine)
    assert typed(kb, clip) == "I will come tomorrow."
    engine.shutdown()


def test_english_mode_translates_everything():
    engine, kb, clip = make([
        ("मैं कल आऊँगा।", "hi", "I will come tomorrow."),
        ("Where are you?", "en", ""),
    ], output="english")
    say(engine, 0)
    say(engine, 1)
    wait_idle(engine)
    assert typed(kb, clip) == "I will come tomorrow. Where are you?"
    assert all(lang == "en" for _, lang in engine.transcriber.calls)
    engine.shutdown()


def test_hindi_mode_types_hindi_script():
    engine, kb, clip = make([("मैं कल आऊँगा।", "hi", "I will come tomorrow.")], output="hindi")
    say(engine, 0)
    wait_idle(engine)
    assert typed(kb, clip) == "मैं कल आऊँगा।"
    engine.shutdown()


@pytest.mark.parametrize("said, output", [
    ("English mode.", "english"),
    ("Type in Hindi.", "hindi"),
    ("Switch to Hinglish", "hinglish"),
    ("हिंदी मोड", "hindi"),
    ("इंग्लिश मोड।", "english"),
])
def test_voice_switch_commands(said, output):
    assert commands.parse(said) == [Special(f"output:{output}")]


def test_switching_by_voice_and_by_socket():
    engine, kb, clip = make([("English mode.", "en", ""), ("मैं कल आऊँगा।", "hi", "I will come tomorrow.")],
                            output="hinglish")
    seen = []
    engine.listener.output_changed = seen.append
    say(engine, 0)
    say(engine, 1)
    wait_idle(engine)
    assert seen == ["english"]
    assert typed(kb, clip) == "I will come tomorrow."
    assert engine.handle_command("output hindi") == "hindi"
    assert engine.handle_command("output") == "hindi"
    assert "unknown" in engine.handle_command("output french")
    assert "output=hindi" in engine.status()
    engine.shutdown()


def test_save_setting_keeps_comments(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('# my settings\n[behavior]\noutput = "hinglish"   # what Hindi becomes\nmode = "live"\n')
    config.save_setting("behavior", "output", "english", path)
    text = path.read_text()
    assert 'output = "english"   # what Hindi becomes' in text
    assert "# my settings" in text and 'mode = "live"' in text
    assert config.load(path).behavior.output == "english"
    # older config without the line: it gets added to [behavior]
    path.write_text('[behavior]\nmode = "batch"\n')
    config.save_setting("behavior", "output", "hindi", path)
    cfg = config.load(path)
    assert cfg.behavior.output == "hindi" and cfg.behavior.mode == "batch"

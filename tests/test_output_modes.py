"""Type in: Hinglish (English letters), हिंदी (Hindi script) or English."""

import pytest

from txttovc.romanize import romanize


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

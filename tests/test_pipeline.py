"""Segmenter and Engine tests with fake audio, a fake Whisper and a fake keyboard."""

import numpy as np

from txttovc.audio import FRAME
from txttovc.vad import Segmenter

SPEECH = np.full(FRAME, 0.1, np.float32)
SILENCE = np.zeros(FRAME, np.float32)


# ---------------------------------------------------------------- segmenter
def feed(seg, pattern):
    """pattern: list of (prob, n_frames); returns phrases with frame counts."""
    out = []
    for prob, n in pattern:
        for _ in range(n):
            frame = SPEECH if prob >= 0.5 else SILENCE
            if (audio := seg.push(frame, prob)) is not None:
                out.append(len(audio) // FRAME)
    return out


def test_segmenter_cuts_on_pause():
    seg = Segmenter(silence_ms=320, pre_roll_ms=96, min_speech_ms=96)  # 10 frames silence, 3 pre-roll
    phrases = feed(seg, [(0.0, 20), (0.9, 30), (0.0, 12), (0.9, 15), (0.0, 12)])
    # pre-roll + speech + 7 tail frames (200 ms kept). The second phrase's pre-roll only
    # has the 2 silent frames left after the first phrase ended.
    assert phrases == [3 + 30 + 7, 2 + 15 + 7]


def test_segmenter_ignores_blips_and_flushes():
    seg = Segmenter(silence_ms=320, min_speech_ms=250, pre_roll_ms=0)
    assert feed(seg, [(0.9, 2), (0.0, 15)]) == []  # 64 ms blip < 250 ms
    feed(seg, [(0.9, 20), (0.0, 3)])
    audio = seg.flush()
    assert audio is not None and len(audio) // FRAME == 23


def test_segmenter_hysteresis_and_max_length():
    seg = Segmenter(threshold=0.5, silence_ms=320, max_phrase_s=1.0, pre_roll_ms=0, min_speech_ms=32)
    # probabilities between 0.35 and 0.5 don't end the phrase on their own
    assert feed(seg, [(0.9, 5), (0.4, 20)]) == []
    seg.reset()
    assert feed(seg, [(0.9, 40)]) == [31]  # forced cut at 1 s

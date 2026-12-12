"""Fix the words Whisper misheard, judging by what was said.

A small language model (Qwen3-1.7B, 8-bit, run on the GPU by CTranslate2 like
Whisper itself) rereads each phrase with the text typed before it:

* English speech: a word that only sounds like what was said, because of the
  accent or a name or technical word Whisper doesn't know, is replaced by the
  word that was meant ("my wife isn't working" -> "my WiFi isn't working",
  "the Metask wrapper" -> "the Meta scraper"). Nothing else changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class ChatFormat:
    """How one model family lays out a conversation."""

    system: str  # {text}
    user: str
    assistant: str  # a finished assistant turn
    reply: str  # opens the assistant turn the model writes
    end: list[str]
    bos: str = ""


QWEN = ChatFormat(
    system="<|im_start|>system\n{text}<|im_end|>\n",
    user="<|im_start|>user\n{text}<|im_end|>\n",
    assistant="<|im_start|>assistant\n{text}<|im_end|>\n",
    reply="<|im_start|>assistant\n<think>\n\n</think>\n\n",  # Qwen3: answer without thinking
    end=["<|im_end|>", "<|endoftext|>"],
)
GEMMA = ChatFormat(  # no system turn: it goes at the top of the first user turn
    system="<start_of_turn>user\n{text}\n\n",
    user="{text}<end_of_turn>\n",
    assistant="<start_of_turn>model\n{text}<end_of_turn>\n<start_of_turn>user\n",
    reply="<start_of_turn>model\n",
    end=["<end_of_turn>", "<eos>"],
    bos="<bos>",
)


def chat_format(model: str) -> ChatFormat:
    return GEMMA if "gemma" in model.lower() else QWEN


def model_path(name: str) -> Path:
    """A folder with the model, downloaded on first use."""
    if Path(name).expanduser().is_dir():
        return Path(name).expanduser()
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(name, local_files_only=True))
    except Exception:
        log.info("downloading the fixer model %s (first run only, about 1.7 GB)…", name)
        return Path(snapshot_download(name))

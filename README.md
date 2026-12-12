# txttovc: voice typing for Linux

Talk, and your words get typed into whatever window has focus: Notepad-style editors, Google, YouTube, Chrome, VS Code, terminals, anything.
It runs entirely on your laptop. Whisper runs on the RTX 3050, nothing goes to the internet, and it takes about 0.4 s per phrase.

```
mic ─► voice detector (Silero) ─► Whisper large-v3-turbo (GPU) ─► commands / cleanup ─► virtual keyboard ─► focused app
```

## Daily use

| Do this | What happens |
|---|---|
| Press **Meta+H** (the Windows key + H), or **click the mic** in the system tray | Start dictating. A small pill with a live waveform appears at the bottom of the screen. |
| Talk normally, and pause briefly between sentences | Each phrase is typed when you pause (*live* mode). |
| Press **Meta+H** or click the tray again, or say **"stop listening"** | Stop. Your last phrase is still typed. |

Tray icon colours: grey = ready, coral = listening, amber = transcribing.
Right-click the tray icon to choose what Hindi is typed as (**Type in:** Hinglish / हिंदी / English, see below), turn **Fix misheard words** on or off (see below), switch **Live** / **Batch** mode (batch types everything at once when you stop, like Claude's dictation), turn voice commands on or off, open the settings file, or quit.

From a terminal (or bound to any key or button): `txttovc toggle`, `txttovc start`, `txttovc stop`, `txttovc cancel` (stop and discard), `txttovc status`, `txttovc quit`, `txttovc output hindi` (or `hinglish` / `english`), `txttovc fix off` (or `on`).

## Voice commands

A command only runs when you say it **on its own** (pause before and after it). The same words inside a sentence are typed normally.
To type a command's words literally, start with "type …" (for example "type select all").

| Say | Does |
|---|---|
| "new line" / "new paragraph" (these also work inside a sentence) | Enter / Enter Enter |
| "press enter", "send", "submit" | Enter |
| "scratch that" | Erase the last phrase it typed |
| "backspace", "backspace three", "delete the last two words", "delete line", "clear all" | Delete text |
| "select all", "copy", "cut", "paste", "undo", "redo", "save", "find" | Ctrl+A / C / X / V / Z / Shift+Z / S / F |
| "tab", "escape", "space", "go up three", "page down", "go to top", "end of line" | Keys and navigation |
| "press control shift T", "press alt F4", "press F5" | Any key combination |
| "search for best laptops 2026" | Search in the browser's address bar |
| "search YouTube for lofi music" | Opens YouTube search results |
| "open YouTube" / "open github" / "go to example dot com" | Opens the site in the current tab |
| "new tab", "close tab", "next tab", "go back", "refresh", "switch window", "full screen" | Browser and window control |
| "play" / "pause", "next song", "volume up", "mute" | Media keys (they work for YouTube too) |
| "Hinglish mode" / "Hindi mode" / "English mode" (also "हिंदी मोड", "type in English") | Change what Hindi is typed as |
| "stop listening" | Stop dictation |

Filler words ("um", "uh") are removed automatically. You can add your own commands and sites in the settings file.

## Hindi and English

Right-click the tray mic and pick **Type in:**

| Choice | You say "मैं कल आऊँगा, तुम कहाँ हो?" and it types |
|---|---|
| **Hinglish** (the default) | `Main kal aaunga, tum kahan ho?` |
| **हिंदी** | `मैं कल आऊँगा, तुम कहाँ हो?` (pasted, so it works in WhatsApp too) |
| **English** | `I will come tomorrow, where are you?` |

The choice is saved and kept after a restart. English speech is always typed as English.
You can also switch by saying **"Hinglish mode"**, **"Hindi mode"** or **"English mode"** on its own, or with `txttovc output hinglish` in a terminal. The overlay shows the current choice ("Listening · Hinglish").

Hinglish spelling is worked out by rules plus a list of common words (`main`, `nahi`, `hoon`, `kyun`, `phone`, …), so a rare word can come out spelled oddly.

Whisper sometimes labels Hindi with English words mixed in as English, and reading Hindi as English translates it. So in Hinglish and हिंदी, a phrase Whisper calls English is also read as Hindi, and typed as Hindi if it really was Hindi. Because of this check, English phrases take about half a second longer.

In Hinglish or हिंदी, you can still get **English** for one phrase by ending it with a request:

| Say | Result |
|---|---|
| "मैं कल आऊँगा, **convert into English**" | `I will come tomorrow.` |
| "मैं कल आऊँगा, **इसे इंग्लिश में कन्वर्ट करो**" | `I will come tomorrow.` |
| "मैं कल आऊँगा, **English mein likho**" / "**अंग्रेज़ी में लिखो**" / "**translate to English**" | `I will come tomorrow.` |
| "मैं कल आऊँगा।" *(pause)* "**convert into English**" | The phrase it just typed is replaced by `I will come tomorrow.` |

Your own wording goes in `english_triggers` in the settings file, for example `english_triggers = ["english please"]`.
Whisper re-reads the same audio in English, but that's only a rough word-by-word guess. With **Fix misheard words** on (below), the English is written from both readings, the Hindi words and the guess, so it comes out as a real sentence.

## Fix misheard words

Whisper writes what it *hears*. With an accent, or with a name or technical word it doesn't know, that's sometimes a different word that sounds the same: "my **wife** isn't working" for *WiFi*, "I want to **by** a phone" for *buy*, "**pie torch**" for *PyTorch*, "**cube or net is**" for *Kubernetes*. A small AI model (Qwen3‑1.7B) on your GPU rereads each phrase, along with what you said just before it, and puts back the word you meant.

- **English speech:** only misheard words change. Your wording, grammar, slang and Hinglish (`kal`, `yaar`, …) stay as you said them. A change is kept only when the new word sounds like what Whisper heard, so it can't rewrite your sentence, answer a question you dictated, or "write the email" you asked for.
- **Tech and study words:** a built-in list (PyTorch, LangChain, Jupyter, GitHub, AWS, Firebase, LeetCode, differential equation, …, plus your `[stt] hotwords`) is matched by sound. When several heard words together sound and look just like one of them ("lang chain", "a W S", "get hub"), it's put in directly; looser matches are passed to the model as suggestions.
- **English mode with Hindi speech:** the phrase is also read as Hindi, and the model writes the English from both readings instead of typing Whisper's word-by-word guess: "Sir has said assignment has to submit till Monday" becomes `Sir has said the assignment has to be submitted by Monday.` If its version drops a name or looks wrong, Whisper's guess is typed instead. The model is small, so it improves the English more often than not but isn't a full translator.
- Hindi typed as Hinglish or हिंदी is not changed.

Turn it on or off from the tray menu (**Fix misheard words**), with `txttovc fix on` / `txttovc fix off`, or with `[fix] enabled` in the settings file. It loads a few seconds after Whisper; until then phrases are typed as heard. It uses about 2.2 GB of GPU memory (Whisper uses 1.1 GB of the 4 GB card) and adds about 0.25 s per phrase. English mode also reads each phrase in Hindi, which adds about another half second. The model is downloaded once (1.7 GB). If it can't load, or the GPU runs out of memory later, txttovc says so and goes back to typing what Whisper hears; Whisper always gets the GPU first.

Names Whisper never gets right still belong in `[stt] hotwords`. Whisper then hears them right the first time.

## Settings

`~/.config/txttovc/config.toml` (tray menu → *Open settings file*). Restart txttovc after editing it. Useful settings:

- `[stt] hotwords = "Devesh, Fedora, Flutter"`: names and jargon Whisper should spell correctly.
- `[stt] languages = ["hi", "en"]`: the languages to detect between; the first is preferred. To always use one language, set `language = "hi"` (or `"en"`).
- `[behavior] output = "hinglish"`: what Hindi is typed as (`hinglish`, `hindi` or `english`); the tray's *Type in* choice changes this line.
- `[fix] enabled = true`: fix misheard words (see above); the tray's *Fix misheard words* changes this line.
- `[behavior] mode = "batch"`: type everything at once when you stop.
- `[audio] silence_ms = 700`: how long a pause ends a phrase. Raise it if your sentences get split.
- `[shortcut] action = "hold"`: talk only while holding the shortcut.
- `[typing] key_delay_ms = 5`: raise it to 10–15 if some app drops characters.
- `[behavior] voice_wake = true`: keeps the mic on while paused, so saying "start listening" works.

## Starting dictation without the keyboard

**EarPods centre button** (no extra setup): System Settings → Keyboard → Shortcuts.
1. Open *Media Controller* and remove **Media Play** from "Play/Pause media playback".
2. Open *Voice typing (txttovc)* → "Start / stop dictation" → add a custom shortcut, then press the EarPods button.

**Razer mouse side button**: System Settings → Mouse → *Configure Extra Buttons…* → set a side button to **Meta+H**.

**Hardware button read directly** (optional, and it allows hold-to-talk with the EarPods button). This gives txttovc read access to *only* the EarPods:
```bash
echo 'KERNEL=="event*", SUBSYSTEM=="input", ATTRS{name}=="Apple, Inc. EarPods", TAG+="uaccess"' \
  | sudo tee /etc/udev/rules.d/70-txttovc-earpods.rules
sudo udevadm control --reload && sudo udevadm trigger
```
Then put this in the settings file: `[hotkey] device = "EarPods"`, `key = "KEY_PLAYPAUSE"`, `action = "toggle"` (or `"hold"`), `grab = true`.
With `grab = true`, music players stop seeing the button, but the EarPods volume buttons keep working.

## Setup (already done on this laptop)

```bash
pip install --user uv
cd ~/Desktop/txttovc
uv sync                    # Python 3.12 + faster-whisper + CUDA cuBLAS
.venv/bin/txttovc install  # `txttovc` command, app-menu entries, autostart at login, default settings
txttovc run                # or log out and back in, or start "Voice Typing" from the app menu
```
`txttovc install --no-autostart` skips autostart, and `txttovc uninstall` removes everything `install` added (your settings are kept).
The Whisper model (about 1.6 GB) downloads on first use and then works offline.

## Checks and troubleshooting

| Command | Checks |
|---|---|
| `txttovc test-typing` | Click into a text box within 4 s; it types a symbol test line and a Hindi/emoji line. |
| `txttovc test-mic` | Live mic level and what the speech detector hears. |
| `txttovc devices` | Microphones, and input devices readable for `[hotkey]`. |
| `txttovc transcribe file.wav --live` | Shows exactly what would be typed or run for a recording (`--no-fix` to see Whisper's own words). |
| `txttovc run --no-gui -v` | Runs in the terminal with detailed logs. |

- **Log file:** `~/.local/state/txttovc/txttovc.log`.
- **Nothing gets typed:** run `txttovc test-typing`. If it says "no permission to use /dev/uinput", run `echo 'KERNEL=="uinput", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/60-uinput.rules` and reboot.
- **Wrong symbols get typed:** the virtual keyboard assumes the **US** keyboard layout, which is the one this laptop uses.
- **Background noise gets typed:** raise `[audio] vad_threshold` to 0.6–0.7.
- **A word got "fixed" wrongly:** the log shows each change (`fixed (0.4s): ...`). Turn fixing off for that conversation from the tray, and add the word to `[stt] hotwords`.
- **GPU problems:** set `[stt] device = "cpu"` (it then uses the smaller `small` model, which is slower and less accurate).
- **Ctrl+V doesn't paste in a terminal:** that's expected. txttovc pastes with Shift+Insert, which works in terminals too.

## Code map

| File | Role |
|---|---|
| `txttovc/engine.py` | Pipeline and threads: mic → VAD → Whisper → actions |
| `txttovc/audio.py` / `vad.py` | Mic capture (16 kHz frames) / Silero speech detection and phrase cutting |
| `txttovc/stt.py` | faster-whisper (GPU, CPU fallback, offline) |
| `txttovc/textproc.py` | Cleanup: fillers, invented "Thank you." phrases, "new line", spacing |
| `txttovc/translate.py` | Hindi/English: the *Type in* choice, the "convert into English" request and the English re-read |
| `txttovc/romanize.py` | Hindi script → Hinglish (English letters) |
| `txttovc/fixer.py` | Small language model that fixes misheard words and writes English from Hindi; the sound-alike check on its changes |
| `txttovc/commands.py` | Voice command grammar |
| `txttovc/injector.py` / `keys.py` | `/dev/uinput` virtual keyboard, clipboard paste, US key map |
| `txttovc/gui.py` | Tray icon, waveform overlay, wiring |
| `txttovc/kde_shortcut.py` | Meta+H via KDE kglobalaccel (press and release) |
| `txttovc/hotkey.py` | Optional EarPods or mouse button through evdev |
| `txttovc/control.py` | Unix socket behind `txttovc toggle` and the other commands |

Tests: `uv run pytest`

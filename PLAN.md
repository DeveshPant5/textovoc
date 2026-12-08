# txttovc: system-wide voice typing for Linux (KDE Wayland)

> **Status (2026-12-07):** all phases are built. See [README.md](README.md) for usage. This file is the original design.

Speak, and the text gets typed into whichever window has focus: Notepad-style editors, Google, YouTube search, terminals, anything.
Everything runs **locally**. No cloud, no internet needed after the model downloads.

---

## 1. What this machine has (checked 2026-12-07)

| Item | Value | What it means for the design |
|---|---|---|
| Desktop | KDE Plasma 6.7.5, **Wayland** | `xdotool` won't work. Text has to go in through the kernel (`/dev/uinput`). |
| `/dev/uinput` | ACL gives user `devesh` rw | We can create a virtual keyboard **without root or sudo**. |
| Keyboard layout | `us` | Mapping characters to keycodes is simple. |
| GPU | RTX 3050 Laptop, 4 GB (about 78 MB in use) | Whisper can run on CUDA, with fast, accurate transcription. |
| CPU / RAM | i5-12500H (16 threads) / 15 GB | A CPU fallback is workable with smaller models. |
| Mic | Apple EarPods (USB, default source), PipeWire | Good. The EarPods inline button shows up as an input device (`event16`). |
| Mouse | Razer DeathAdder Essential (has side buttons) | A side button can toggle dictation. |
| Python | 3.14 (system) | Use **Python 3.12 via `uv`**, because ML wheels (ctranslate2, onnxruntime) may not exist for 3.14 yet. |
| Clipboard | `wl-copy` / `wl-paste` installed | Used to paste non-ASCII text (Hindi, emoji, etc.). |

---

## 2. Architecture

```
 ┌─────────┐   16 kHz mono   ┌──────────┐ speech  ┌──────────────┐  text  ┌───────────────┐        ┌───────────────┐
 │  Mic    │ ──────────────► │   VAD    │ ──────► │  STT engine  │ ─────► │ Post-processor│ ─────► │   Injector    │ ──► focused app
 │(sound-  │   audio frames  │ (Silero) │ chunks  │faster-whisper│        │ commands,     │ keys / │ uinput typing │
 │ device) │                 │          │         │  CUDA        │        │ filters       │ text   │ or clip-paste │
 └─────────┘                 └──────────┘         └──────────────┘        └───────────────┘        └───────────────┘
                                   ▲
        ┌──────────────────────────┴───────────────────────────┐
        │ Control: listening ON/OFF                            │
        │  • tray icon (click)       • `txttovc toggle` CLI     │
        │  • KDE global shortcut → EarPods button / mouse side  │
        │  • voice: "stop listening" / "start listening"        │
        └──────────────────────────────────────────────────────┘
```

**Flow:** you speak a phrase and pause (about 0.6 s). The VAD cuts that phrase out, Whisper transcribes it, and the text gets typed into the active window. Target latency is **under 1 s** from when you stop talking to when the text appears.

### Key technical decisions

| Concern | Choice | Why / alternatives |
|---|---|---|
| Speech-to-text | **faster-whisper**, model `large-v3-turbo`, `compute_type="int8_float16"` on CUDA | Best accuracy for the speed, and it fits in about 2 GB of VRAM. Fallbacks: `distil-large-v3` or `small.en` (GPU or CPU int8). Vosk only if you need true word-by-word streaming, and its accuracy is lower. |
| Voice activity detection | **Silero VAD** (ONNX, already shipped with faster-whisper) | Decides where phrases start and end, and stops Whisper from inventing text during silence. `webrtcvad` is a lightweight fallback. |
| Typing text | **Virtual keyboard through `/dev/uinput` (`python-evdev`)** | Works on Wayland, XWayland, terminals, browsers, everything, with no compositor support needed. `wtype` is not reliable on KWin, and `xdotool` is X11-only. |
| Non-ASCII text | **`wl-copy` + virtual Ctrl+V** (save and restore the clipboard) | uinput can only press keys that exist on the US layout, so Hindi, emoji, etc. get pasted instead. |
| On/off control | Tray icon + Unix-socket CLI bound to KDE shortcuts | Needs no extra permissions. True **hold-to-talk** needs raw evdev access (`input` group), which is optional, see Phase 6. |
| Autostart | `~/.config/autostart/txttovc.desktop` | It runs inside the graphical session, so it can reach Wayland, the clipboard and the tray. A systemd user service would need extra environment wiring. |

---

## 3. Project layout

```
txttovc/
├── pyproject.toml            # uv project, Python 3.12
├── config.example.toml       # copied to ~/.config/txttovc/config.toml
├── txttovc/
│   ├── __main__.py           # CLI: `txttovc run | toggle | start | stop | status`
│   ├── config.py             # load TOML config with defaults
│   ├── audio.py              # mic capture (sounddevice → queue of 512-sample frames)
│   ├── vad.py                # Silero VAD → yields complete utterances (numpy arrays)
│   ├── stt.py                # faster-whisper wrapper, loads model once, transcribe(audio) → str
│   ├── postprocess.py        # hallucination filter, spacing/capitalisation between phrases
│   ├── commands.py           # voice-command grammar → key actions
│   ├── injector.py           # UInputTyper (char → keycode+shift), ClipboardPaster, send_combo()
│   ├── control.py            # Unix socket server (daemon) + client (CLI)
│   ├── tray.py               # PyQt6 QSystemTrayIcon: idle / listening / processing states
│   └── daemon.py             # wires the pipeline together with threads
├── packaging/
│   └── txttovc.desktop       # autostart entry
└── tests/
    ├── test_commands.py
    ├── test_postprocess.py
    └── test_injector_map.py
```

**Threads in the daemon:** (1) the audio callback pushes frames onto a queue, (2) the VAD and segmenter pull frames and push utterances, (3) the STT worker transcribes and post-processes, then calls the injector, (4) the Qt main thread runs the tray and the socket server. Queues connect the threads, so a slow transcription never drops audio.

---

## 4. Build phases

Each phase ends with something you can test. **Phase 3 is already usable day to day.**

### Phase 0: Environment (about 30 min)
- Install `uv`: `curl -LsSf https://astral.sh/uv/install.sh | sh` (or `pip install --user uv`).
- `uv init`, then `uv python pin 3.12`, then `uv add faster-whisper sounddevice numpy evdev PyQt6`.
- CUDA runtime for ctranslate2: `uv add nvidia-cublas-cu12 nvidia-cudnn-cu12` (match the versions your installed ctranslate2 asks for), and add their `lib/` directories to `LD_LIBRARY_PATH` in the launcher.
- System packages, if missing: `sudo dnf install portaudio wl-clipboard`.
- **Done when:** `python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"` prints `1`.

### Phase 1: Speech-to-text spike (about 1 h)
- Script: record 5 s from the default mic, transcribe with faster-whisper, print text and timing.
- Try `large-v3-turbo` against `small.en` and note accuracy and latency on your voice and accent.
- **Done when:** a 5 s clip transcribes correctly in under about 0.5 s on GPU.

### Phase 2: Text injector (about 2 h)
- `UInputTyper`: create one virtual keyboard at startup and keep it alive (KWin needs a moment to register a new device). Map every printable US-layout ASCII character to `(KEY_x, needs_shift)`. Leave about 5–8 ms between keys.
- `ClipboardPaster`: `wl-paste` (save), `wl-copy text`, Ctrl+V, then restore the old clipboard after about 300 ms.
- Rule: pure ASCII gets typed, anything else gets pasted.
- `send_combo("ctrl+l")`, `send_key("enter")`, and so on, for commands.
- **Done when:** a test string with symbols (`Hello, world! "quotes" @#$% 123`) appears correctly in Kate, Firefox's address bar, a YouTube search box, Konsole and LibreOffice.

### Phase 3: Continuous dictation, the MVP (about 3 h)
- `audio.py` → `vad.py` → `stt.py` → `injector.py`, all wired in `daemon.py`.
- VAD settings: speech threshold 0.5, end the phrase after **600 ms** of silence, drop clips under 250 ms, force a cut at 20 s.
- Spacing: add a leading space between consecutive phrases unless the previous text ended in a newline.
- Whisper settings: `vad_filter=False` (we already did VAD), `condition_on_previous_text=False`, `no_speech_threshold=0.6`, `beam_size=1` for speed (try 5 if accuracy suffers).
- **Done when:** you run `uv run txttovc run`, talk, and sentences appear in whatever window you click into.

### Phase 4: Control without the keyboard (about 3 h)
- `control.py`: daemon listens on `$XDG_RUNTIME_DIR/txttovc.sock`, and `txttovc toggle|start|stop|status` sends one-line commands.
- `tray.py`: tray icon (grey = paused, red = listening, amber = transcribing). Left-click toggles, and the menu has Pause, Language, Quit.
- KDE bindings (System Settings → Keyboard → Shortcuts → Add New → Command → `txttovc toggle`):
  - **EarPods centre button** (`Media Play`): you first have to remove KDE's default Media Play binding for media players.
  - **Razer side button**: System Settings → Mouse → *Configure extra buttons* → map it to e.g. `Meta+F9`, then bind `Meta+F9` to `txttovc toggle`.
- Feedback: a short beep on start and stop, plus a KDE notification (`notify-send`).
- **Done when:** you can start and stop dictation without touching the keyboard.

### Phase 5: Voice commands (about 3 h)
An utterance that **as a whole** matches a command gets executed. Anything else gets typed. That keeps a sentence like "I'll press enter later" from triggering anything. Inline "new line" and "new paragraph" also work in the middle of a sentence.

| Say | Action |
|---|---|
| "new line" / "new paragraph" | `Enter` / `Enter Enter` |
| "press enter" / "submit" | `Enter` |
| "backspace" / "backspace five" | `BackSpace` ×N |
| "scratch that" / "delete that" | Erase the last inserted phrase (BackSpace × its length) |
| "delete word" | `Ctrl+BackSpace` |
| "select all" / "copy" / "paste" / "cut" / "undo" / "redo" | `Ctrl+A/C/V/X/Z/Shift+Z` |
| "tab" / "escape" / "space" | `Tab` / `Esc` / `Space` |
| "go up/down/left/right [N]" | Arrow keys ×N |
| "page up" / "page down" / "go to top" / "go to bottom" | `PgUp/PgDn/Ctrl+Home/Ctrl+End` |
| "address bar" / "new tab" / "close tab" / "next tab" / "previous tab" | `Ctrl+L` / `Ctrl+T` / `Ctrl+W` / `Ctrl+Tab` / `Ctrl+Shift+Tab` |
| "search for ⟨text⟩" | `Ctrl+L`, type the text, `Enter` |
| "stop listening" / "start listening" | Pause or resume (while paused, it only listens for "start listening") |
| "type ⟨text⟩" | Types the text literally, even if it sounds like a command |

- Keep the commands in `config.toml` so you can add your own without changing code.
- **Done when:** you can open Firefox, search YouTube and fix a typo using only your voice.

### Phase 6: Polish (as needed)
- **Hallucination filter:** drop outputs like "Thank you.", "Thanks for watching!", "you" or "." when the clip was short or quiet, and use `no_speech_prob` and `avg_logprob` thresholds.
- **Custom vocabulary:** pass `hotwords` / `initial_prompt` (names, technical terms you use often).
- **Hold-to-talk (optional):** add yourself to the `input` group (`sudo usermod -aG input devesh`, then log out and back in) so the daemon can read EarPods and mouse press and release events directly through evdev. Trade-off: any process you run can then read raw input.
- **Language:** a `language = "en"` config option, with `"hi"` for Hindi (output goes through the clipboard path automatically).
- **Autostart:** install `packaging/txttovc.desktop` into `~/.config/autostart/`.
- **Settings:** mic device, model, silence timeout, typing speed, all in `~/.config/txttovc/config.toml`.

---

## 5. Config file (example)

```toml
[audio]
device = "default"          # or part of a device name, e.g. "EarPods"
silence_ms = 600
max_utterance_s = 20

[stt]
model = "large-v3-turbo"    # fallback: "small.en"
device = "cuda"             # "cpu" fallback
compute_type = "int8_float16"
language = "en"
hotwords = ""

[typing]
key_delay_ms = 6
paste_non_ascii = true

[control]
start_listening = false     # start paused
beep = true
```

---

## 6. Risks and how to handle them

| Risk | Mitigation |
|---|---|
| ctranslate2 or onnxruntime have no Python 3.14 wheels | Pin Python 3.12 with `uv` (Phase 0). |
| CUDA libraries not found at runtime | Install the `nvidia-*-cu12` pip wheels and set `LD_LIBRARY_PATH` in the launcher. If that fails, fall back to CPU `small.en` int8. |
| KDE ignores the first keystrokes from a new uinput device | Create the device once at startup and wait about 300 ms before using it. |
| Whisper invents text during silence | VAD gating, `no_speech` thresholds and the phrase blacklist (Phase 6). |
| The EarPods button also pauses music | Remove KDE's Media Play binding, or use the mouse side button instead. |
| Terminals paste with Ctrl+Shift+V | ASCII is typed rather than pasted, so terminals still work. For non-ASCII in Konsole, detect the active window with `kdotool` (optional). |
| `/dev/uinput` permission disappears after an update | Add the udev rule `KERNEL=="uinput", TAG+="uaccess"` in `/etc/udev/rules.d/60-uinput.rules`. |
| Privacy | Fully offline. Don't dictate passwords out loud. |

---

## 7. Test checklist

- [ ] Kate / KWrite: long dictation, new lines, "scratch that"
- [ ] Firefox or Chrome: address bar, Google search, YouTube search box, comment box
- [ ] Konsole: typing a command and "press enter"
- [ ] LibreOffice Writer
- [ ] An XWayland app (e.g. an Electron app such as VS Code)
- [ ] Symbols: `@ # $ % & * ( ) " ' : ; ? !`
- [ ] Toggle from the tray, the EarPods button and the mouse side button
- [ ] Ten minutes of continuous use with no lag building up, and GPU memory stays stable

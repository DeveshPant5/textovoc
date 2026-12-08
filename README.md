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
Right-click the tray icon to choose what Hindi is typed as (**Type in:** Hinglish / हिंदी / English, see below), switch **Live** / **Batch** mode (batch types everything at once when you stop, like Claude's dictation), turn voice commands on or off, open the settings file, or quit.

From a terminal (or bound to any key or button): `txttovc toggle`, `txttovc start`, `txttovc stop`, `txttovc cancel` (stop and discard), `txttovc status`, `txttovc quit`, `txttovc output hindi` (or `hinglish` / `english`).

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

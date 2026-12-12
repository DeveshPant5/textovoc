"""txttovc command line.

    txttovc run            start the app (tray icon + overlay)       [default]
    txttovc toggle         start/stop dictation in the running app   (bind to a key)
    txttovc start|stop|cancel|status|quit
    txttovc output hinglish|hindi|english   what Hindi speech is typed as
    txttovc devices        list microphones and readable input devices
    txttovc test-mic       show mic level and speech detection live
    txttovc test-typing    type a test string into the focused window
    txttovc transcribe F   transcribe an audio file (debugging)
    txttovc install        launcher, menu entries, autostart, default config
    txttovc uninstall
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path

STATE_DIR = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "txttovc"
LOG_PATH = STATE_DIR / "txttovc.log"


def setup_logging(verbose: bool, to_file: bool = False) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if to_file:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(LOG_PATH, maxBytes=1_000_000, backupCount=2))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    for noisy in ("faster_whisper", "httpx", "httpx2", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def load_config(args):
    from . import config

    cfg = config.load(Path(args.config) if getattr(args, "config", None) else None)
    if getattr(args, "mode", None):
        cfg.behavior.mode = args.mode
    if getattr(args, "model", None):
        cfg.stt.model = args.model
    if getattr(args, "language", None) is not None:
        cfg.stt.language = args.language
    if getattr(args, "listen", False):
        cfg.behavior.start_listening = True
    if getattr(args, "output_mode", None):
        cfg.behavior.output = args.output_mode
    return cfg


# --------------------------------------------------------------------- commands
def cmd_run(args) -> int:
    from . import control

    if control.is_running():
        print("txttovc is already running. Use `txttovc toggle` to start/stop dictation.")
        return 1
    setup_logging(args.verbose, to_file=True)
    cfg = load_config(args)

    def hardware_button(engine):
        if not cfg.hotkey.device:
            return
        from .hotkey import HardwareButton

        hold = cfg.hotkey.action == "hold"
        button = HardwareButton(
            cfg.hotkey,
            on_press=engine.start if hold else engine.toggle,
            on_release=engine.stop if hold else (lambda: None),
            forward=lambda code, value: engine.injector and engine.injector.kb.forward(code, value),
        )
        button.start()

    if args.no_gui:
        return run_headless(cfg, hardware_button)
    from . import gui

    return gui.run(cfg, hardware_button)


def run_headless(cfg, hardware_button) -> int:
    import signal
    import threading

    from . import control
    from .engine import Engine, Listener

    class Console(Listener):
        def state_changed(self, state):
            print(f"[{state}]", flush=True)

        def typed(self, text, is_command):
            print(("command: " if is_command else "typed: ") + text, flush=True)

        def error(self, message):
            print("error:", message, flush=True)

    done = threading.Event()
    engine = Engine(cfg, Console())

    def handle(command):
        if command == "quit":
            done.set()
            return "bye"
        return engine.handle_command(command)

    server = control.Server(handle)
    server.start()
    signal.signal(signal.SIGINT, lambda *_: done.set())
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    if not engine.load():
        server.close()
        return 1
    hardware_button(engine)
    print("Ready. Toggle dictation with `txttovc toggle` (Ctrl+C to quit).", flush=True)
    done.wait()
    server.close()
    engine.shutdown()
    return 0


def cmd_remote(args) -> int:
    from . import control

    try:
        command = args.cmd
        if args.cmd == "output" and args.output:
            command = f"output {args.output}"
        if args.cmd == "fix" and args.state:
            command = f"fix {args.state}"
        print(control.send(command))
        return 0
    except control.NotRunning as exc:
        print(exc, file=sys.stderr)
        return 1


def cmd_devices(args) -> int:
    from .audio import input_devices

    import sounddevice as sd

    default_in = sd.default.device[0]
    print("Microphones (use part of a name as [audio] device):")
    for dev in input_devices():
        mark = "*" if dev["index"] == default_in else " "
        print(f"  {mark} {dev['name']}  ({int(dev['rate'])} Hz)")
    from .hotkey import readable_devices

    readable = readable_devices()
    print("\nInput devices readable for [hotkey]:")
    if readable:
        for path, name in readable:
            print(f"    {name}  ({path})")
    else:
        print("    none (see README: 'Hardware button')")
    return 0


def cmd_test_mic(args) -> int:
    import queue

    from .audio import Microphone, rms
    from .config import load
    from .vad import make_vad

    cfg = load()
    frames: queue.Queue = queue.Queue()
    mic = Microphone(frames.put, args.device if args.device is not None else cfg.audio.device)
    vad = make_vad()
    print(f"Speak for {args.seconds:.0f} seconds. Bar = loudness, SPEECH = what the detector hears.")
    mic.start()
    end = time.monotonic() + args.seconds
    peak = 0.0
    try:
        while time.monotonic() < end:
            frame = frames.get(timeout=2)
            level, prob = rms(frame), vad(frame)
            peak = max(peak, level)
            bar = "█" * int(min(1.0, level * 12) * 40)
            print(f"\r{bar:<40} {'SPEECH' if prob > cfg.audio.vad_threshold else '      '} {prob:4.2f}",
                  end="", flush=True)
    except queue.Empty:
        print("\nNo audio arrived from the microphone.")
        return 1
    finally:
        mic.stop()
    print(f"\nPeak level {peak:.3f}" + ("  (very quiet: if you were talking, raise the mic volume)" if peak < 0.02 else ""))
    return 0


def cmd_test_typing(args) -> int:
    setup_logging(False)
    from .config import load
    from .injector import Injector

    injector = Injector(load().typing)
    print(f"Click into a text field. Typing in {args.delay} seconds…")
    for i in range(args.delay, 0, -1):
        print(f"  {i}", flush=True)
        time.sleep(1)
    injector.insert("Hello from txttovc! Symbols: @#$%^&*()_+-=[]{};':\",./<>?`~|\\ 1234567890")
    injector.insert("\nPasted (non-English): नमस्ते, café, 👋")
    injector.close()
    print("Done. Both lines should appear exactly as printed here:\n"
          "  Hello from txttovc! Symbols: @#$%^&*()_+-=[]{};':\",./<>?`~|\\ 1234567890\n"
          "  Pasted (non-English): नमस्ते, café, 👋")
    return 0


def cmd_transcribe(args) -> int:
    setup_logging(args.verbose)
    from faster_whisper import decode_audio

    from . import commands, translate
    from .audio import FRAME
    from .stt import Transcriber
    from .vad import Segmenter, make_vad

    cfg = load_config(args)
    audio = decode_audio(args.file)
    stt = Transcriber(cfg.stt)
    stt.load()
    print(f"model {stt.model_name} on {stt.device}")
    fixer = None
    if cfg.fix.enabled and not args.no_fix:
        from .fixer import Fixer, user_words

        device = stt.device if cfg.fix.device == "auto" else cfg.fix.device
        fixer = Fixer(cfg.fix.model, device, user_words(cfg.stt.hotwords))
        fixer.load()
        print(f"fixer {cfg.fix.model} on {device}")
    if args.live:
        vad, a = make_vad(), cfg.audio
        seg = Segmenter(a.vad_threshold, a.silence_ms, a.min_speech_ms, a.max_phrase_s, a.pre_roll_ms)
        phrases = []
        for i in range(0, len(audio) - FRAME + 1, FRAME):
            frame = audio[i:i + FRAME]
            if (p := seg.push(frame, vad(frame))) is not None:
                phrases.append(p)
        if (p := seg.flush()) is not None:
            phrases.append(p)
    else:
        phrases = [audio]
    tail, context, recent, previous = "", "", "", None
    for phrase in phrases:
        heard = translate.recognize(stt, phrase, cfg, prompt=context[-200:], vad_filter=not args.live,
                                    fixer=fixer, recent=recent)
        if heard is None:
            print(f"[{len(phrase) / 16000:4.1f}s] (ignored)")
            continue
        t = heard.raw
        stamp = f"[{t.duration:4.1f}s -> {t.elapsed:.2f}s {t.language}]"
        if heard.to_english and not heard.text:
            if previous is not None and previous[1] != "en":
                english = translate.to_english(stt, previous[0], cfg, vad_filter=not args.live,
                                               fixer=fixer, hindi=previous[2], recent=previous[3])
                print(f"{stamp} convert the previous phrase  =>  {english!r}")
            else:
                print(f"{stamp} convert request, but nothing to convert")
            continue
        actions = None if heard.to_english else commands.parse(heard.text, cfg.commands, cfg.sites)
        if actions is None:
            actions = commands.dictation(heard.text, tail, cfg.behavior.spoken_punctuation)
            previous = (phrase, heard.language, heard.spoken, recent)
            context += " " + (heard.spoken or heard.text)
            recent = (recent + " " + heard.text).strip()
            tail += "".join(a.text for a in actions)
            label = "text (asked for English)" if heard.to_english else "text"
        else:
            tail, previous = "", None
            label = "command"
        print(f"{stamp} {label}: {heard.text!r}  =>  {actions}")
    return 0


def cmd_install(args) -> int:
    from . import install

    install.install(autostart=not args.no_autostart)
    return 0


def cmd_uninstall(args) -> int:
    from . import install

    install.uninstall()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="txttovc", description="Local system-wide voice typing.")
    sub = parser.add_subparsers(dest="cmd")

    run = sub.add_parser("run", help="start the app (default)")
    for p in (parser, run):
        p.add_argument("--no-gui", action="store_true", help="no tray icon / overlay")
        p.add_argument("--listen", action="store_true", help="start dictating immediately")
        p.add_argument("--mode", choices=["live", "batch"])
        p.add_argument("--model", help="Whisper model, e.g. large-v3-turbo, small.en")
        p.add_argument("--language", help='"en", "hi", ... or "" for auto-detect')
        p.add_argument("--config", help="config file (default ~/.config/txttovc/config.toml)")
        p.add_argument("-v", "--verbose", action="store_true")

    for name, help_text in (("toggle", "start/stop dictation"), ("start", "start dictation"),
                            ("stop", "stop dictation (types what was said)"),
                            ("cancel", "stop and discard what wasn't typed yet"),
                            ("status", "show the app's state"), ("quit", "close the app")):
        sub.add_parser(name, help=help_text)
    out = sub.add_parser("output", help="show or set what Hindi speech is typed as")
    out.add_argument("output", nargs="?", choices=["hinglish", "hindi", "english"])
    fix = sub.add_parser("fix", help="show or turn on/off fixing misheard words")
    fix.add_argument("state", nargs="?", choices=["on", "off"])
    sub.add_parser("devices", help="list microphones and input devices")
    tm = sub.add_parser("test-mic", help="show mic level and speech detection")
    tm.add_argument("--seconds", type=float, default=8)
    tm.add_argument("--device", help="microphone (part of its name)")
    tt = sub.add_parser("test-typing", help="type a test string into the focused window")
    tt.add_argument("--delay", type=int, default=4)
    tr = sub.add_parser("transcribe", help="transcribe an audio file")
    tr.add_argument("file")
    tr.add_argument("--live", action="store_true", help="split into phrases like live mode")
    tr.add_argument("--output", dest="output_mode", choices=["hinglish", "hindi", "english"])
    tr.add_argument("--model")
    tr.add_argument("--language")
    tr.add_argument("--no-fix", action="store_true", help="type what Whisper hears, without the fixer")
    tr.add_argument("--config")
    tr.add_argument("-v", "--verbose", action="store_true")
    ins = sub.add_parser("install", help="launcher, app-menu entries, autostart, config")
    ins.add_argument("--no-autostart", action="store_true")
    sub.add_parser("uninstall", help="remove what install added")

    args = parser.parse_args(argv)
    cmd = args.cmd or "run"
    handlers = {
        "run": cmd_run, "devices": cmd_devices, "test-mic": cmd_test_mic,
        "test-typing": cmd_test_typing, "transcribe": cmd_transcribe,
        "install": cmd_install, "uninstall": cmd_uninstall,
    }
    if cmd in ("toggle", "start", "stop", "cancel", "status", "quit", "output", "fix"):
        return cmd_remote(args)
    try:
        return handlers[cmd](args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, PermissionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

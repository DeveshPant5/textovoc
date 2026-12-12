"""Tray icon, floating waveform pill and global shortcut (PyQt6)."""

from __future__ import annotations

import logging
import math
import os
import signal
import threading
from collections import deque

from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import (QAction, QActionGroup, QColor, QCursor, QDesktopServices, QFont,
                         QFontMetrics, QGuiApplication, QIcon, QPainter, QPainterPath, QPen, QPixmap)
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from .config import CONFIG_PATH, OUTPUTS, Config, write_default
from .engine import Engine, Listener

log = logging.getLogger(__name__)

ACCENT = (217, 119, 87)  # warm coral: listening
AMBER = (232, 163, 61)  # transcribing
IDLE = (138, 138, 138)
ERROR = (217, 83, 79)


class Bridge(QObject, Listener):
    """Engine events (from worker threads) -> Qt signals (handled on the GUI thread)."""

    stateChanged = pyqtSignal(str)
    busyChanged = pyqtSignal(bool)
    levelChanged = pyqtSignal(float)
    typedText = pyqtSignal(str, bool)
    errorRaised = pyqtSignal(str)
    outputChanged = pyqtSignal(str)
    fixChanged = pyqtSignal(str)
    quitRequested = pyqtSignal()

    def output_changed(self, output):
        self.outputChanged.emit(output)

    def fix_changed(self, state):
        self.fixChanged.emit(state)

    def state_changed(self, state):
        self.stateChanged.emit(state)

    def busy_changed(self, busy):
        self.busyChanged.emit(busy)

    def level(self, value):
        self.levelChanged.emit(value)

    def typed(self, text, is_command):
        self.typedText.emit(text, is_command)

    def error(self, message):
        self.errorRaised.emit(message)


OUTPUT_TAGS = {"hinglish": "Hinglish", "hindi": "हिंदी", "english": "English"}


class Overlay(QWidget):
    """Floating pill at the bottom of the screen: live waveform while you talk."""

    W, H, BARS = 330, 46, 28

    def __init__(self, bridge: Bridge, output: str = "hinglish"):
        super().__init__()
        flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                 | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus
                 | Qt.WindowType.WindowTransparentForInput)
        if QGuiApplication.platformName() == "xcb":
            # Unmanaged window: never activated, never steals focus, placed exactly.
            flags |= Qt.WindowType.X11BypassWindowManagerHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedSize(self.W, self.H)
        self.levels: deque[float] = deque([0.0] * self.BARS, maxlen=self.BARS)
        self.target = 0.0
        self.smooth = 0.0
        self.state = "idle"
        self.busy = False
        self.message = ""
        self.output = output
        self.phase = 0.0
        self.font_label = QFont()
        self.font_label.setPointSizeF(10)
        self.anim = QTimer(self, interval=33, timeout=self._tick)
        self.hider = QTimer(self, singleShot=True, timeout=self._maybe_hide)
        bridge.stateChanged.connect(self.on_state)
        bridge.busyChanged.connect(self.on_busy)
        bridge.levelChanged.connect(self.on_level)
        bridge.typedText.connect(self.on_typed)
        bridge.outputChanged.connect(self.on_output)

    def on_output(self, output):
        self.output = output
        self.update()

    def show_now(self):
        self.hider.stop()
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        g = screen.availableGeometry()
        self.move(g.center().x() - self.W // 2, g.bottom() - self.H - 48)
        if not self.isVisible():
            self.show()
        self.anim.start()

    def _maybe_hide(self):
        if self.state != "listening" and not self.busy:
            self.hide()
            self.anim.stop()

    def on_state(self, state):
        self.state = state
        if state == "listening":
            self.message = ""
            self.levels.extend([0.0] * self.BARS)
            self.show_now()
        elif not self.busy:
            self.hider.start(700)
        self.update()

    def on_busy(self, busy):
        self.busy = busy
        if busy:
            self.show_now()
        elif self.state != "listening":
            self.hider.start(1400)
        self.update()

    def on_level(self, value):
        db = 20 * math.log10(max(value, 1e-5))
        self.target = min(1.0, max(0.0, (db + 55) / 40))

    def on_typed(self, text, is_command):
        self.message = ("⌘ " if is_command else "") + text
        if self.state != "listening":
            self.hider.start(1600)
        self.update()

    def _tick(self):
        self.smooth += (self.target - self.smooth) * (0.6 if self.target > self.smooth else 0.25)
        self.levels.append(self.smooth if self.state == "listening" else 0.0)
        self.phase += 0.033
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor(255, 255, 255, 34), 1))
        p.setBrush(QColor(30, 29, 27, 238))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        cy = self.H / 2
        listening = self.state == "listening"

        # status dot / spinner
        if listening:
            rad = 5.0 + 1.2 * math.sin(self.phase * 5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(*ACCENT, 70))
            p.drawEllipse(QPointF(22, cy), rad + 4, rad + 4)
            p.setBrush(QColor(*ACCENT))
            p.drawEllipse(QPointF(22, cy), rad, rad)
        elif self.busy:
            p.setPen(QPen(QColor(*AMBER), 2.4, cap=Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawArc(QRectF(15, cy - 7, 14, 14), int(-self.phase * 360 * 16) % (360 * 16), 260 * 16)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(*IDLE))
            p.drawEllipse(QPointF(22, cy), 4, 4)

        left, right = 40.0, self.W - 14.0
        if self.message and not listening and not self.busy:
            self._text(p, QRectF(left, 0, right - left, self.H), self.message, QColor(235, 235, 235))
            return

        # waveform
        bar_w, gap = 3.0, 2.0
        p.setPen(Qt.PenStyle.NoPen)
        for i, lvl in enumerate(self.levels):
            if listening:
                h = 3 + lvl * (self.H - 20)
                alpha = 120 + int(135 * min(1.0, 0.25 + lvl))
            else:  # gentle travelling wave while transcribing
                h = 3 + 4 * (1 + math.sin(self.phase * 6 - i * 0.45))
                alpha = 110
            x = left + i * (bar_w + gap)
            p.setBrush(QColor(255, 255, 255, alpha))
            p.drawRoundedRect(QRectF(x, cy - h / 2, bar_w, h), 1.5, 1.5)

        label_left = left + self.BARS * (bar_w + gap) + 8
        tag = OUTPUT_TAGS.get(self.output, "")
        label = f"Listening · {tag}" if listening else "Transcribing…"
        self._text(p, QRectF(label_left, 0, right - label_left, self.H), label, QColor(220, 220, 220))

    def _text(self, p, rect, text, color):
        p.setFont(self.font_label)
        p.setPen(color)
        elided = QFontMetrics(self.font_label).elidedText(text, Qt.TextElideMode.ElideLeft, int(rect.width()))
        p.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)


def mic_icon(rgb, size: int = 64) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(*rgb))
    p.drawEllipse(2, 2, size - 4, size - 4)
    s = size / 64
    p.setBrush(QColor(255, 255, 255))
    p.drawRoundedRect(QRectF(25 * s, 12 * s, 14 * s, 25 * s), 7 * s, 7 * s)
    p.setPen(QPen(QColor(255, 255, 255), 3.5 * s, cap=Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath()
    path.moveTo(19 * s, 29 * s)
    path.cubicTo(19 * s, 46 * s, 45 * s, 46 * s, 45 * s, 29 * s)
    p.drawPath(path)
    p.drawLine(QPointF(32 * s, 42 * s), QPointF(32 * s, 50 * s))
    p.drawLine(QPointF(25 * s, 51 * s), QPointF(39 * s, 51 * s))
    p.end()
    return QIcon(pm)


class Tray(QSystemTrayIcon):
    def __init__(self, engine: Engine, bridge: Bridge, cfg: Config, app: QApplication):
        self.icons = {"loading": mic_icon((90, 90, 90)), "idle": mic_icon(IDLE),
                      "listening": mic_icon(ACCENT), "busy": mic_icon(AMBER), "error": mic_icon(ERROR)}
        super().__init__(self.icons["loading"])
        self.engine = engine
        self.shortcut = ""
        self._announced = False
        self.setToolTip("Voice typing: loading speech model…")

        menu = QMenu()
        self.toggle_action = menu.addAction("Start dictation")
        self.toggle_action.triggered.connect(lambda: engine.toggle())
        menu.addSeparator()

        # What Hindi speech is typed as. Right at the top level: one right-click away.
        title = menu.addAction("Type in:")
        title.setEnabled(False)
        output_group = QActionGroup(menu)
        self.output_actions: dict[str, QAction] = {}
        for output, label in OUTPUTS.items():
            act = QAction(label, menu, checkable=True, checked=cfg.behavior.output == output)
            act.triggered.connect(lambda _checked, o=output: engine.set_output(o))
            output_group.addAction(act)
            menu.addAction(act)
            self.output_actions[output] = act
        bridge.outputChanged.connect(self._on_output)
        menu.addSeparator()

        # The small AI model that fixes misheard words (fixer.py).
        self.fix_action = QAction("Fix misheard words", menu, checkable=True, checked=cfg.fix.enabled)
        self.fix_action.triggered.connect(lambda on: engine.set_fix(on))
        menu.addAction(self.fix_action)
        bridge.fixChanged.connect(self._on_fix)

        mode_menu = menu.addMenu("Mode")
        group = QActionGroup(mode_menu)
        for mode, label in (("live", "Live: type each phrase when I pause"),
                            ("batch", "Batch: type everything when I stop")):
            act = QAction(label, mode_menu, checkable=True, checked=cfg.behavior.mode == mode)
            act.triggered.connect(lambda _checked, m=mode: engine.set_mode(m))
            group.addAction(act)
            mode_menu.addAction(act)
        cmd_action = QAction("Voice commands", menu, checkable=True, checked=cfg.behavior.voice_commands)
        cmd_action.toggled.connect(lambda on: setattr(cfg.behavior, "voice_commands", on))
        menu.addAction(cmd_action)
        menu.addAction("Open settings file", self._open_settings)
        menu.addSeparator()
        menu.addAction("Quit", app.quit)
        self.menu = menu
        self.setContextMenu(menu)
        self.activated.connect(self._activated)

        bridge.stateChanged.connect(self._on_state)
        bridge.busyChanged.connect(self.refresh)
        bridge.errorRaised.connect(lambda msg: self.showMessage("Voice typing", msg, self.icons["error"], 6000))

    def _activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.engine.toggle()

    def _on_output(self, output):
        if output in self.output_actions:
            self.output_actions[output].setChecked(True)
        self.refresh()

    FIX_LABELS = {"loading": "Fix misheard words (loading…)",
                  "failed": "Fix misheard words (unavailable: see log)"}

    def _on_fix(self, state):
        # Unavailable shows unchecked, so one click tries again.
        self.fix_action.setChecked(self.engine.cfg.fix.enabled and state != "failed")
        self.fix_action.setText(self.FIX_LABELS.get(state, "Fix misheard words"))
        self.refresh()

    @staticmethod
    def _open_settings():
        write_default()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(CONFIG_PATH)))

    def refresh(self, *_):
        state = self.engine.state
        key = "busy" if self.engine.busy and state != "listening" else state
        self.setIcon(self.icons.get(key, self.icons["idle"]))
        self.toggle_action.setText("Stop dictation" if state == "listening" else "Start dictation")
        self.toggle_action.setEnabled(state in ("idle", "listening"))
        how = f"click or press {self.shortcut}" if self.shortcut else "click to dictate"
        tips = {"loading": "loading speech model…", "idle": f"ready ({how})",
                "listening": "listening…", "error": "error (see log)"}
        output = OUTPUT_TAGS.get(self.engine.cfg.behavior.output, "")
        fix = {"on": "\nFixing misheard words", "loading": "\nLoading the fixer…"}.get(self.engine.fix_state, "")
        self.setToolTip(f"Voice typing: {tips.get(state, state)}\nTyping in {output} "
                        f"(right-click to change){fix}")

    def _on_state(self, state):
        self.refresh()
        if state == "idle" and not self._announced:
            self._announced = True
            how = f"Press {self.shortcut} or click" if self.shortcut else "Click"
            t = self.engine.transcriber
            self.showMessage("Voice typing is ready",
                             f"{how} the mic in the tray to start dictating.\n"
                             f"Model: {t.model_name} on {t.device}", self.icons["idle"], 4000)


def run(cfg: Config, hardware_button=None) -> int:
    from . import control, kde_shortcut

    # The overlay must never take keyboard focus and must sit at the bottom of the
    # screen. Wayland doesn't let clients position windows, so use XWayland for it.
    if os.environ.get("DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"

    app = QApplication([])
    app.setApplicationName("txttovc")
    app.setApplicationDisplayName("Voice typing")
    app.setQuitOnLastWindowClosed(False)

    bridge = Bridge()
    engine = Engine(cfg, bridge)
    tray = Tray(engine, bridge, cfg, app)
    bridge.quitRequested.connect(app.quit)
    overlay = Overlay(bridge, cfg.behavior.output) if cfg.behavior.overlay else None
    if overlay is not None and QGuiApplication.platformName() != "xcb":
        log.warning("the overlay needs XWayland (DISPLAY); it may not be placed correctly")

    # Global shortcut (KDE): press = toggle, or hold-to-talk.
    hold = cfg.shortcut.action == "hold"

    def press():
        engine.start() if hold else engine.toggle()

    def release():
        if hold:
            engine.stop()

    shortcut_listener = None
    if cfg.shortcut.keys:
        if kde_shortcut.available():
            try:
                path, active = kde_shortcut.register(cfg.shortcut.keys)
                shortcut_listener = kde_shortcut.make_listener(path, press, release)
                tray.shortcut = active
                log.info("global shortcut: %s (%s)", active, cfg.shortcut.action)
            except Exception as exc:
                log.warning("could not register the global shortcut: %s", exc)
        else:
            log.info("KDE global shortcuts unavailable; bind `txttovc toggle` in your desktop settings")

    def handle(command: str) -> str:
        if command == "quit":
            bridge.quitRequested.emit()
            return "bye"
        return engine.handle_command(command)

    server = control.Server(handle)
    try:
        server.start()
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1

    if hardware_button is not None:
        hardware_button(engine)

    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    heartbeat = QTimer(interval=250, timeout=lambda: None)  # lets Python handle signals
    heartbeat.start()

    tray.show()
    tray.refresh()
    threading.Thread(target=engine.load, daemon=True, name="load").start()
    try:
        return app.exec()
    finally:
        log.info("shutting down")
        tray.hide()
        server.close()
        engine.shutdown()
        del shortcut_listener, overlay

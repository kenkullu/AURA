"""AURA desktop pet (2D). Place at ui/pet.py.

Run test:  python -m ui.pet --demo
Hook up:   pet.bridge.set_state("speaking")   # thread-safe, call from any thread

Images in assets/avatar/*.png (transparent). Missing images fall back to neutral.
Optional extra frames: walk_1.png, walk_2.png, ... (faces right, mirrored when going left),
speaking_open.png (mouth toggle while speaking).
"""
import ctypes
import math
import random
import sys
import time
from ctypes import wintypes
from pathlib import Path

from PySide6.QtCore import QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPixmap, QTransform
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from ui.meme_player import MemePlayer

ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "avatar"

STATE_EXPRESSION = {
    "idle": "neutral", "stopping": "neutral",
    "listening": "listening", "thinking": "thinking", "speaking": "speaking",
    "standby": "standby", "offline": "standby", "error": "flustered",
    "speaking_happy": "happy",
    "speaking_concerned": "concerned",
    "speaking_confused": "confused",
    "speaking_flustered": "flustered",
    "speaking_excited": "happy",
    "speaking_curious": "confused",
    "speaking_frustrated": "annoyed",
}
MOOD_EXPRESSION = {
    "happy": "happy", "excited": "excited", "confused": "confused",
    "surprised": "surprised", "concerned": "concerned", "annoyed": "annoyed",
}
SPEAKING_STATES = {
    "speaking",
    "speaking_happy",
    "speaking_concerned",
    "speaking_confused",
    "speaking_flustered",
    "speaking_excited",
    "speaking_curious",
    "speaking_frustrated",
}
BUSY_STATES = {"listening", "thinking", "error", "stopping"} | SPEAKING_STATES
SLEEP_STATES = {"standby", "offline"}

FPS = 30
WALK_SPEED = 70          # px per second
GRAVITY = 1800
MOOD_SECONDS = 3.0
LIP_INTERVAL = 0.50
WALK_FRAME_INTERVAL = 0.18
HOP_SPEED = 520


class PetBridge(QObject):
    """Thread-safe entry points. Safe to call from workers or the event bus."""
    state = Signal(str)
    toggle_visible = Signal()
    play_meme = Signal(str)
    stop_meme = Signal()
    wake_status = Signal(str)

    def set_state(self, name: str) -> None:
        self.state.emit(str(name).lower())


def _foreground_is_fullscreen(screen_rect) -> bool:
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        buf = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, buf, 64)
        if buf.value in ("Progman", "WorkerW", "Shell_TrayWnd"):
            return False
        r = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        return (r.left <= screen_rect.left() and r.top <= screen_rect.top()
                and r.right >= screen_rect.right() and r.bottom >= screen_rect.bottom())
    except Exception:
        return False


class PetWindow(QWidget):
    dashboard_requested = Signal()
    standby_requested = Signal()
    wake_requested = Signal()
    quit_requested = Signal()
    wake_word_toggled = Signal(bool)
    idle_long = Signal()      # emitted once after idle_seconds of idling (3D-mode hook later)

    def __init__(self, asset_dir=ASSET_DIR, pet_height=260, idle_seconds=150):
        super().__init__()
        self.asset_dir = Path(asset_dir)
        self.pet_height = pet_height
        self.idle_seconds = idle_seconds
        self.pad_top = 50     # room for hops
        self._raw: dict[str, QPixmap | None] = {}
        self._scaled: dict[tuple[str, bool], QPixmap] = {}
        self._walk_frames: list[str] = []

        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)

        n = self._raw_pix("neutral")
        ratio = (n.width() / n.height()) if n else 0.6
        self.pet_w = int(pet_height * ratio) + 20
        self.resize(self.pet_w, pet_height + self.pad_top)

        # behaviour state
        self._state = "idle"
        self._state_since = time.monotonic()
        self._idle_fired = False
        self._override = None            # (expression, until)
        # Randomized idle blink timing; timestamps use time.monotonic().
        self._next_blink = time.monotonic() + random.uniform(3.0, 7.0)
        self._blink_until = 0.0
        self._stay_put = False
        self._manual_idle = False  # user can pause/resume autonomous walking
        self._paused_fullscreen = False
        self._hidden_by_user = False

        # motion
        self._x = 100.0
        self._y = 0.0
        self._vy = 0.0
        self._dir = 1
        self._action = "pause"
        self._action_until = time.monotonic() + 2
        self._t = 0.0
        self._pop = 0.0
        self._dragging = False
        self._drag_offset = QPoint()
        self._press_pos = QPoint()
        self._moved = False

        self._walk_frames = [f"walk_{i}" for i in range(1, 9) if self._raw_pix(f"walk_{i}")]

        self.bridge = PetBridge()
        self.bridge.state.connect(self.set_state)
        self.bridge.toggle_visible.connect(self._toggle_visible)
        self.bridge.play_meme.connect(self.play_meme)
        self.bridge.stop_meme.connect(self.stop_meme)
        self.bridge.wake_status.connect(self.set_wake_status)
        self._wake_status = "stopped"
        self.set_wake_status("stopped")

        # Meme playback is isolated from the avatar's normal expression system.
        self.meme_player = MemePlayer(parent=self)
        self.meme_player.frame_changed.connect(self._on_meme_frame)
        self.meme_player.finished.connect(self._on_meme_finished)
        self.meme_player.playback_error.connect(self._on_meme_error)
        self._meme_active = False
        self._meme_pixmap = None

        geo = self._geo()
        self._x = geo.left() + 200
        self._y = self._floor()
        self.move(int(self._x), int(self._y))

        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / FPS))
        self._timer.timeout.connect(self._tick)
        self._timer.start()

        self._fs_timer = QTimer(self)
        self._fs_timer.setInterval(2000)
        self._fs_timer.timeout.connect(self._check_fullscreen)
        self._fs_timer.start()

        self._start_hotkey()

    # ---------- public ----------
    def set_state(self, name: str) -> None:
        name = name.lower()
        now = time.monotonic()
        if name in MOOD_EXPRESSION:
            # Hold position while a temporary emotion is displayed, so the
            # character does not slide with a stationary emotion sprite.
            self._override = (MOOD_EXPRESSION[name], now + MOOD_SECONDS)
            self._action = "pause"
            self._action_until = now + MOOD_SECONDS + 1.0
            self._pop = 1.0
            if name in ("happy", "excited", "surprised") and self._on_ground():
                self._vy = -HOP_SPEED
            return
        if name not in STATE_EXPRESSION:
            return
        previous_state = self._state
        if name != self._state:
            self._pop = 1.0
        self._state = name
        self._state_since = now
        self._idle_fired = False
        if name == "idle" and previous_state != "idle":
            # Brief pause after an interaction, then wandering resumes.
            self._action = "pause"
            self._action_until = now + 1.5
        if name == "error":
            self._override = None

    @property
    def is_fullscreen_paused(self) -> bool:
        """Whether the pet has detected a foreground fullscreen application."""
        return self._paused_fullscreen

    def set_wake_status(self, status: str) -> None:
        """Show whether the microphone is being monitored for the wake word."""
        self._wake_status = status
        self.setToolTip({
            "stopped": "Wake word off (hold F8 to talk)",
            "starting": "Wake word starting",
            "listening": "Listening for the wake word",
            "suppressed": "Wake word paused",
            "wake_detected": "Wake word detected",
            "activating": "Wake word detected",
            "error": "Wake word error (hold F8 to talk)",
        }.get(status, status))
        self.update()

    # ---------- memes ----------
    def available_memes(self) -> list[str]:
        """Return meme names discovered from assets/memes filenames."""
        try:
            return sorted(self.meme_player.available_memes())
        except Exception:
            return []

    def play_meme(self, name: str) -> None:
        name = str(name).strip()
        if not name:
            return
        available = self.available_memes()
        match = next((item for item in available if item.casefold() == name.casefold()), None)
        if match is None:
            print(f"Meme not found: {name}")
            return
        self._meme_active = True
        self._meme_pixmap = None
        self._action = "pause"
        self._action_until = time.monotonic() + 3600
        self.update()
        try:
            self.meme_player.play(match)
        except Exception as exc:
            self._meme_active = False
            self._meme_pixmap = None
            print(f"Could not play meme '{match}': {exc}")
            self.update()

    def stop_meme(self) -> None:
        if self._meme_active:
            self.meme_player.stop()

    def _on_meme_frame(self, pixmap: QPixmap) -> None:
        self._meme_pixmap = pixmap
        self._meme_active = True
        self.update()

    def _on_meme_finished(self) -> None:
        self._meme_active = False
        self._meme_pixmap = None
        now = time.monotonic()
        if self._state == "idle" and not self._manual_idle:
            self._action = "pause"
            self._action_until = now + 1.5
        else:
            self._action = "pause"
            self._action_until = now
        self.update()

    def _on_meme_error(self, message: str) -> None:
        print(f"Meme playback error: {message}")
        self._on_meme_finished()

    # ---------- geometry ----------
    def _geo(self):
        screen = self.screen() or QGuiApplication.primaryScreen()
        return screen.availableGeometry()

    def _floor(self) -> float:
        return self._geo().bottom() + 1 - self.height()

    def _on_ground(self) -> bool:
        return self._y >= self._floor() - 0.5

    # ---------- images ----------
    def _raw_pix(self, name):
        if name not in self._raw:
            p = self.asset_dir / f"{name}.png"
            pix = QPixmap(str(p)) if p.exists() else None
            self._raw[name] = None if (pix is not None and pix.isNull()) else pix
        return self._raw[name]

    def _pix(self, name, flip=False):
        key = (name, flip)
        if key in self._scaled:
            return self._scaled[key]
        raw = self._raw_pix(name) or self._raw_pix("neutral")
        if raw is None:
            return None
        pix = raw.scaledToHeight(self.pet_height, Qt.SmoothTransformation)
        if flip:
            pix = pix.transformed(QTransform().scale(-1, 1))
        self._scaled[key] = pix
        return pix

    def _expression(self, now):
        # Temporary mood expressions take priority over automatic blinking.
        if self._override and now < self._override[1]:
            return self._override[0], False
        self._override = None

        # Blink only while idle and stationary. Never interrupt active states.
        if self._state == "idle" and self._action != "walk":
            if now >= self._next_blink:
                self._blink_until = now + 0.16
                self._next_blink = now + random.uniform(3.0, 7.0)
            if now < self._blink_until and self._raw_pix("blink"):
                return "blink", False
        else:
            self._blink_until = 0.0
            # Schedule a fresh natural blink after returning to idle.
            self._next_blink = now + random.uniform(3.0, 7.0)

        if self._state in SPEAKING_STATES:
            # Contextual emotions remain visible for the complete spoken reply.
            if self._state != "speaking":
                return STATE_EXPRESSION[self._state], False

            speaking_open = self._raw_pix("speaking_open")
            speaking_closed = self._raw_pix("speaking")

            # Animate only when both mouth frames exist. If speaking.png is
            # missing, hold speaking_open instead of flickering to neutral.
            if speaking_open and speaking_closed:
                frame = (
                    "speaking_open"
                    if int(now / LIP_INTERVAL) % 2
                    else "speaking"
                )
                return frame, False

            if speaking_open:
                return "speaking_open", False
        if self._state in STATE_EXPRESSION and self._state != "idle":
            return STATE_EXPRESSION[self._state], False
        if self._action == "walk" and self._walk_frames:
            i = int(now / WALK_FRAME_INTERVAL) % len(self._walk_frames)
            return self._walk_frames[i], self._dir < 0
        return "neutral", False

    # ---------- behaviour ----------
    def _tick(self):
        dt = 1.0 / FPS
        now = time.monotonic()
        self._t += dt
        self._pop = max(0.0, self._pop - dt * 4)
        geo = self._geo()

        if self._meme_active:
            self.update()
            return

        if not self._dragging:
            # gravity / hops
            floor = self._floor()
            if self._y < floor or self._vy < 0:
                self._vy += GRAVITY * dt
                self._y += self._vy * dt
                if self._y >= floor:
                    self._y, self._vy = floor, 0.0
            else:
                self._y = floor

            can_move = not (self._stay_put or self._paused_fullscreen or self._hidden_by_user)
            if self._state in SLEEP_STATES:
                self._walk_to(geo.right() - self.width() - 20, dt, can_move)
            elif self._state in BUSY_STATES:
                self._action = "pause"
                if self._state == "error":
                    self._x += math.sin(self._t * 50) * 2
            elif can_move and self._on_ground() and not self._manual_idle:
                self._wander(now, dt, geo)
            elif self._manual_idle:
                self._action = "pause"
            else:
                self._action = "pause"

            self._x = min(max(self._x, geo.left()), geo.right() - self.width())

            # idle hook
            if (self._state == "idle" and not self._idle_fired
                    and now - self._state_since > self.idle_seconds):
                self._idle_fired = True
                self.idle_long.emit()

            self.move(int(self._x), int(self._y))
        self.update()

    def _walk_to(self, target_x, dt, can_move):
        if not can_move or abs(self._x - target_x) < 4:
            self._action = "pause"
            return
        self._dir = 1 if target_x > self._x else -1
        self._x += self._dir * WALK_SPEED * 1.5 * dt
        self._action = "walk"

    def _wander(self, now, dt, geo):
        if now >= self._action_until:
            if self._action == "walk":
                self._action = "pause"
                self._action_until = now + random.uniform(2.0, 7.0)
            else:
                self._action = "walk"
                self._dir = random.choice((-1, 1))
                self._action_until = now + random.uniform(2.0, 5.0)
        if self._action == "walk":
            self._x += self._dir * WALK_SPEED * dt
            if self._x <= geo.left() or self._x >= geo.right() - self.width():
                self._dir *= -1

    def set_manual_idle(self, enabled: bool) -> None:
        self._manual_idle = bool(enabled)
        self._action = "pause"
        self._action_until = time.monotonic()

    def _check_fullscreen(self):
        self._paused_fullscreen = _foreground_is_fullscreen(self.screen().geometry()
                                                            if self.screen() else self._geo())
        if self._paused_fullscreen and self.isVisible():
            self.hide()
        elif not self._paused_fullscreen and not self._hidden_by_user and not self.isVisible():
            self.show()

    def _toggle_visible(self):
        self._hidden_by_user = not self._hidden_by_user
        self.setVisible(not self._hidden_by_user)

    # ---------- painting ----------
    def paintEvent(self, _):
        if self._meme_active and self._meme_pixmap is not None:
            p = QPainter(self)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            pix = self._meme_pixmap.scaled(
                self.width() - 12,
                self.height() - 12,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            x = (self.width() - pix.width()) // 2
            y = (self.height() - pix.height()) // 2
            p.drawPixmap(x, y, pix)
            p.end()
            return

        now = time.monotonic()
        name, flip = self._expression(now)
        pix = self._pix(name, flip)
        if pix is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        bob = 0.0
        if self._action == "walk" and not self._walk_frames:
            bob = abs(math.sin(self._t * 9)) * 5
        elif self._state in SPEAKING_STATES:
            bob = abs(math.sin(self._t * 2.5)) * 2
        elif self._state in SLEEP_STATES:
            bob = (math.sin(self._t * 1.5) + 1) * 1.5
        sx = 1.0 - 0.05 * self._pop
        sy = 1.0 + 0.07 * self._pop
        x = (self.width() - pix.width()) / 2
        y = self.height() - pix.height() - bob
        p.translate(self.width() / 2, self.height())          # squash/stretch from feet
        p.scale(sx, sy)
        p.translate(-self.width() / 2, -self.height())
        p.drawPixmap(int(x), int(y), pix)
        dot = {"listening": "#2ecc71", "error": "#e74c3c"}.get(self._wake_status)
        if dot:  # green: monitoring for the wake word, red: detector problem
            p.resetTransform()
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(dot))
            p.drawEllipse(self.width() - 14, self.height() - 14, 9, 9)
        p.end()

    # ---------- mouse ----------
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._dragging = True
            self._moved = False
            self._press_pos = e.globalPosition().toPoint()
            self._drag_offset = e.globalPosition().toPoint() - self.pos()
            self._vy = 0.0

    def mouseMoveEvent(self, e):
        if self._dragging:
            gp = e.globalPosition().toPoint()
            if (gp - self._press_pos).manhattanLength() > 5:
                self._moved = True
            if self._moved:
                top_left = gp - self._drag_offset
                self._x, self._y = float(top_left.x()), float(top_left.y())
                self.move(top_left)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._dragging = False
            if not self._moved:                    # plain click: react
                self.set_state("happy")

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.dashboard_requested.emit()

    def contextMenuEvent(self, e):
        m = QMenu(self)
        stay = m.addAction("Stay here" if not self._stay_put else "Allow wandering")
        stay.triggered.connect(lambda: setattr(self, "_stay_put", not self._stay_put))
        idle_action = m.addAction("Resume walking" if self._manual_idle else "Stay idle")
        idle_action.triggered.connect(lambda: self.set_manual_idle(not self._manual_idle))
        if self._state in SLEEP_STATES:
            m.addAction("Wake up").triggered.connect(self.wake_requested.emit)
        else:
            m.addAction("Standby").triggered.connect(self.standby_requested.emit)
        wake_on = self._wake_status != "stopped"
        m.addAction("Disable wake word" if wake_on else "Enable wake word").triggered.connect(
            lambda _=False: self.wake_word_toggled.emit(not wake_on))
        m.addAction("Open dashboard").triggered.connect(self.dashboard_requested.emit)

        gallery = m.addMenu("Meme gallery")
        meme_names = self.available_memes()
        if meme_names:
            for meme_name in meme_names:
                gallery.addAction(meme_name).triggered.connect(
                    lambda _=False, name=meme_name: self.play_meme(name)
                )
        else:
            empty = gallery.addAction("No memes found")
            empty.setEnabled(False)
        stop_meme_action = m.addAction("Stop meme")
        stop_meme_action.setEnabled(self._meme_active)
        stop_meme_action.triggered.connect(self.stop_meme)

        test = m.addMenu("Test expression")
        for s in list(STATE_EXPRESSION) + list(MOOD_EXPRESSION):
            test.addAction(s).triggered.connect(lambda _=False, s=s: self.set_state(s))
        m.addSeparator()
        m.addAction("Hide (F10 to show)").triggered.connect(self._toggle_visible)
        m.addAction("Exit").triggered.connect(self.quit_requested.emit)
        m.exec(e.globalPos())

    # ---------- shutdown ----------
    def closeEvent(self, e):
        self._timer.stop()
        self._fs_timer.stop()
        try:
            self.meme_player.stop()
        except Exception:
            pass
        hk = getattr(self, "_hk", None)
        if hk is not None:
            try:
                hk.stop()
            except Exception:
                pass
        super().closeEvent(e)

    # ---------- hotkey ----------
    def _start_hotkey(self):
        try:
            from pynput import keyboard
            self._hk = keyboard.GlobalHotKeys({"<f10>": self.bridge.toggle_visible.emit})
            self._hk.daemon = True
            self._hk.start()
        except Exception as exc:   # pynput missing or blocked
            print("hotkey disabled:", exc)


def run(demo=False) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    pet = PetWindow(idle_seconds=10 if demo else 150)
    pet.quit_requested.connect(app.quit)
    pet.idle_long.connect(lambda: print("idle_long (3D hook)"))
    pet.show()
    if demo:
        seq = ["listening", "thinking", "speaking", "idle", "happy", "idle",
               "error", "idle", "standby", "idle"]
        i = {"n": 0}

        def step():
            s = seq[i["n"] % len(seq)]
            print("state:", s)
            pet.bridge.set_state(s)
            i["n"] += 1
        t = QTimer()
        t.timeout.connect(step)
        t.start(4000)
        pet._demo_timer = t
    return app.exec()


if __name__ == "__main__":
    sys.exit(run("--demo" in sys.argv))
import logging
import threading
from typing import Callable, Optional

from pynput import keyboard


def matches_exit_shortcut(key_token: str, pressed_modifiers: set[str], shortcut: str) -> bool:
    """Pure matcher for the configured multi-key exit chord."""
    parts = [part.strip().lower() for part in shortcut.split("+") if part.strip()]
    if not parts:
        return False
    target_key = parts[-1]
    required_modifiers = set(parts[:-1])
    return key_token.lower() == target_key and required_modifiers.issubset(pressed_modifiers)


class PushToTalk:
    """Global push-to-talk listener with a deliberate exit chord.

    ESC is intentionally ignored: it should remain available to the foreground
    application. The default exit chord is Ctrl+Alt+Shift+Q.
    """

    def __init__(
        self,
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        logger: Optional[logging.Logger] = None,
        on_exit: Optional[Callable[[], None]] = None,
        on_interrupt: Optional[Callable[[], None]] = None,
        exit_shortcut: str = "ctrl+alt+shift+q",
    ):
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_exit = on_exit
        self.on_interrupt = on_interrupt
        self.logger = logger or logging.getLogger("AURA")
        self.exit_shortcut = exit_shortcut
        self.exit_parts = [part.strip().lower() for part in exit_shortcut.split("+") if part.strip()]
        self.exit_key = self.exit_parts[-1] if self.exit_parts else "q"
        self.exit_modifiers = set(self.exit_parts[:-1])
        self.listener = None
        self.recording = False
        self.interrupt_pressed = False
        self.lock = threading.Lock()
        self.stopped = False
        self.pressed_modifiers: set[str] = set()

    @staticmethod
    def _modifier_token(key) -> Optional[str]:
        key_enum = getattr(keyboard, "Key", None)
        if key_enum is None:
            return None
        candidates = {
            "ctrl": ("ctrl", "ctrl_l", "ctrl_r"),
            "alt": ("alt", "alt_l", "alt_r", "alt_gr"),
            "shift": ("shift", "shift_l", "shift_r"),
        }
        for token, names in candidates.items():
            for name in names:
                candidate = getattr(key_enum, name, None)
                if candidate is not None and key == candidate:
                    return token
        return None

    def _on_press(self, key):
        modifier = self._modifier_token(key)
        if modifier:
            with self.lock:
                self.pressed_modifiers.add(modifier)
            return

        key_char = getattr(key, "char", None)
        if isinstance(key_char, str) and matches_exit_shortcut(
            key_char.lower(), self.pressed_modifiers, self.exit_shortcut
        ):
            self.logger.info("Configured exit shortcut pressed: %s", self.exit_shortcut)
            if self.on_exit:
                try:
                    self.on_exit()
                except Exception:
                    self.logger.exception("Voice exit callback failed.")
            return False

        # ESC deliberately does not exit AURA or interfere with the active app.
        if key == keyboard.Key.esc:
            return

        if key == keyboard.Key.f9:
            callback = None
            with self.lock:
                if not self.interrupt_pressed and not self.stopped:
                    self.interrupt_pressed = True
                    callback = self.on_interrupt
            if callback:
                self.logger.info("F9 pressed. Cancellation requested.")
                try:
                    callback()
                except Exception:
                    self.logger.exception("Speech interruption failed.")
            return

        if key != keyboard.Key.f8:
            return

        callback = None
        with self.lock:
            if not self.recording and not self.stopped:
                self.recording = True
                callback = self.on_start
        if callback:
            self.logger.info("Push-to-talk activated.")
            try:
                callback()
            except Exception:
                with self.lock:
                    self.recording = False
                self.logger.exception("Could not start recording.")

    def _on_release(self, key):
        modifier = self._modifier_token(key)
        if modifier:
            with self.lock:
                self.pressed_modifiers.discard(modifier)
            return

        if key == keyboard.Key.f9:
            with self.lock:
                self.interrupt_pressed = False
            return
        if key != keyboard.Key.f8:
            return

        callback = None
        with self.lock:
            if self.recording and not self.stopped:
                self.recording = False
                callback = self.on_stop
        if callback:
            self.logger.info("Push-to-talk released.")
            try:
                callback()
            except Exception:
                self.logger.exception("Could not stop recording.")

    def start(self):
        if self.listener is not None:
            return
        self.stopped = False
        self.interrupt_pressed = False
        self.pressed_modifiers.clear()
        self.listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self.listener.start()
        self.logger.info(
            "Hold F8 to speak. Press F9 to cancel speech/generation. Exit with %s.",
            self.exit_shortcut,
        )

    def stop(self):
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
        if self.listener is not None:
            self.listener.stop()
            self.listener = None
        self.logger.info("Push-to-talk listener stopped.")

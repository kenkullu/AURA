import logging
import threading
from typing import Callable, Optional

from pynput import keyboard


class PushToTalk:
    """F8 push-to-talk, F9 speech interruption, ESC exit."""

    def __init__(
        self,
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        logger: Optional[logging.Logger] = None,
        on_exit: Optional[Callable[[], None]] = None,
        on_interrupt: Optional[Callable[[], None]] = None,
    ):
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_exit = on_exit
        self.on_interrupt = on_interrupt
        self.logger = logger or logging.getLogger("AURA")

        self.listener = None
        self.recording = False
        self.interrupt_pressed = False
        self.lock = threading.Lock()
        self.stopped = False

    def _on_press(self, key):
        if key == keyboard.Key.esc:
            self.logger.info("ESC pressed. Exiting voice mode.")

            if self.on_exit:
                try:
                    self.on_exit()
                except Exception:
                    self.logger.exception("Voice exit callback failed.")

            return False

        if key == keyboard.Key.f9:
            callback = None

            with self.lock:
                if not self.interrupt_pressed and not self.stopped:
                    self.interrupt_pressed = True
                    callback = self.on_interrupt

            if callback:
                self.logger.info("F9 pressed. Speech interruption requested.")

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

        self.listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )

        self.listener.start()

        self.logger.info(
            "Hold F8 to speak. Press F9 to interrupt. Press ESC to exit."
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
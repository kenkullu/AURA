import logging
import threading
from typing import Optional

import numpy as np
import sounddevice as sd

from core.config import load_config


class AudioRecorder:
    """Records microphone audio while push-to-talk is active."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.config = load_config().audio
        self.logger = logger or logging.getLogger("AURA")

        self.stream = None
        self.audio_chunks = []
        self.lock = threading.Lock()
        self.recording = False

    def _audio_callback(self, indata, frames, time, status):
        if status:
            self.logger.warning("Microphone status: %s", status)

        with self.lock:
            if self.recording:
                self.audio_chunks.append(indata.copy())

    def start_recording(self):
        """Start continuous microphone recording."""

        with self.lock:
            if self.recording:
                return

            self.audio_chunks = []
            self.recording = True

        try:
            self.stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype="float32",
                device=self.config.input_device,
                callback=self._audio_callback,
            )

            self.stream.start()
            self.logger.info("Microphone recording started.")

        except Exception:
            with self.lock:
                self.recording = False

            self.stream = None
            self.logger.exception("Could not start microphone recording.")
            raise

    def stop_recording(self) -> np.ndarray:
        """Stop recording and return captured audio."""

        with self.lock:
            if not self.recording:
                return np.array([], dtype=np.float32)

            self.recording = False

        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        with self.lock:
            chunks = self.audio_chunks
            self.audio_chunks = []

        if not chunks:
            self.logger.warning("No audio was captured.")
            return np.array([], dtype=np.float32)

        audio = np.concatenate(chunks, axis=0)
        audio = audio.reshape(-1).astype(np.float32)

        self.logger.info(
            "Recording stopped. Captured %.2f seconds.",
            len(audio) / self.config.sample_rate,
        )

        return audio

    def close(self):
        """Safely release microphone resources."""

        if self.recording:
            self.stop_recording()

        elif self.stream is not None:
            self.stream.close()
            self.stream = None
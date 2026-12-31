import logging
import threading
from collections import deque
from typing import Optional

import numpy as np
import sounddevice as sd

from core.config import AURAConfig, load_config


class AudioRecorder:
    """Persistent microphone stream with a short pre-roll audio buffer."""

    def __init__(self, logger: Optional[logging.Logger] = None, config: Optional[AURAConfig] = None):
        self.config = (config or load_config()).audio
        self.logger = logger or logging.getLogger("AURA")
        self.stream = None
        self.audio_chunks = []
        self.lock = threading.RLock()
        self.recording = False
        self.pre_roll_seconds = 0.25
        self._pre_roll = deque()
        self._pre_roll_samples = 0
        self._max_pre_roll_samples = int(self.config.sample_rate * self.pre_roll_seconds)

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            self.logger.warning("Microphone status: %s", status)
        chunk = indata.copy()
        with self.lock:
            if self.recording:
                self.audio_chunks.append(chunk)
            else:
                self._pre_roll.append(chunk)
                self._pre_roll_samples += len(chunk)
                while self._pre_roll and self._pre_roll_samples > self._max_pre_roll_samples:
                    removed = self._pre_roll.popleft()
                    self._pre_roll_samples -= len(removed)

    def _ensure_stream(self):
        if self.stream is not None:
            return
        stream = sd.InputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="float32",
            device=self.config.input_device,
            callback=self._audio_callback,
        )
        self.stream = stream
        try:
            stream.start()
        except Exception:
            self.stream = None
            try:
                stream.close()
            except Exception:
                pass
            raise

    def start(self):
        """Open the persistent input stream and begin filling the pre-roll buffer."""
        self._ensure_stream()
        self.logger.info("Persistent microphone stream started.")

    def start_recording(self):
        with self.lock:
            if self.recording:
                return
            self.audio_chunks = list(self._pre_roll)
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            self.recording = True
        try:
            self._ensure_stream()
            self.logger.info("Microphone recording started.")
        except Exception:
            with self.lock:
                self.recording = False
                self.audio_chunks.clear()
            self.logger.exception("Could not start microphone recording.")
            raise

    def stop_recording(self) -> np.ndarray:
        with self.lock:
            if not self.recording:
                return np.array([], dtype=np.float32)
            self.recording = False
            chunks = self.audio_chunks
            self.audio_chunks = []
        if not chunks:
            self.logger.warning("No audio was captured.")
            return np.array([], dtype=np.float32)
        audio = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32)
        self.logger.info(
            "Recording stopped. Captured %.2f seconds.",
            len(audio) / self.config.sample_rate,
        )
        return audio

    def close(self):
        with self.lock:
            self.recording = False
            self.audio_chunks.clear()
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            stream, self.stream = self.stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

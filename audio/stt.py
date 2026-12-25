
import logging
import threading
from typing import Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from core.config import load_config


class SpeechToText:
    """Handles microphone recording and speech recognition."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.config = load_config()
        self.audio_config = self.config.audio
        self.stt_config = self.audio_config.stt

        self.logger = logger or logging.getLogger("AURA")
        self.model = None
        self._model_lock = threading.Lock()

    def load_model(self) -> None:
        """Load Whisper once and reuse it."""

        if self.model is not None:
            return

        with self._model_lock:
            if self.model is not None:
                return

            self.logger.info(
                "Loading Whisper model: %s",
                self.stt_config.model,
            )

            self.model = WhisperModel(
                self.stt_config.model,
                device=self.stt_config.device,
                compute_type=self.stt_config.compute_type,
            )

            self.logger.info("Whisper model loaded successfully.")

    def record_audio(self, duration: float = 5.0) -> np.ndarray:
        """Record mono microphone audio."""

        if duration <= 0:
            raise ValueError("Recording duration must be positive.")

        self.logger.info("Recording microphone audio.")

        try:
            audio = sd.rec(
                int(duration * self.audio_config.sample_rate),
                samplerate=self.audio_config.sample_rate,
                channels=self.audio_config.channels,
                dtype="float32",
                device=self.audio_config.input_device,
            )

            sd.wait()

        except sd.PortAudioError:
            self.logger.exception("Microphone recording failed.")
            raise

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)

        if audio.size == 0:
            return audio

        if not np.all(np.isfinite(audio)):
            raise ValueError("Microphone returned invalid audio samples.")

        return audio

    def transcribe(self, audio: np.ndarray) -> str:
        """Convert recorded audio into text."""

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)

        if audio.size == 0:
            return ""

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid samples.")

        rms = float(np.sqrt(np.mean(audio ** 2)))

        if rms < 0.005:
            self.logger.info("Silence detected. Skipping transcription.")
            return ""

        self.load_model()

        segments, _ = self.model.transcribe(
            audio,
            language=self.stt_config.language,
            beam_size=self.stt_config.beam_size,
            vad_filter=self.stt_config.vad_filter,
            condition_on_previous_text=False,
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text.strip()
        ).strip()

        self.logger.info("Speech transcription completed.")

        return text

    def listen_once(self, duration: float = 5.0) -> str:
        """Record audio and return its transcription."""

        audio = self.record_audio(duration)

        return self.transcribe(audio)

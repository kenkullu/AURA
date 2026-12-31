import logging
import threading
import time
from typing import Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from core.config import AURAConfig, load_config


class SpeechToText:
    """Handles microphone recording and English speech recognition."""

    def __init__(self, logger: Optional[logging.Logger] = None, config: Optional[AURAConfig] = None):
        self.config = config or load_config()
        self.audio_config = self.config.audio
        self.stt_config = self.audio_config.stt

        self.logger = logger or logging.getLogger("AURA")

        self.model = None
        self._model_lock = threading.Lock()

        # Whisper segment confidence thresholds.
        self.max_no_speech_prob = 0.6
        self.min_avg_logprob = -1.3
        self.max_compression_ratio = 2.4

        # Ignore extremely quiet recordings.
        self.min_audio_rms = 0.005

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
            raise ValueError(
                "Microphone returned invalid audio samples."
            )

        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))

        self.logger.debug(
            "Audio captured: duration=%.2fs RMS=%.6f peak=%.6f",
            len(audio) / self.audio_config.sample_rate,
            rms,
            peak,
        )

        return audio

    def transcribe(self, audio: np.ndarray) -> str:
        """Convert recorded audio into filtered English text."""

        audio = np.asarray(
            audio,
            dtype=np.float32,
        ).reshape(-1)

        if audio.size == 0:
            self.logger.warning("No audio was captured.")
            return ""

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains invalid samples.")

        rms = float(np.sqrt(np.mean(audio ** 2)))

        if rms < self.min_audio_rms:
            self.logger.info(
                "Silence or very quiet audio detected."
            )
            return ""

        self.load_model()

        start_time = time.perf_counter()

        segments, _ = self.model.transcribe(
            audio,
            language=self.stt_config.language,
            task="transcribe",
            beam_size=self.stt_config.beam_size,
            vad_filter=self.stt_config.vad_filter,
            condition_on_previous_text=False,
        )

        accepted_segments = []
        rejected_count = 0

        for segment in segments:
            segment_text = segment.text.strip()

            if not segment_text:
                continue

            no_speech_prob = segment.no_speech_prob
            avg_logprob = segment.avg_logprob
            compression_ratio = segment.compression_ratio

            rejection_reason = None

            if no_speech_prob > self.max_no_speech_prob:
                rejection_reason = "high no_speech_prob"

            elif avg_logprob < self.min_avg_logprob:
                rejection_reason = "low avg_logprob"

            elif compression_ratio > self.max_compression_ratio:
                rejection_reason = "high compression_ratio"

            if rejection_reason:
                self.logger.warning(
                    "Whisper segment rejected: reason=%s, "
                    "no_speech_prob=%.3f, avg_logprob=%.3f, "
                    "compression_ratio=%.3f",
                    rejection_reason,
                    no_speech_prob,
                    avg_logprob,
                    compression_ratio,
                )

                rejected_count += 1
                continue

            accepted_segments.append(segment_text)

        text = " ".join(accepted_segments).strip()

        elapsed = time.perf_counter() - start_time

        self.logger.info(
            "Transcription completed in %.2fs. "
            "Accepted segments: %d, rejected: %d",
            elapsed,
            len(accepted_segments),
            rejected_count,
        )

        return text

    def listen_once(self, duration: float = 5.0) -> str:
        """Record audio and return its transcription."""

        audio = self.record_audio(duration)

        return self.transcribe(audio)
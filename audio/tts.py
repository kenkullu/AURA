import logging
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
from piper_tts import PiperVoice, SynthesisConfig

from core.config import AURAConfig, load_config


class TextToSpeech:
    """Local Piper TTS with sentence-level generation and playback."""

    def __init__(self, logger: Optional[logging.Logger] = None, config: Optional[AURAConfig] = None):
        self.config = config or load_config()
        self.audio_config = self.config.audio
        self.tts_config = self.audio_config.tts
        self.logger = logger or logging.getLogger("AURA")
        self.voice = None
        self._model_lock = threading.Lock()
        self.playback_lock = threading.Lock()
        self.stop_event = threading.Event()

    def load_model(self):
        if self.voice is not None:
            return
        with self._model_lock:
            if self.voice is not None:
                return
            model_path = Path(self.tts_config.model_path)
            if not model_path.is_file():
                raise FileNotFoundError(f"Piper voice model not found: {model_path}")
            self.logger.info("Loading Piper voice model.")
            self.voice = PiperVoice.load(str(model_path))
            self.logger.info("Piper voice model loaded successfully.")

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            return []
        return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]

    def speak(self, text: str):
        text = text.strip()
        if not text:
            return
        with self.playback_lock:
            self.stop_event.clear()
            try:
                self.load_model()
                synthesis_config = SynthesisConfig(
                    speaker_id=self.tts_config.speaker,
                    length_scale=self.tts_config.length_scale,
                    volume=self.tts_config.volume,
                    sentence_silence=self.tts_config.sentence_silence,
                )
                sentences = self.split_sentences(text)
                self.logger.info("Generating speech for %d sentence(s).", len(sentences))
                for sentence in sentences:
                    if self.stop_event.is_set():
                        return
                    sentence_chunks = [
                        chunk.audio_float_array
                        for chunk in self.voice.synthesize(sentence, syn_config=synthesis_config)
                    ]
                    if self.stop_event.is_set():
                        return
                    if not sentence_chunks:
                        continue
                    audio = np.concatenate(sentence_chunks).astype(np.float32)
                    sd.play(
                        audio,
                        samplerate=self.voice.config.sample_rate,
                        device=self.audio_config.output_device,
                    )
                    sd.wait()
                    if self.stop_event.is_set():
                        return
                self.logger.info("Speech playback completed.")
            except Exception:
                if self.stop_event.is_set():
                    self.logger.info("Speech generation/playback cancelled.")
                    return
                self.logger.exception("Text-to-speech failed.")
                raise

    def stop(self):
        self.stop_event.set()
        sd.stop()
        self.logger.info("Speech playback stopped.")

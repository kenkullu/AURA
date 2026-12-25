import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd

from piper import PiperVoice
from piper.config import SynthesisConfig

from core.config import load_config


class TextToSpeech:
    """Local text-to-speech engine using Piper."""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.config = load_config()
        self.audio_config = self.config.audio
        self.tts_config = self.audio_config.tts

        self.logger = logger or logging.getLogger("AURA")

        self.voice = None
        self.playback_lock = threading.Lock()
        self.stop_event = threading.Event()

    def load_model(self):
        """Load the Piper voice model once."""

        if self.voice is not None:
            return

        model_path = Path(self.tts_config.model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Piper voice model not found: {model_path}"
            )

        self.logger.info("Loading Piper voice model.")

        self.voice = PiperVoice.load(str(model_path))

        self.logger.info("Piper voice model loaded successfully.")

    def speak(self, text: str):
        """Generate speech and play it."""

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

                self.logger.info("Generating speech.")

                audio_chunks = []

                for chunk in self.voice.synthesize(
                    text,
                    syn_config=synthesis_config,
                ):
                    if self.stop_event.is_set():
                        return

                    audio_chunks.append(chunk.audio_float_array)

                if not audio_chunks:
                    return

                audio = np.concatenate(audio_chunks).astype(np.float32)

                if self.stop_event.is_set():
                    return

                sd.play(
                    audio,
                    samplerate=self.voice.config.sample_rate,
                    device=self.audio_config.output_device,
                )

                sd.wait()

                self.logger.info("Speech playback completed.")

            except Exception:
                self.logger.exception("Text-to-speech failed.")
                raise

    def stop(self):
        """Stop current speech playback."""

        self.stop_event.set()
        sd.stop()

        self.logger.info("Speech playback stopped.")
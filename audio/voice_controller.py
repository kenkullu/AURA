
import logging
import threading
from typing import Optional

from audio.push_to_talk import PushToTalk
from audio.recorder import AudioRecorder
from audio.stt import SpeechToText
from audio.tts import TextToSpeech
from core.router import route_command
from providers.llm import LLMProvider


class VoiceController:
    """Connects push-to-talk, Whisper, Qwen, Piper and fast commands."""

    def __init__(
        self,
        llm: LLMProvider,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger("AURA")

        self.llm = llm
        self.recorder = AudioRecorder(self.logger)
        self.stt = SpeechToText(self.logger)
        self.tts = TextToSpeech(self.logger)

        self.processing_lock = threading.Lock()
        self.processing = False
        self.speaking = False
        self.running = False

        self.stop_event = threading.Event()

        self.listener = PushToTalk(
            on_start=self.start_recording,
            on_stop=self.stop_recording,
            on_exit=self.request_exit,
            on_interrupt=self.interrupt_speech,
            logger=self.logger,
        )

    def request_exit(self):
        """Request a clean exit from voice mode."""

        self.logger.info("Voice mode exit requested.")
        self.stop_event.set()
        self.tts.stop()

    def interrupt_speech(self):
        """Interrupt AURA if it is currently speaking."""

        if not self.speaking:
            self.logger.info(
                "AURA is not speaking. Nothing to interrupt."
            )
            return

        self.logger.info("Interrupting AURA speech.")
        self.tts.stop()

        print("\nAURA: Speech interrupted.")

    def start_recording(self):
        if not self.running:
            return

        if self.processing:
            self.logger.warning(
                "AURA is still processing the previous request."
            )
            return

        try:
            self.recorder.start_recording()
            print("\nAURA: Listening...")

        except Exception:
            self.logger.exception(
                "Could not start voice recording."
            )
            print(
                "\nAURA: Microphone error. Check the logs."
            )

    def stop_recording(self):
        if not self.running:
            return

        if not self.processing_lock.acquire(blocking=False):
            return

        self.processing = True

        threading.Thread(
            target=self._process_audio,
            daemon=True,
        ).start()

    def _process_audio(self):
        try:
            audio = self.recorder.stop_recording()

            if audio.size == 0:
                print("\nAURA: I didn't hear anything.")
                return

            print("AURA: Recognizing speech...")

            recognized_text = self.stt.transcribe(audio)

            if not recognized_text:
                print(
                    "\nAURA: Sorry, I couldn't understand that."
                )
                return

            print(f"\nYou: {recognized_text}")

            response = route_command(recognized_text)

            if response == "stop":
                self.tts.stop()
                response = "Okay, stopping."

            elif response is not None:
                self.logger.info(
                    "Fast command executed successfully."
                )

                print("\nAURA: Fast command detected.")

            else:
                print("\nAURA: Thinking...")
                response = self.llm.chat(recognized_text)

            print(f"\nAURA: {response}")
            print("\nAURA: Speaking...")

            self.speaking = True

            try:
                self.tts.speak(response)

            finally:
                self.speaking = False

        except Exception:
            self.logger.exception(
                "Voice processing failed."
            )

            print(
                "\nAURA: Something went wrong. "
                "Check logs/aura.log."
            )

        finally:
            self.processing = False
            self.processing_lock.release()

    def start(self):
        if self.running:
            return

        self.running = True
        self.stop_event.clear()

        self.logger.info(
            "AURA voice controller starting."
        )

        self.listener.start()

        print("\n================================")
        print("       AURA VOICE MODE")
        print("================================")
        print("Hold F8 to speak.")
        print("Release F8 when finished.")
        print("Press F9 to interrupt AURA.")
        print("Press ESC or CTRL + C to exit.")
        print("--------------------------------")

    def stop(self):
        if not self.running:
            return

        self.running = False
        self.stop_event.set()

        self.listener.stop()
        self.tts.stop()
        self.recorder.close()

        self.logger.info(
            "AURA voice controller stopped."
        )

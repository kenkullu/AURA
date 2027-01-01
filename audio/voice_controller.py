import logging
import re
import threading
from pathlib import Path
from typing import Optional

from audio.push_to_talk import PushToTalk
from audio.recorder import AudioRecorder
from audio.stt import SpeechToText
from audio.tts import TextToSpeech
from audio.wakeword import WakeWordDetector
from core.events import EventBus
from core.expression_phrases import detect_expression
from core.router import route_command, route_lifecycle_command
from core.state import AuraState, StateManager
from providers.llm import LLMProvider, LLMRequestCancelled


class VoiceController:
    """Connect AURA's voice components through a shared state and event system."""

    def __init__(
        self,
        llm: LLMProvider,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger("AURA")

        self.llm = llm
        self.config = llm.config
        self.meme_dir = Path(__file__).resolve().parent.parent / "assets" / "memes"
        self.meme_extensions = {
            ".png", ".jpg", ".jpeg", ".webp", ".gif",
            ".mp4", ".mov", ".mkv", ".avi", ".webm",
        }
        self.recorder = AudioRecorder(self.logger, config=self.config)
        self.stt = SpeechToText(self.logger, config=self.config)
        self.tts = TextToSpeech(self.logger, config=self.config)

        self.state = StateManager()
        self.events = EventBus(self.logger)

        self.processing_lock = threading.Lock()
        self.processing = False
        self.speaking = False
        self.llm_request_active = False
        self.running = False
        self._preload_thread = None

        # stop_event exits voice mode.
        self.stop_event = threading.Event()

        # shutdown_event exits the entire AURA application.
        self.shutdown_event = threading.Event()

        # Full shutdown always requires explicit confirmation.
        self.shutdown_pending = False

        # Who owns the current recording: None, "ptt" or "wake".
        self.recording_source = None
        self._recording_lock = threading.RLock()
        self._command_from_wake = False
        self._woke_from_standby = False
        self.wake_detector = None

        self.listener = PushToTalk(
            on_start=self.start_recording,
            on_stop=self.stop_recording,
            on_exit=self.request_exit,
            on_interrupt=self.interrupt_speech,
            logger=self.logger,
            exit_shortcut=self.config.assistant.exit_shortcut,
        )

    def _transition(self, new_state: AuraState, display_state: Optional[str] = None):
        """Change AURA's state and notify event subscribers.

        display_state may provide a pet-only visual state while the controller's
        real operating state remains the corresponding AuraState.
        """

        previous_state = self.state.set_state(new_state)

        if previous_state != new_state:
            self.logger.info(
                "AURA state: %s -> %s",
                previous_state.value,
                new_state.value,
            )

            self.events.emit(
                "state_changed",
                {
                    "previous": previous_state.value,
                    "current": display_state or new_state.value,
                },
            )

    @staticmethod
    def _speech_display_state(user_text: str, response: str) -> str:
        """Map the 500-phrase detector result to a sustained pet expression."""
        expression = detect_expression(user_text, response)
        state_map = {
            "neutral": "speaking",
            "curious": "speaking_curious",
            "happy": "speaking_happy",
            "confused": "speaking_confused",
            "frustrated": "speaking_frustrated",
            "concerned": "speaking_concerned",
            "excited": "speaking_excited",
            "apologetic": "speaking_flustered",
        }
        return state_map.get(expression, "speaking")

    # ---------- lifecycle ----------

    def enter_standby(self):
        """Put AURA into standby without exiting the application."""

        if self.stop_event.is_set():
            return

        self.shutdown_pending = False

        self._transition(AuraState.STANDBY)

        self.logger.info("AURA entered standby.")

        self.events.emit("standby_entered", None)

        print("\nAURA: Entering standby.")

    def wake_up(self):
        """Wake AURA from standby."""

        if self.stop_event.is_set():
            return

        if self.state.current != AuraState.STANDBY:
            return

        self._transition(AuraState.IDLE)

        self.logger.info("AURA woke up.")

        self.events.emit("woke_up", None)

        print("\nAURA: Systems online. At your service.")

    def request_shutdown(self):
        """Request full shutdown without immediately exiting."""

        if self.stop_event.is_set():
            return

        if self.shutdown_event.is_set():
            return

        self.shutdown_pending = True

        self.logger.warning(
            "Full shutdown requested. Awaiting confirmation."
        )

        self.events.emit("shutdown_confirmation_requested", None)

        print(
            "\nAURA: Full shutdown requested. "
            "Say 'Confirm shutdown' to proceed."
        )

    def confirm_shutdown(self, text: str) -> bool:
        """Confirm full shutdown using an exact confirmation phrase."""

        normalized = " ".join(
            text.lower().strip().split()
        )

        if not self.shutdown_pending:
            return False

        if normalized != "confirm shutdown":
            self.shutdown_pending = False

            self.logger.info(
                "Shutdown confirmation rejected or cancelled."
            )

            self.events.emit("shutdown_cancelled", None)

            return False

        self.shutdown_pending = False

        self.logger.warning(
            "Full shutdown confirmed."
        )

        self.events.emit("shutdown_confirmed", None)

        self.shutdown_event.set()
        self.stop_event.set()
        self.llm.cancel_current_request()

        self._transition(AuraState.STOPPING)

        self.tts.stop()

        print("\nAURA: Shutdown protocol confirmed.")

        return True

    def request_exit(self):
        """Request a clean exit from voice mode only."""

        self.logger.info("Voice mode exit requested.")

        self._transition(AuraState.STOPPING)

        self.stop_event.set()
        self.llm.cancel_current_request()
        self.tts.stop()

    # ---------- speech control ----------

    def interrupt_speech(self):
        """Cancel an active model generation and/or stop speech output."""
        handled = self.cancel_wake_recording()
        if self.llm_request_active:
            self.logger.info("Cancelling active LLM generation.")
            self.llm.cancel_current_request()
            handled = True
        if self.speaking:
            self.logger.info("Interrupting AURA speech.")
            self.tts.stop()
            handled = True
        if handled:
            self.events.emit("speech_interrupted", None)
            print("\nAURA: Response cancelled.")
        else:
            self.logger.info("AURA has no active response to cancel.")

    def _preload_models(self):
        """Warm STT and TTS in the background to reduce first-use delay."""
        for label, loader in (("Whisper", self.stt.load_model), ("Piper", self.tts.load_model)):
            try:
                loader()
            except Exception:
                self.logger.exception("Background %s preload failed; it will retry on first use.", label)

    def deliver_proactive_notification(self, notification: dict) -> bool:
        """Speak one scheduler-approved notification when AURA is idle."""
        from tasks.scheduler import ProactiveScheduler

        if (self.state.current != AuraState.IDLE or self.processing or self.speaking
                or self.stop_event.is_set()):
            return False

        # Reserve the assistant before asking the LLM to phrase the notice so
        # an F8 press cannot start recording halfway through the notification.
        self.speaking = True
        self.llm_request_active = True
        self._transition(AuraState.THINKING)
        cancelled = False
        try:
            try:
                message = self.llm.format_proactive_notification(notification)
            except LLMRequestCancelled:
                self.logger.info("Proactive notification cancelled by user.")
                cancelled = True
                message = ""
            except Exception:
                self.logger.exception(
                    "Could not phrase proactive notification; using deterministic fallback."
                )
                message = ProactiveScheduler.format_notification(notification)
        finally:
            self.llm_request_active = False

        if cancelled or self.stop_event.is_set():
            self.speaking = False
            if not self.stop_event.is_set():
                self._transition(AuraState.IDLE)
            return False

        self.events.emit("proactive_notification", {"message": message, "data": notification})
        print(f"\nAURA: {message}")
        self._transition(AuraState.SPEAKING)
        self.events.emit("speech_started", None)
        try:
            self.tts.speak(message)
            return not self.tts.stop_event.is_set()
        finally:
            self.speaking = False
            self.events.emit("speech_finished", None)
            if not self.stop_event.is_set():
                self._transition(AuraState.IDLE)

    # ---------- wake word ----------

    def set_wake_word_enabled(self, enabled: bool):
        """Enable or disable hands-free activation at runtime."""
        if not enabled:
            if self.wake_detector is not None:
                self.wake_detector.stop()
            self.cancel_wake_recording()
            return
        if not self.running or self.stop_event.is_set():
            return
        if self.wake_detector is None:
            self.wake_detector = WakeWordDetector(
                self.recorder, self.config.wakeword, self.config.audio,
                can_detect=self._can_detect_wake_word,
                on_wake=self.activate_from_wake_word,
                is_capturing=lambda: self.recording_source == "wake",
                on_command_end=self._finish_wake_recording,
                on_status=lambda status: self.events.emit("wake_status_changed", {"status": status}),
                logger=self.logger,
            )
        self.wake_detector.start()

    def _can_detect_wake_word(self) -> bool:
        return (
            self.running
            and not self.stop_event.is_set()
            and not self.processing
            and not self.speaking
            and self.recording_source is None
            and self.state.current in (AuraState.IDLE, AuraState.STANDBY)
        )

    def activate_from_wake_word(self) -> bool:
        with self._recording_lock:
            if not self._can_detect_wake_word():
                return False
            from_standby = self.state.current == AuraState.STANDBY
            if from_standby:
                self.wake_up()
            try:
                self.recorder.start_recording()
            except Exception:
                self.logger.exception("Could not start recording after wake word.")
                self.events.emit("voice_error", "Microphone error")
                return False
            self.recording_source = "wake"
            self._woke_from_standby = from_standby
            self._transition(AuraState.LISTENING)
        self.events.emit("wake_word_detected", None)
        self.events.emit("listening_started", None)
        print("\nAURA: Listening...")
        return True

    def _finish_wake_recording(self, result: str):
        if result == "cancel":
            self.cancel_wake_recording()
            return
        with self._recording_lock:
            if self.recording_source == "wake":
                self._command_from_wake = True
                self._begin_processing()

    def cancel_wake_recording(self) -> bool:
        """Discard a hands-free recording without transcribing it."""
        with self._recording_lock:
            if self.recording_source != "wake":
                return False
            self.recorder.stop_recording()
            self.recording_source = None
            if not self.stop_event.is_set():
                self._transition(AuraState.STANDBY if self._woke_from_standby else AuraState.IDLE)
            return True

    @staticmethod
    def _strip_wake_phrase(text: str) -> str:
        """Drop a leading wake phrase that the pre-roll may have captured."""
        stripped = re.sub(r"^\s*(?:hey\s+)?(?:aura|ora|aroa|ahura)\b[\s,.!?:-]*", "", text,
                          flags=re.IGNORECASE)
        return stripped or text

    def start_recording(self):
        if not self.running:
            return

        if self.stop_event.is_set():
            return

        with self._recording_lock:
            if self.recording_source == "wake":
                # F8 takes over: releasing the key now ends the command.
                self.recording_source = "ptt"
                return
            self._start_push_to_talk()

    def _start_push_to_talk(self):
        if self.processing or self.speaking:
            self.logger.warning(
                "AURA is busy. Press F9 to cancel the current response before speaking."
            )
            return

        # F8 is a keyboard fallback for waking from standby.
        if self.state.current == AuraState.STANDBY:
            self.wake_up()

        try:
            self.recorder.start_recording()
            self.recording_source = "ptt"

            self._transition(AuraState.LISTENING)

            self.events.emit("listening_started", None)

            print("\nAURA: Listening...")

        except Exception:
            self.logger.exception(
                "Could not start voice recording."
            )

            self.events.emit("voice_error", "Microphone error")

            print(
                "\nAURA: Microphone error. Check the logs."
            )

    def stop_recording(self):
        """F8 release."""
        with self._recording_lock:
            if self.recording_source == "wake":
                return
            self._command_from_wake = False
            self._begin_processing()

    def _begin_processing(self):
        if not self.running or self.stop_event.is_set():
            return

        if not self.processing_lock.acquire(blocking=False):
            return

        self.processing = True
        self.recording_source = None

        self._transition(AuraState.THINKING)

        self.events.emit("processing_started", None)

        threading.Thread(
            target=self._process_audio,
            daemon=True,
        ).start()

    # ---------- meme commands ----------

    def _route_meme_command(self, text: str):
        """Return a response for a recognized meme command, otherwise None."""
        normalized = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
        normalized = " ".join(normalized.split())

        # Optional assistant-name prefix, as commonly produced by speech recognition.
        normalized = re.sub(r"^(?:hey )?(?:aura|ora|aroa)[, ]+", "", normalized)

        if normalized in {"stop meme", "stop the meme", "close meme", "end meme"}:
            self.events.emit("meme_stop_requested", None)
            return "Stopping the meme."

        match = re.fullmatch(
            r"(?:play|show|display) (.+?)(?: meme)?",
            normalized,
        )
        if not match:
            return None

        requested_name = match.group(1).strip()
        if not requested_name:
            return None

        if not self.meme_dir.is_dir():
            return None

        available = {
            path.stem.casefold(): path.stem
            for path in self.meme_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self.meme_extensions
        }
        actual_name = available.get(requested_name.casefold())
        if actual_name is None:
            return None

        self.events.emit("meme_requested", {"name": actual_name})
        return f"Playing {actual_name}."

    # ---------- audio processing ----------

    def _process_audio(self):
        # The state AURA should return to after speaking.
        final_state = AuraState.IDLE

        try:
            audio = self.recorder.stop_recording()

            if audio.size == 0:
                print("\nAURA: I didn't hear anything.")
                return

            print("AURA: Recognizing speech...")

            recognized_text = self.stt.transcribe(audio)
            if self._command_from_wake and recognized_text:
                recognized_text = self._strip_wake_phrase(recognized_text)

            if self.stop_event.is_set():
                return

            if not recognized_text:
                print(
                    "\nAURA: Sorry, I couldn't understand that."
                )
                return

            print(f"\nYou: {recognized_text}")

            self.events.emit(
                "transcription_received",
                {"text": recognized_text},
            )

            # Handle pending shutdown confirmation first.
            if self.shutdown_pending:
                confirmed = self.confirm_shutdown(recognized_text)

                if confirmed:
                    return

                response = (
                    "Shutdown cancelled. "
                    "AURA will remain active."
                )

            else:
                lifecycle_command = route_lifecycle_command(
                    recognized_text
                )

                if lifecycle_command == "shutdown":
                    self.request_shutdown()

                    response = (
                        "Full shutdown requested. "
                        "Say 'Confirm shutdown' to proceed."
                    )

                elif lifecycle_command == "standby":
                    # Preserve standby after the goodbye message.
                    final_state = AuraState.STANDBY

                    self.enter_standby()

                    response = "Entering standby. See you later."

                elif lifecycle_command == "wake":
                    self.wake_up()

                    response = "Systems online. At your service."

                else:
                    response = self._route_meme_command(recognized_text)

                    if response is None:
                        response = route_command(recognized_text, config=self.config)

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
                        self.llm_request_active = True
                        try:
                            response = self.llm.chat(recognized_text)
                        finally:
                            self.llm_request_active = False

            if self.stop_event.is_set():
                return

            self.events.emit(
                "response_ready",
                {"response": response},
            )

            print(f"\nAURA: {response}")
            print("\nAURA: Speaking...")

            self.speaking = True

            pet_display_state = self._speech_display_state(
                recognized_text,
                response,
            )
            self._transition(
                AuraState.SPEAKING,
                display_state=pet_display_state,
            )

            self.events.emit("speech_started", None)

            try:
                self.tts.speak(response)

            finally:
                self.speaking = False

                self.events.emit("speech_finished", None)

        except LLMRequestCancelled:
            self.llm_request_active = False
            self.events.emit("response_cancelled", None)
            print("\nAURA: Generation cancelled.")
        except Exception:
            self.logger.exception("Voice processing failed.")
            self.events.emit("voice_error", "Voice processing failed")
            print("\nAURA: Something went wrong. Check logs/aura.log.")

        finally:
            self.speaking = False
            self.processing = False

            if self.processing_lock.locked():
                self.processing_lock.release()

            # Return to the intended state after speech.
            if not self.stop_event.is_set():
                if self.state.current != AuraState.OFFLINE:
                    self._transition(final_state)

    # ---------- controller lifecycle ----------

    def start(self):
        if self.running:
            return

        self.running = True
        self.stop_event.clear()

        self._transition(AuraState.IDLE)

        self.logger.info(
            "AURA voice controller starting."
        )

        # Start the persistent microphone stream before enabling the global F8
        # listener so the 250 ms pre-roll buffer is already populated for the
        # first utterance. Audio stays in a short in-memory ring buffer until F8.
        try:
            self.recorder.start()
        except Exception:
            self.logger.exception(
                "Could not prestart the microphone stream; F8 will retry on demand."
            )

        self.listener.start()
        self._preload_thread = threading.Thread(
            target=self._preload_models,
            name="AURA-model-preload",
            daemon=True,
        )
        self._preload_thread.start()

        if self.config.assistant.wake_word_enabled is True:
            self.set_wake_word_enabled(True)

        print("\n================================")
        print("       AURA VOICE MODE")
        print("================================")
        print("Hold F8 to speak.")
        print("Release F8 when finished.")
        print("Press F9 to cancel AURA's current response.")
        print(f"Press {self.config.assistant.exit_shortcut.upper()} to exit voice mode.")
        print("ESC is left available to the active application.")
        print("--------------------------------")

    def stop(self):
        if not self.running:
            return

        self.running = False
        self.stop_event.set()

        self._transition(AuraState.STOPPING)

        self.listener.stop()
        if self.wake_detector is not None:
            self.wake_detector.stop()
        self.recording_source = None
        self.llm.cancel_current_request()
        self.tts.stop()
        self.recorder.close()

        self.logger.info(
            "AURA voice controller stopped."
        )

"""Background wake-word detection on top of AURA's existing microphone stream.

This module never opens a microphone. It subscribes to AudioRecorder frames,
runs openWakeWord on a worker thread and reports detections to its owner.
"""
import json
import logging
import queue
import threading
import time
from collections import deque
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80 ms, openWakeWord's native step
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE
DEFAULT_THRESHOLD = 0.5


def float_to_pcm16(audio: np.ndarray) -> np.ndarray:
    """Convert float audio in [-1, 1] to mono int16."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


class Framer:
    """Re-slice arbitrary microphone blocks into fixed 1280-sample frames."""

    def __init__(self):
        self._buffer = np.empty(0, dtype=np.int16)

    def push(self, pcm: np.ndarray) -> list:
        self._buffer = np.concatenate([self._buffer, pcm])
        count = len(self._buffer) // FRAME_SAMPLES
        frames = [self._buffer[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES] for i in range(count)]
        self._buffer = self._buffer[count * FRAME_SAMPLES:]
        return frames

    def clear(self):
        self._buffer = np.empty(0, dtype=np.int16)


class DetectionLogic:
    """Threshold, smoothing, temporal confirmation, cooldown and re-arm.

    Time is counted in audio frames, so runtime and offline evaluation behave
    identically.
    """

    def __init__(self, threshold: float, patience: int = 2, smoothing: int = 1,
                 cooldown_seconds: float = 2.0):
        self.threshold = threshold
        self.patience = max(1, patience)
        self.cooldown_frames = int(round(cooldown_seconds / FRAME_SECONDS))
        self._scores = deque(maxlen=max(1, smoothing))
        self._hits = 0
        self._cooldown = 0
        self._armed = True

    def update(self, score: float) -> bool:
        self._scores.append(float(score))
        value = sum(self._scores) / len(self._scores)
        if self._cooldown:
            self._cooldown -= 1
        if value < self.threshold:
            self._hits = 0
            self._armed = True
            return False
        self._hits += 1
        if self._hits < self.patience or self._cooldown or not self._armed:
            return False
        self._armed = False
        self._hits = 0
        self._cooldown = self.cooldown_frames
        return True

    def reset(self):
        """Clear score history. The cooldown deliberately survives."""
        self._scores.clear()
        self._hits = 0
        self._armed = True


class SpeechContextReset:
    """Request a wake-word context reset after idle speech has ended.

    openWakeWord uses rolling audio-feature buffers. Clearing them after a
    short VAD-confirmed pause prevents unrelated preceding speech from
    dominating the next wake-word prediction window.
    """

    def __init__(self, silence_seconds: float = 0.40):
        if silence_seconds <= 0:
            raise ValueError("silence_seconds must be greater than zero")
        self.required_silence_frames = max(
            1, int(np.ceil(silence_seconds / FRAME_SECONDS))
        )
        self.reset()

    def update(self, speech_probability: float, threshold: float) -> bool:
        """Return True once after speech followed by the configured silence."""
        if speech_probability >= threshold:
            self._speech_seen = True
            self._quiet_frames = 0
            return False

        if not self._speech_seen:
            return False

        self._quiet_frames += 1
        if self._quiet_frames >= self.required_silence_frames:
            self.reset()
            return True
        return False

    def reset(self) -> None:
        self._speech_seen = False
        self._quiet_frames = 0


class CommandEndpointer:
    """Decide when a hands-free command has finished.

    process() returns "end" (transcribe it), "cancel" (nothing was said) or None.
    """

    def __init__(self, speech_probability: Callable[[np.ndarray], float], silence_seconds=0.9,
                 start_timeout_seconds=5.0, max_seconds=15.0, vad_threshold=0.5,
                 ignore_seconds=0.3):
        self.speech_probability = speech_probability
        self.silence_seconds = silence_seconds
        self.start_timeout_seconds = start_timeout_seconds
        self.max_seconds = max_seconds
        self.vad_threshold = vad_threshold
        self.ignore_seconds = ignore_seconds  # tail of the wake word itself
        self.reset()

    def reset(self):
        self.elapsed = 0.0
        self.silence = 0.0
        self.heard_speech = False

    def process(self, frame: np.ndarray) -> Optional[str]:
        duration = len(frame) / SAMPLE_RATE
        self.elapsed += duration
        if self.elapsed <= self.ignore_seconds:
            return None
        if self.speech_probability(frame) >= self.vad_threshold:
            self.heard_speech = True
            self.silence = 0.0
        else:
            self.silence += duration
        if self.heard_speech and self.silence >= self.silence_seconds:
            return "end"
        if not self.heard_speech and self.elapsed >= self.start_timeout_seconds:
            return "cancel"
        if self.elapsed >= self.max_seconds:
            return "end" if self.heard_speech else "cancel"
        return None


def load_metadata(model_path: Path) -> dict:
    path = model_path.parent / "model_metadata.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        logging.getLogger("AURA").warning("Unreadable wake-word metadata: %s", path)
        return {}


class OpenWakeWordEngine:
    """Thin wrapper around openWakeWord 0.6.x plus its bundled Silero VAD."""

    def __init__(self, model_path: str):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Wake-word model not found: {path}")
        if path.suffix.lower() != ".onnx":
            raise ValueError(f"Wake-word model must be an .onnx file: {path}")
        from openwakeword.model import Model
        from openwakeword.vad import VAD

        self.model = Model(wakeword_models=[str(path)], inference_framework="onnx")
        self.vad = VAD()

    def score(self, frame: np.ndarray) -> float:
        return float(max(self.model.predict(frame).values()))

    def speech_probability(self, frame: np.ndarray) -> float:
        return float(self.vad.predict(frame, frame_size=640))

    def reset(self):
        self.model.reset()
        self.vad.reset_states()


class DetectorState(str, Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    LISTENING = "listening"
    SUPPRESSED = "suppressed"
    WAKE_DETECTED = "wake_detected"
    ACTIVATING = "activating"
    ERROR = "error"


class WakeWordDetector:
    """Worker-thread lifecycle around the engine and the shared recorder."""

    MAX_ENGINE_FAILURES = 5
    JOIN_TIMEOUT = 5.0

    def __init__(self, recorder, config, audio_config, *, can_detect: Callable[[], bool],
                 on_wake: Callable[[], bool], is_capturing: Callable[[], bool],
                 on_command_end: Callable[[str], None],
                 on_status: Optional[Callable[[str], None]] = None,
                 logger: Optional[logging.Logger] = None,
                 engine_factory=OpenWakeWordEngine):
        self.recorder = recorder
        self.config = config
        self.audio_config = audio_config
        self.can_detect = can_detect
        self.on_wake = on_wake
        self.is_capturing = is_capturing
        self.on_command_end = on_command_end
        self.on_status = on_status
        self.logger = logger or logging.getLogger("AURA")
        self.engine_factory = engine_factory
        self.state = DetectorState.STOPPED
        self._thread = None
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=200)
        self._lifecycle_lock = threading.Lock()
        # Makes "stop requested" atomic with listener registration and callbacks.
        self._gate = threading.RLock()
        self._listener = None
        self._last_audio = 0.0

    # ---------- lifecycle ----------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lifecycle_lock:
            if self.running:
                return
            self._stop = threading.Event()
            self._queue = queue.Queue(maxsize=200)
            self._set_state(DetectorState.STARTING)
            self._thread = threading.Thread(target=self._run, args=(self._stop, self._queue),
                                            name="AURA-wakeword", daemon=True)
            self._thread.start()

    def stop(self):
        with self._lifecycle_lock:
            thread, self._thread = self._thread, None
            with self._gate:
                self._stop.set()
                self._remove_listener(self._listener)
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=self.JOIN_TIMEOUT)
            self._set_state(DetectorState.STOPPED)

    def _set_state(self, state: DetectorState):
        if state == self.state:
            return
        self.state = state
        if self.on_status:
            try:
                self.on_status(state.value)
            except Exception:
                self.logger.exception("Wake-word status callback failed.")

    # ---------- audio ----------

    def _add_listener(self, stop: threading.Event, audio: queue.Queue):
        """Register this worker's listener, unless it has already been stopped."""

        def listener(chunk):
            # PortAudio thread: copy into the queue and nothing else.
            self._last_audio = time.monotonic()
            try:
                audio.put_nowait(chunk)
            except queue.Full:
                pass  # the worker is behind; dropping audio is safer than blocking

        with self._gate:
            if stop.is_set():
                return None
            self.recorder.add_listener(listener)
            self._listener = listener
        return listener

    def _remove_listener(self, listener):
        if listener is not None:
            self.recorder.remove_listener(listener)

    @staticmethod
    def _flush(audio: queue.Queue):
        while True:
            try:
                audio.get_nowait()
            except queue.Empty:
                return

    def _report(self, stop: threading.Event, state: DetectorState):
        """Status from a worker. A stopped worker must not overwrite newer status."""
        with self._gate:
            if not stop.is_set():
                self._set_state(state)

    def _call(self, stop: threading.Event, callback, *args):
        with self._gate:
            if not stop.is_set():
                callback(*args)

    # ---------- worker ----------

    def _load(self):
        if self.audio_config.sample_rate != SAMPLE_RATE or self.audio_config.channels != 1:
            raise ValueError("Wake word requires audio.sample_rate 16000 and audio.channels 1.")
        engine = self.engine_factory(self.config.model_path)
        metadata = load_metadata(Path(self.config.model_path))
        threshold = self.config.threshold
        if threshold is None:
            threshold = metadata.get("threshold")
            if threshold is None and metadata.get("calibrated") is False:
                raise ValueError(
                    "This model failed threshold calibration (see model_metadata.json). "
                    "Retrain it, or set wakeword.threshold yourself to override.")
        if threshold is None:
            threshold = DEFAULT_THRESHOLD
            self.logger.warning("No calibrated wake-word threshold; using %.2f.", threshold)
        logic = DetectionLogic(float(threshold), self.config.patience, self.config.smoothing,
                               self.config.cooldown_seconds)
        endpointer = CommandEndpointer(
            engine.speech_probability, self.config.silence_seconds,
            self.config.start_timeout_seconds, self.config.max_command_seconds,
            self.config.vad_threshold,
        )
        return engine, logic, endpointer

    def _run(self, stop: threading.Event, audio: queue.Queue):
        listener = None
        try:
            try:
                engine, logic, endpointer = self._load()
            except Exception:
                self.logger.exception("Wake-word detector could not start. F8 still works.")
                self._report(stop, DetectorState.ERROR)
                return
            listener = self._add_listener(stop, audio)
            if listener is not None:
                self._listen(stop, audio, engine, logic, endpointer)
        except Exception:
            self.logger.exception("Wake-word thread failed. F8 still works.")
            self._report(stop, DetectorState.ERROR)
        finally:
            self._remove_listener(listener)

    def _listen(self, stop, audio, engine, logic, endpointer):
        self._last_audio = time.monotonic()
        framer = Framer()
        mode = None  # "listen", "capture" or "suppressed"
        resume_at = 0.0
        failures = restarts = 0
        next_restart = 0.0
        speech_context = SpeechContextReset()

        while not stop.is_set():
            try:
                capturing = self.is_capturing()
                new_mode = "capture" if capturing else "listen" if self.can_detect() else "suppressed"
                if new_mode != mode:
                    if new_mode == "suppressed":
                        self._report(stop, DetectorState.SUPPRESSED)
                    else:
                        # Keep queued audio when moving straight from wake to capture.
                        if mode != "listen" or new_mode != "capture":
                            self._flush(audio)
                        framer.clear()
                        engine.reset()
                        logic.reset()
                        endpointer.reset()
                        speech_context.reset()
                        if new_mode == "listen":
                            resume_at = time.monotonic() + self.config.resume_delay_seconds
                    self._last_audio = time.monotonic()
                    mode = new_mode

                if mode == "suppressed":
                    self._flush(audio)
                    stop.wait(0.05)
                    continue

                # Microphone watchdog.
                now = time.monotonic()
                if now - self._last_audio > self.config.stall_seconds:
                    if capturing:
                        self.logger.error("Microphone stopped delivering audio during a command.")
                        self._call(stop, self.on_command_end, "cancel")
                        continue
                    self._report(stop, DetectorState.ERROR)
                    if now >= next_restart:
                        restarts += 1
                        next_restart = now + min(30, 2 ** min(restarts, 5))
                        self._restart_microphone()

                try:
                    chunk = audio.get(timeout=0.05)
                except queue.Empty:
                    continue
                restarts = 0

                for frame in framer.push(float_to_pcm16(chunk)):
                    if stop.is_set():
                        break
                    if mode == "capture":
                        result = endpointer.process(frame)
                        if result:
                            self._call(stop, self.on_command_end, result)
                            break
                        continue
                    if time.monotonic() < resume_at:
                        continue
                    self._report(stop, DetectorState.LISTENING)

                    # Track ordinary speech while idle. Once it has ended and
                    # VAD confirms a short silence, clear openWakeWord's rolling
                    # feature history so the next phrase starts with clean context.
                    speech_probability = engine.speech_probability(frame)
                    if speech_context.update(
                        speech_probability, self.config.vad_threshold
                    ):
                        engine.reset()
                        logic.reset()
                        if self.config.debug:
                            self.logger.debug(
                                "Wake-word feature context reset after idle speech."
                            )

                    score = engine.score(frame)
                    if self.config.debug and score > 0.1:
                        self.logger.info("Wake-word score %.3f", score)
                    if logic.update(score):
                        self.logger.info("Wake word detected (score %.3f).", score)
                        self._report(stop, DetectorState.WAKE_DETECTED)
                        self._report(stop, DetectorState.ACTIVATING)
                        self._call(stop, self.on_wake)
                        break
                failures = 0
            except Exception:
                failures += 1
                self.logger.exception("Wake-word processing error.")
                if failures >= self.MAX_ENGINE_FAILURES:
                    self.logger.error("Wake word disabled after repeated errors. F8 still works.")
                    if self.is_capturing():
                        self._call(stop, self.on_command_end, "cancel")
                    self._report(stop, DetectorState.ERROR)
                    return
                stop.wait(0.2)

    def _restart_microphone(self):
        try:
            if self.recorder.restart():
                self._last_audio = time.monotonic()
                self.logger.info("Microphone stream reopened.")
        except Exception:
            self.logger.exception("Microphone restart failed; will retry.")

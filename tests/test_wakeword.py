import json
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

import audio.recorder as recorder_module
import audio.voice_controller as voice_module
from audio.recorder import AudioRecorder
from audio.wakeword import (FRAME_SAMPLES, CommandEndpointer, DetectionLogic, DetectorState,
                            Framer, OpenWakeWordEngine, WakeWordDetector, float_to_pcm16,
                            load_metadata)
from core.config import AudioConfig, AURAConfig, WakeWordConfig
from core.state import AuraState


def wait_for(condition, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def block(level=0.0, samples=FRAME_SAMPLES):
    return np.full((samples, 1), level, np.float32)


class FakeRecorder:
    def __init__(self):
        self.listeners, self.restarts = [], []

    def add_listener(self, listener):
        self.listeners.append(listener)

    def remove_listener(self, listener):
        if listener in self.listeners:
            self.listeners.remove(listener)

    def restart(self):
        self.restarts.append(True)
        return True

    def feed(self, chunk):
        for listener in list(self.listeners):
            listener(chunk)


class FakeEngine:
    """Score and speech probability follow the frame's amplitude."""

    def __init__(self, path):
        self.resets = 0

    def score(self, frame):
        return 0.9 if frame.max() > 20000 else 0.0

    def speech_probability(self, frame):
        return 1.0 if frame.max() > 10000 else 0.0

    def reset(self):
        self.resets += 1


class Harness:
    def __init__(self, engine_factory=FakeEngine, **settings):
        self.recorder = FakeRecorder()
        self.allowed, self.capturing = True, False
        self.wakes, self.ends, self.statuses = 0, [], []
        self.detector = WakeWordDetector(
            self.recorder,
            WakeWordConfig(threshold=0.5, resume_delay_seconds=0, **settings),
            AudioConfig(),
            can_detect=lambda: self.allowed and not self.capturing,
            on_wake=self._wake,
            is_capturing=lambda: self.capturing,
            on_command_end=self._end,
            on_status=self.statuses.append,
            engine_factory=engine_factory,
        )

    def _wake(self):
        self.wakes += 1
        self.capturing = True

    def _end(self, result):
        self.ends.append(result)
        self.capturing = False

    def start(self):
        self.detector.start()
        assert wait_for(lambda: self.detector.state == DetectorState.LISTENING or self.feed_silence())

    def feed_silence(self):
        self.recorder.feed(block())
        return False

    def say(self, level, frames):
        for _ in range(frames):
            self.recorder.feed(block(level))
            time.sleep(0.005)


@pytest.fixture
def harness():
    created = Harness()
    yield created
    created.detector.stop()


def test_pcm_conversion_clips_and_flattens():
    pcm = float_to_pcm16(np.array([[2.0], [-2.0], [0.0], [np.nan]], np.float32))
    assert pcm.dtype == np.int16
    assert pcm.tolist() == [32767, -32767, 0, 0]


def test_framer_handles_empty_and_uneven_blocks():
    framer = Framer()
    assert framer.push(np.empty(0, np.int16)) == []
    assert framer.push(np.zeros(1000, np.int16)) == []
    frames = framer.push(np.zeros(2000, np.int16))
    assert [len(f) for f in frames] == [FRAME_SAMPLES, FRAME_SAMPLES]


def test_threshold_and_consecutive_frames():
    logic = DetectionLogic(0.5, patience=2, cooldown_seconds=0)
    assert [logic.update(s) for s in (0.4, 0.9, 0.1, 0.9, 0.9)] == [False] * 4 + [True]


def test_sustained_score_fires_once_and_cooldown_blocks_repeat():
    logic = DetectionLogic(0.5, patience=1, cooldown_seconds=0.4)  # 5 frames
    assert sum(logic.update(0.9) for _ in range(20)) == 1
    logic.update(0.0)
    assert logic.update(0.9) is True
    logic.update(0.0)
    assert logic.update(0.9) is False  # still cooling down


def test_smoothing_suppresses_single_spike():
    logic = DetectionLogic(0.5, patience=1, smoothing=3)
    assert not any(logic.update(s) for s in (0.0, 0.0, 0.9, 0.0))


@pytest.mark.parametrize("probabilities,expected", [
    ([1] * 5 + [0] * 20, "end"),
    ([0] * 100, "cancel"),
    ([1] * 300, "end"),
])
def test_endpointer(probabilities, expected):
    values = iter(probabilities)
    endpointer = CommandEndpointer(lambda frame: next(values), ignore_seconds=0)
    results = (endpointer.process(np.zeros(FRAME_SAMPLES, np.int16)) for _ in probabilities)
    assert next(r for r in results if r) == expected


def test_missing_and_wrong_format_models(tmp_path):
    with pytest.raises(FileNotFoundError):
        OpenWakeWordEngine(str(tmp_path / "none.onnx"))
    wrong = tmp_path / "model.tflite"
    wrong.write_bytes(b"x")
    with pytest.raises(ValueError):
        OpenWakeWordEngine(str(wrong))


def test_corrupt_model_is_rejected(tmp_path):
    pytest.importorskip("openwakeword")
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"not a model")
    with pytest.raises(Exception):
        OpenWakeWordEngine(str(bad))


def test_metadata_is_optional_and_tolerates_damage(tmp_path):
    model = tmp_path / "m.onnx"
    assert load_metadata(model) == {}
    (tmp_path / "model_metadata.json").write_text("{broken")
    assert load_metadata(model) == {}
    (tmp_path / "model_metadata.json").write_text(json.dumps({"threshold": 0.7}))
    assert load_metadata(model)["threshold"] == 0.7


def test_configuration_defaults_and_validation():
    config = AURAConfig.model_validate({})
    assert config.assistant.wake_word_enabled is False
    assert config.wakeword.threshold is None
    with pytest.raises(ValidationError):
        WakeWordConfig(threshold=1.5)


def test_detects_then_captures_then_resumes(harness):
    harness.start()
    harness.say(0.9, 4)
    assert wait_for(lambda: harness.wakes == 1)
    time.sleep(0.1)
    harness.say(0.5, 8)
    harness.say(0.0, 20)
    assert wait_for(lambda: harness.ends == ["end"])
    assert wait_for(lambda: harness.feed_silence() or harness.detector.state == DetectorState.LISTENING)
    assert harness.wakes == 1


def test_negative_audio_does_not_wake(harness):
    harness.start()
    harness.say(0.3, 20)
    time.sleep(0.1)
    assert harness.wakes == 0


def test_suppressed_audio_is_never_scored(harness):
    harness.start()
    harness.allowed = False
    assert wait_for(lambda: harness.detector.state == DetectorState.SUPPRESSED)
    harness.say(0.9, 10)
    harness.allowed = True
    time.sleep(0.2)
    assert harness.wakes == 0


def test_start_stop_restart_cleans_up(harness):
    harness.start()
    harness.detector.start()  # idempotent
    assert len(harness.recorder.listeners) == 1
    harness.detector.stop()
    assert not harness.detector.running and harness.recorder.listeners == []
    assert harness.detector.state == DetectorState.STOPPED
    harness.start()
    assert harness.detector.running


def test_load_failure_reports_error_without_raising():
    harness = Harness(engine_factory=MagicMock(side_effect=FileNotFoundError("missing")))
    harness.detector.start()
    assert wait_for(lambda: harness.detector.state == DetectorState.ERROR)
    assert harness.recorder.listeners == []


def test_stalled_microphone_is_restarted():
    harness = Harness(stall_seconds=1.0)
    harness.start()
    assert wait_for(lambda: harness.recorder.restarts, timeout=4)
    harness.detector.stop()


def test_recorder_listener_failure_does_not_lose_audio():
    recorder = AudioRecorder(config=AURAConfig())
    received = []
    recorder.add_listener(MagicMock(side_effect=RuntimeError))
    recorder.add_listener(received.append)
    recorder._audio_callback(block(0.1), FRAME_SAMPLES, None, None)
    assert len(received) == 1 and recorder._pre_roll_samples == FRAME_SAMPLES


def test_recorder_restart_reopens_stream_and_keeps_listeners(monkeypatch):
    streams = []
    monkeypatch.setattr(recorder_module.sd, "InputStream",
                        lambda **kwargs: streams.append(MagicMock()) or streams[-1])
    recorder = AudioRecorder(config=AURAConfig())
    recorder.add_listener(print)
    recorder.start()
    recorder.restart()
    assert len(streams) == 2
    streams[0].close.assert_called_once()
    assert recorder._listeners == [print]


# ---------- VoiceController integration ----------


@pytest.fixture
def controller(monkeypatch):
    for name in ("AudioRecorder", "SpeechToText", "TextToSpeech"):
        monkeypatch.setattr(voice_module, name, lambda logger, config=None: MagicMock())
    monkeypatch.setattr(voice_module, "PushToTalk", lambda **kwargs: MagicMock())
    llm = MagicMock()
    llm.config = AURAConfig()
    created = voice_module.VoiceController(llm=llm)
    created.running = True
    return created


def run_threads_inline(monkeypatch):
    class Inline:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(threading, "Thread", Inline)


def test_wake_runs_existing_pipeline(controller, monkeypatch):
    run_threads_inline(monkeypatch)
    controller.recorder.stop_recording.return_value = np.ones(16000, np.float32)
    controller.stt.transcribe.return_value = "Ahura, what time is it on Mars?"
    controller.llm.chat.return_value = "No idea."
    assert controller.activate_from_wake_word()
    controller._finish_wake_recording("end")
    controller.llm.chat.assert_called_once_with("what time is it on Mars?")
    controller.tts.speak.assert_called_once_with("No idea.")
    assert controller.state.current == AuraState.IDLE
    assert controller.recording_source is None


def test_no_duplicate_or_busy_activation(controller):
    assert controller.activate_from_wake_word()
    assert not controller.activate_from_wake_word()
    controller.cancel_wake_recording()
    controller.speaking = True
    assert not controller.activate_from_wake_word()
    controller.recorder.start_recording.assert_called_once()


def test_silent_wake_from_standby_returns_to_standby(controller):
    controller.enter_standby()
    assert controller.activate_from_wake_word()
    controller._finish_wake_recording("cancel")
    assert controller.state.current == AuraState.STANDBY
    controller.stt.transcribe.assert_not_called()


def test_f9_cancels_hands_free_recording(controller):
    controller.activate_from_wake_word()
    controller.interrupt_speech()
    assert controller.recording_source is None
    assert controller.state.current == AuraState.IDLE


def test_f8_takes_over_hands_free_recording(controller, monkeypatch):
    monkeypatch.setattr(controller, "_process_audio", lambda: None)
    controller.activate_from_wake_word()
    controller.start_recording()
    assert controller.recording_source == "ptt"
    controller._finish_wake_recording("end")  # ignored: F8 owns it now
    assert controller.state.current == AuraState.LISTENING
    controller.stop_recording()
    assert controller.state.current == AuraState.THINKING
    controller.recorder.start_recording.assert_called_once()


def test_push_to_talk_blocks_wake(controller):
    controller.start_recording()
    assert not controller._can_detect_wake_word()


def test_detector_not_created_when_disabled(controller):
    controller.running = False
    controller.start()
    assert controller.wake_detector is None
    controller.stop()


def test_detection_paused_while_tts_plays(controller, monkeypatch):
    seen = []
    controller.recorder.stop_recording.return_value = np.ones(16000, np.float32)
    controller.stt.transcribe.return_value = "hello"
    controller.llm.chat.return_value = "hi"
    controller.tts.speak.side_effect = lambda _: seen.append(controller._can_detect_wake_word())
    controller._process_audio()
    assert seen == [False]
    assert controller._can_detect_wake_word()


# ---------- regressions ----------


def test_stop_during_slow_model_load_registers_no_listener(monkeypatch):
    loading, release = threading.Event(), threading.Event()

    def slow_engine(path):
        loading.set()
        release.wait(5)
        return FakeEngine(path)

    monkeypatch.setattr(WakeWordDetector, "JOIN_TIMEOUT", 0.05, raising=False)
    harness = Harness(engine_factory=slow_engine)
    harness.detector.start()
    worker = harness.detector._thread
    assert loading.wait(2)
    harness.detector.stop()
    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert harness.recorder.listeners == []
    assert harness.detector.state == DetectorState.STOPPED


def test_listener_removed_when_worker_crashes():
    class Broken(Harness):
        def _wake(self):
            raise RuntimeError("boom")

    harness = Broken()
    harness.detector.MAX_ENGINE_FAILURES = 1
    harness.start()
    harness.say(0.9, 4)
    assert wait_for(lambda: not harness.detector.running)
    assert harness.recorder.listeners == []
    assert harness.detector.state == DetectorState.ERROR


def test_microphone_recovers_after_failed_reopen(monkeypatch):
    attempts = []

    def open_stream(**kwargs):
        attempts.append(1)
        if len(attempts) == 2:
            raise OSError("device gone")
        return MagicMock()

    monkeypatch.setattr(recorder_module.sd, "InputStream", open_stream)
    recorder = AudioRecorder(config=AURAConfig())
    recorder.start()
    with pytest.raises(OSError):
        recorder.restart()
    assert recorder.stream is None
    assert recorder.restart() is True and recorder.stream is not None


def test_no_restart_while_recording():
    recorder = AudioRecorder(config=AURAConfig())
    recorder.recording = True
    assert recorder.restart() is False


def test_detector_returns_to_listening_when_audio_resumes():
    harness = Harness(stall_seconds=1.0)
    harness.start()
    assert wait_for(lambda: harness.detector.state == DetectorState.ERROR, timeout=4)
    assert wait_for(lambda: harness.feed_silence()
                    or harness.detector.state == DetectorState.LISTENING)
    harness.detector.stop()


@pytest.mark.parametrize("fired_frames,hit,early", [
    ([5], 0.0, 1.0),       # leading silence only
    ([30], 1.0, 0.0),      # during the phrase
    ([5, 30], 1.0, 1.0),   # both
])
def test_leading_silence_is_not_a_true_positive(fired_frames, hit, early):
    evaluation = pytest.importorskip("wakeword.evaluate")
    scores = np.zeros(50)
    scores[fired_frames] = 0.9
    stats = evaluation.true_positive_stats(
        [{
            "scores": scores,
            "speech_start": 2.0,
            "speech_end": 2.8,
            "group": "aura",
            "actual_snr_db": None,
        }],
        0.5,
        patience=1,
        cooldown=0,
    )
    assert stats["true_positive_rate"] == hit
    assert stats["early_false_detection_rate"] == early


def sweep_report(false_per_hour, recall, hours=3.0):
    return {"continuous_negative_hours": hours, "sweep": [
        {"threshold": t, "false_activations_per_hour": f,
         "conditions": {"clean": {"true_positive_rate": r}}}
        for t, f, r in zip((0.3, 0.6, 0.9), false_per_hour, recall)]}


@pytest.mark.parametrize("false_per_hour,recall,expected", [
    ((9, 0.2, 0), (1, 0.9, 0.5), 0.6),
    ((9, 5, 2), (1, 1, 1), None),       # too many false wakes everywhere
    ((9, 2, 0), (1, 1, 0.1), None),     # quiet only because it misses
])
def test_threshold_failure_is_explicit(false_per_hour, recall, expected):
    train = pytest.importorskip("wakeword.train")
    result = train.calibrate(sweep_report(false_per_hour, recall), 0.5, 0.8)
    assert result["threshold"] == expected
    assert result["calibrated"] is (expected is not None)


def test_short_validation_audio_is_flagged():
    train = pytest.importorskip("wakeword.train")
    report = sweep_report((0, 0, 0), (1, 1, 1), hours=0.1)
    assert train.calibrate(report, 0.5, 0.8)["enough_audio"] is False


def test_uncalibrated_model_needs_explicit_threshold(tmp_path):
    (tmp_path / "model_metadata.json").write_text(
        json.dumps({"threshold": None, "calibrated": False}))
    harness = Harness()
    harness.detector.config = WakeWordConfig(model_path=str(tmp_path / "m.onnx"))
    with pytest.raises(ValueError, match="calibration"):
        harness.detector._load()
    harness.detector.config = WakeWordConfig(model_path=str(tmp_path / "m.onnx"), threshold=0.7)
    assert harness.detector._load()[1].threshold == 0.7

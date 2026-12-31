
from unittest.mock import MagicMock

import pytest

import audio.voice_controller as voice_module
from audio.voice_controller import VoiceController
from core.state import AuraState


@pytest.fixture
def controller(monkeypatch):
    monkeypatch.setattr(
        voice_module, "AudioRecorder", lambda logger, config=None: MagicMock()
    )
    monkeypatch.setattr(
        voice_module, "SpeechToText", lambda logger, config=None: MagicMock()
    )
    monkeypatch.setattr(
        voice_module, "TextToSpeech", lambda logger, config=None: MagicMock()
    )
    monkeypatch.setattr(
        voice_module, "PushToTalk", lambda **kwargs: MagicMock()
    )

    return VoiceController(llm=MagicMock())


def test_initial_state_is_idle(controller):
    assert controller.state.current == AuraState.IDLE


def test_transition_updates_state(controller):
    controller._transition(AuraState.LISTENING)

    assert controller.state.current == AuraState.LISTENING


def test_transition_emits_event(controller):
    received = []

    controller.events.subscribe(
        "state_changed",
        lambda data: received.append(data),
    )

    controller._transition(AuraState.THINKING)

    assert received == [
        {"previous": "idle", "current": "thinking"}
    ]


def test_same_state_does_not_emit_duplicate_event(controller):
    received = []

    controller.events.subscribe(
        "state_changed",
        lambda data: received.append(data),
    )

    controller._transition(AuraState.IDLE)

    assert received == []


def test_can_enter_standby_state(controller):
    controller._transition(AuraState.STANDBY)

    assert controller.state.current == AuraState.STANDBY


def test_can_enter_offline_state(controller):
    controller._transition(AuraState.OFFLINE)

    assert controller.state.current == AuraState.OFFLINE


def test_standby_transition_emits_event(controller):
    received = []

    controller.events.subscribe(
        "state_changed",
        lambda data: received.append(data),
    )

    controller._transition(AuraState.STANDBY)

    assert received == [
        {"previous": "idle", "current": "standby"}
    ]


def test_request_exit_sets_stopping_state(controller):
    controller.request_exit()

    assert controller.state.current == AuraState.STOPPING
    assert controller.stop_event.is_set()
    controller.tts.stop.assert_called_once()


def test_speech_interruption_does_not_stop_controller(controller):
    controller.speaking = True

    controller.interrupt_speech()

    controller.tts.stop.assert_called_once()
    assert not controller.stop_event.is_set()
    assert controller.state.current == AuraState.IDLE


# Standby and wake-up tests


def test_enter_standby(controller):
    controller.enter_standby()

    assert controller.state.current == AuraState.STANDBY


def test_wake_up_from_standby(controller):
    controller.enter_standby()

    controller.wake_up()

    assert controller.state.current == AuraState.IDLE


def test_wake_up_does_not_change_active_state(controller):
    controller.wake_up()

    assert controller.state.current == AuraState.IDLE


def test_standby_state_persists_after_goodbye_speech(controller):
    controller.recorder.stop_recording.return_value = MagicMock(size=16000)
    controller.stt.transcribe.return_value = "bye aura"

    controller.tts.speak.side_effect = (
        lambda response: assert_standby_during_speech(controller)
    )

    controller._process_audio()

    controller.tts.speak.assert_called_once_with(
        "Entering standby. See you later."
    )
    assert controller.state.current == AuraState.STANDBY


def assert_standby_during_speech(controller):
    assert controller.state.current == AuraState.SPEAKING


# Shutdown confirmation tests


def test_shutdown_request_requires_confirmation(controller):
    controller.request_shutdown()

    assert controller.shutdown_pending is True
    assert not controller.stop_event.is_set()


def test_incorrect_shutdown_confirmation_does_not_exit(controller):
    controller.request_shutdown()

    result = controller.confirm_shutdown("cancel")

    assert result is False
    assert not controller.stop_event.is_set()


def test_correct_shutdown_confirmation_exits(controller):
    controller.request_shutdown()

    result = controller.confirm_shutdown("confirm shutdown")

    assert result is True
    assert controller.stop_event.is_set()
    assert controller.state.current == AuraState.STOPPING

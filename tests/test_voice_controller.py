from unittest.mock import MagicMock

import pytest

import audio.voice_controller as voice_module
from audio.voice_controller import VoiceController
from core.state import AuraState


@pytest.fixture
def controller(monkeypatch):
    monkeypatch.setattr(
        voice_module, "AudioRecorder", lambda logger: MagicMock()
    )
    monkeypatch.setattr(
        voice_module, "SpeechToText", lambda logger: MagicMock()
    )
    monkeypatch.setattr(
        voice_module, "TextToSpeech", lambda logger: MagicMock()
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
        {
            "previous": "idle",
            "current": "thinking",
        }
    ]


def test_same_state_does_not_emit_duplicate_event(controller):
    received = []

    controller.events.subscribe(
        "state_changed",
        lambda data: received.append(data),
    )

    controller._transition(AuraState.IDLE)

    assert received == []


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

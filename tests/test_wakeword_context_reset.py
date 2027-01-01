import pytest

from audio.wakeword import FRAME_SECONDS, SpeechContextReset


def test_context_reset_waits_for_speech_then_silence():
    tracker = SpeechContextReset(silence_seconds=0.40)

    assert tracker.update(0.0, 0.5) is False  # silence before any speech
    assert tracker.update(0.9, 0.5) is False  # speech begins

    required = tracker.required_silence_frames
    for _ in range(required - 1):
        assert tracker.update(0.0, 0.5) is False

    assert tracker.update(0.0, 0.5) is True


def test_new_speech_restarts_silence_count():
    tracker = SpeechContextReset(silence_seconds=0.40)
    tracker.update(0.9, 0.5)

    for _ in range(tracker.required_silence_frames - 1):
        assert tracker.update(0.0, 0.5) is False

    assert tracker.update(0.8, 0.5) is False
    for _ in range(tracker.required_silence_frames - 1):
        assert tracker.update(0.0, 0.5) is False
    assert tracker.update(0.0, 0.5) is True


def test_context_reset_is_one_shot_until_more_speech():
    tracker = SpeechContextReset(silence_seconds=0.40)
    tracker.update(0.9, 0.5)

    for _ in range(tracker.required_silence_frames):
        result = tracker.update(0.0, 0.5)

    assert result is True
    assert tracker.update(0.0, 0.5) is False


def test_silence_window_is_rounded_up_to_whole_frames():
    tracker = SpeechContextReset(silence_seconds=FRAME_SECONDS * 4 + 0.001)
    assert tracker.required_silence_frames == 5


def test_invalid_silence_window_is_rejected():
    with pytest.raises(ValueError):
        SpeechContextReset(silence_seconds=0)

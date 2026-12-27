from types import SimpleNamespace
from unittest.mock import MagicMock
import threading

import numpy as np
import pytest

from audio.stt import SpeechToText


@pytest.fixture
def stt():
    instance = SpeechToText.__new__(SpeechToText)

    instance.audio_config = SimpleNamespace(
        sample_rate=16000,
        channels=1,
        input_device=1,
    )

    instance.stt_config = SimpleNamespace(
        model="base",
        device="cpu",
        compute_type="int8",
        language="en",
        beam_size=5,
        vad_filter=True,
    )

    instance.logger = MagicMock()
    instance.model = None
    instance._model_lock = threading.Lock()

    instance.max_no_speech_prob = 0.6
    instance.min_avg_logprob = -1.0
    instance.max_compression_ratio = 2.4
    instance.min_audio_rms = 0.005

    return instance


def make_segment(
    text,
    no_speech_prob=0.1,
    avg_logprob=-0.4,
    compression_ratio=1.0,
):
    return SimpleNamespace(
        text=text,
        no_speech_prob=no_speech_prob,
        avg_logprob=avg_logprob,
        compression_ratio=compression_ratio,
    )


def test_empty_audio_returns_empty_string(stt):
    result = stt.transcribe(np.array([], dtype=np.float32))

    assert result == ""


def test_silence_returns_empty_string(stt):
    audio = np.zeros(16000, dtype=np.float32)

    result = stt.transcribe(audio)

    assert result == ""
    assert stt.model is None


def test_invalid_audio_rejected(stt):
    audio = np.array([0.1, np.nan, 0.2], dtype=np.float32)

    with pytest.raises(ValueError, match="invalid samples"):
        stt.transcribe(audio)


def test_infinite_audio_rejected(stt):
    audio = np.array([0.1, np.inf, 0.2], dtype=np.float32)

    with pytest.raises(ValueError, match="invalid samples"):
        stt.transcribe(audio)


def test_load_model_only_once(stt, monkeypatch):
    import audio.stt as stt_module

    mock_model = MagicMock()
    mock_constructor = MagicMock(return_value=mock_model)

    monkeypatch.setattr(
        stt_module,
        "WhisperModel",
        mock_constructor,
    )

    stt.load_model()
    stt.load_model()

    mock_constructor.assert_called_once_with(
        "base",
        device="cpu",
        compute_type="int8",
    )


def test_transcription_returns_recognized_text(stt):
    stt.model = MagicMock()

    stt.model.transcribe.return_value = (
        iter([
            make_segment(" Hello "),
            make_segment(" AURA "),
            make_segment(" "),
        ]),
        None,
    )

    audio = np.ones(16000, dtype=np.float32) * 0.1

    result = stt.transcribe(audio)

    assert result == "Hello AURA"

    stt.model.transcribe.assert_called_once()


def test_transcription_uses_expected_settings(stt):
    stt.model = MagicMock()

    stt.model.transcribe.return_value = (
        iter([make_segment(" Testing ")]),
        None,
    )

    audio = np.ones(16000, dtype=np.float32) * 0.1

    stt.transcribe(audio)

    _, kwargs = stt.model.transcribe.call_args

    assert kwargs["language"] == "en"
    assert kwargs["beam_size"] == 5
    assert kwargs["vad_filter"] is True
    assert kwargs["condition_on_previous_text"] is False


def test_rejects_high_no_speech_probability(stt):
    stt.model = MagicMock()

    stt.model.transcribe.return_value = (
        iter([
            make_segment("Unreliable speech", no_speech_prob=0.9),
            make_segment("Hello AURA"),
        ]),
        None,
    )

    audio = np.ones(16000, dtype=np.float32) * 0.1

    assert stt.transcribe(audio) == "Hello AURA"


def test_rejects_low_log_probability(stt):
    stt.model = MagicMock()

    stt.model.transcribe.return_value = (
        iter([
            make_segment("Unreliable speech", avg_logprob=-1.5),
            make_segment("Hello"),
        ]),
        None,
    )

    audio = np.ones(16000, dtype=np.float32) * 0.1

    assert stt.transcribe(audio) == "Hello"


def test_rejects_high_compression_ratio(stt):
    stt.model = MagicMock()

    stt.model.transcribe.return_value = (
        iter([
            make_segment("Repeated hallucination", compression_ratio=3.0),
            make_segment("Hello AURA"),
        ]),
        None,
    )

    audio = np.ones(16000, dtype=np.float32) * 0.1

    assert stt.transcribe(audio) == "Hello AURA"


def test_rejects_all_unreliable_segments(stt):
    stt.model = MagicMock()

    stt.model.transcribe.return_value = (
        iter([
            make_segment("Noise", no_speech_prob=0.9),
            make_segment("Unclear", avg_logprob=-1.5),
            make_segment("Repeated", compression_ratio=3.0),
        ]),
        None,
    )

    audio = np.ones(16000, dtype=np.float32) * 0.1

    assert stt.transcribe(audio) == ""
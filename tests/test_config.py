import pytest

from core.config import load_config


def test_config_loads():
    config = load_config()
    assert config.app.name == "AURA"
    assert config.llm.provider == "openai_compatible"
    assert config.llm.base_url == "http://127.0.0.1:10100/inference/v1"
    assert config.llm.model == "qwen-local"
    assert config.llm.max_history_turns == 12
    assert config.assistant.exit_shortcut == "ctrl+alt+shift+q"


def test_config_audio_settings():
    config = load_config()
    assert config.audio.sample_rate == 16000
    assert config.audio.channels == 1


def test_config_tool_limit():
    config = load_config()
    assert config.assistant.max_tool_iterations == 3


def test_tasks_config_rejects_non_hhmm_clock_values():
    from pydantic import ValidationError
    from core.config import TasksConfig

    for value in ("9:00", "09:0", "24:00", "12:60", "0900"):
        with pytest.raises(ValidationError):
            TasksConfig(daily_briefing_time=value)

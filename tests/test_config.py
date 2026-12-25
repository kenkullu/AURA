from core.config import load_config


def test_config_loads():
    config = load_config()

    assert config.app.name == "AURA"
    assert config.llm.provider == "ollama"
    assert config.llm.model == "qwen3:4b"


def test_config_audio_settings():
    config = load_config()

    assert config.audio.sample_rate == 16000
    assert config.audio.channels == 1


def test_config_tool_limit():
    config = load_config()

    assert config.assistant.max_tool_iterations == 3
"""Portable test defaults and lightweight hardware-library stubs.

Unit tests must not open microphones, load ML models, or require a desktop.
Set AURA_RUN_INTEGRATION_TESTS=1 to run tests that require a live local model.
"""

import os
import sys
import tempfile
import types
from pathlib import Path

import pytest
import yaml


_TEST_ROOT = Path(tempfile.mkdtemp(prefix="aura-pytest-"))
_TEST_CONFIG = _TEST_ROOT / "config.yaml"
_TEST_CONFIG.write_text(yaml.safe_dump({
    "app": {"name": "AURA", "version": "0.1.0", "debug": False},
    "llm": {
        "provider": "openai_compatible",
        "base_url": "http://127.0.0.1:10100/inference/v1",
        "model": "qwen-local",
        "temperature": 0.7,
        "num_ctx": 8192,
        "max_tokens": 512,
        "max_history_turns": 12,
        "timeout": 5,
    },
    "audio": {
        "input_device": None,
        "output_device": None,
        "sample_rate": 16000,
        "channels": 1,
        "stt": {"model": "base", "device": "cpu", "compute_type": "int8", "language": "en"},
        "tts": {"model_path": "missing-test-voice.onnx"},
    },
    "assistant": {"max_tool_iterations": 3, "exit_shortcut": "ctrl+alt+shift+q"},
    "memory": {"enabled": True, "database_path": str(_TEST_ROOT / "memory.db")},
    "tasks": {"enabled": True, "database_path": str(_TEST_ROOT / "tasks.db")},
    "logging": {"level": "INFO", "directory": str(_TEST_ROOT / "logs")},
    "applications": {
        "chrome": "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "vscode": "C:/Program Files/Microsoft VS Code/Code.exe",
        "notepad": "C:/Windows/System32/notepad.exe",
        "explorer": "C:/Windows/explorer.exe",
    },
}, sort_keys=False), encoding="utf-8")
os.environ["AURA_CONFIG_PATH"] = str(_TEST_CONFIG)


def _install_stub(name, module):
    if name not in sys.modules:
        sys.modules[name] = module


# sounddevice is hardware-backed. Tests mock its calls rather than requiring PortAudio.
try:
    import sounddevice  # noqa: F401
except ImportError:
    sd = types.ModuleType("sounddevice")
    sd.PortAudioError = RuntimeError
    sd.rec = lambda *args, **kwargs: None
    sd.wait = lambda *args, **kwargs: None
    sd.play = lambda *args, **kwargs: None
    sd.stop = lambda *args, **kwargs: None
    class _InputStream:
        def __init__(self, *args, **kwargs): self.callback = kwargs.get("callback")
        def start(self): return None
        def stop(self): return None
        def close(self): return None
    sd.InputStream = _InputStream
    _install_stub("sounddevice", sd)

try:
    import faster_whisper  # noqa: F401
except ImportError:
    fw = types.ModuleType("faster_whisper")
    class _WhisperModel:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("faster-whisper is unavailable in this test environment")
    fw.WhisperModel = _WhisperModel
    _install_stub("faster_whisper", fw)

try:
    import piper_tts  # noqa: F401
except ImportError:
    piper = types.ModuleType("piper_tts")
    class _PiperVoice:
        @classmethod
        def load(cls, *args, **kwargs):
            raise RuntimeError("Piper is unavailable in this test environment")
    class _SynthesisConfig:
        def __init__(self, *args, **kwargs): pass
    piper.PiperVoice = _PiperVoice
    piper.SynthesisConfig = _SynthesisConfig
    _install_stub("piper_tts", piper)

try:
    import pynput  # noqa: F401
except ImportError:
    pynput = types.ModuleType("pynput")
    keyboard = types.ModuleType("pynput.keyboard")
    class _Key:
        esc = "esc"
        f8 = "f8"
        f9 = "f9"
        ctrl = "ctrl"
        ctrl_l = "ctrl_l"
        ctrl_r = "ctrl_r"
        alt = "alt"
        alt_l = "alt_l"
        alt_r = "alt_r"
        shift = "shift"
        shift_l = "shift_l"
        shift_r = "shift_r"
    class _Listener:
        def __init__(self, *args, **kwargs): pass
        def start(self): pass
        def stop(self): pass
    keyboard.Key = _Key
    keyboard.Listener = _Listener
    pynput.keyboard = keyboard
    _install_stub("pynput", pynput)
    _install_stub("pynput.keyboard", keyboard)


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires a running local model or external service")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("AURA_RUN_INTEGRATION_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="set AURA_RUN_INTEGRATION_TESTS=1 to run local-server integration tests")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)

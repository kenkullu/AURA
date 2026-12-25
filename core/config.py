from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    name: str = "AURA"
    version: str = "0.1.0"
    debug: bool = True


class LLMConfig(BaseModel):
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:4b"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    num_ctx: int = Field(default=8192, ge=512, le=131072)
    timeout: int = Field(default=120, gt=0)


class STTConfig(BaseModel):
    provider: str = "faster_whisper"
    model: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: Optional[str] = "en"
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = True


class TTSConfig(BaseModel):
    provider: str = "piper"
    model_path: str = "models/voices/en_US-lessac-medium.onnx"
    speaker: int = Field(default=0, ge=0)
    length_scale: float = Field(default=1.0, gt=0)
    volume: float = Field(default=1.0, ge=0, le=1)
    sentence_silence: float = Field(default=0.2, ge=0)


class AudioConfig(BaseModel):
    input_device: Optional[int] = None
    output_device: Optional[int] = None
    sample_rate: int = Field(default=16000, gt=0)
    channels: int = Field(default=1, gt=0)
    push_to_talk_key: str = "f8"
    stt: STTConfig = Field(default_factory=STTConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)


class ApplicationsConfig(BaseModel):
    chrome: str = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    vscode: str = r"C:\Users\Kullu\AppData\Local\Programs\Microsoft VS Code\Code.exe"
    notepad: str = r"C:\Windows\System32\notepad.exe"
    explorer: str = r"C:\Windows\explorer.exe"


class AssistantConfig(BaseModel):
    wake_word_enabled: bool = False
    wake_word: str = "aura"
    max_tool_iterations: int = Field(default=3, ge=1, le=5)


class MemoryConfig(BaseModel):
    enabled: bool = True
    database_path: str = "database/aura.db"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    directory: str = "logs"


class AURAConfig(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    applications: ApplicationsConfig = Field(
        default_factory=ApplicationsConfig
    )
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(path: str = "config.yaml") -> AURAConfig:
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}

    return AURAConfig.model_validate(raw_config)
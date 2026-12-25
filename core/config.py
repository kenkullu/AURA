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

class AudioConfig(BaseModel):
    input_device: Optional[int] = None
    output_device: Optional[int] = None
    sample_rate: int = 16000
    channels: int = 1
    push_to_talk_key: str = "ctrl+space"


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
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(path: str = "config.yaml") -> AURAConfig:
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}

    return AURAConfig.model_validate(raw_config)
import logging
from pathlib import Path
from typing import Optional

from core.config import AURAConfig, load_config


def setup_logger(config: Optional[AURAConfig] = None) -> logging.Logger:
    config = config or load_config()
    log_dir = Path(config.logging.directory)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("AURA")
    logger.setLevel(config.logging.level.upper())
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    file_handler = logging.FileHandler(log_dir / "aura.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

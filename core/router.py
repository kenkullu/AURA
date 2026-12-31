import re
from typing import Optional

from core.config import AURAConfig

from tools.registry import execute_tool


APP_COMMANDS = {
    "chrome": [
        "chrome",
        "google chrome",
    ],
    "vscode": [
        "vs code",
        "vscode",
        "visual studio code",
    ],
    "notepad": [
        "notepad",
    ],
    "explorer": [
        "explorer",
        "file explorer",
    ],
}


WAKE_COMMANDS = {
    "aura",
    "ora",
    "aroa",
    "yo aura",
    "yo ora",
    "yo aroa",
    "wake up aura",
    "wake up ora",
    "wake up aroa",
    "wakey up aura",
    "wakey up ora",
    "wakey up aroa",
    "wakey wakey",
    "activate protocol",
}

STANDBY_COMMANDS = {
    "bye aura",
    "bye ora",
    "bye aroa",
    "good night aura",
    "good night ora",
    "good night aroa",
    "go to sleep",
    "enter standby",
}

SHUTDOWN_COMMANDS = {
    "terminate protocol",
    "shut down aura",
    "shut down ora",
    "shut down aroa",
    "power down",
}


def normalize_assistant_name(text: str) -> str:
    """Correct common Whisper misrecognitions of AURA at sentence start."""

    return re.sub(
        r"^\s*(hey\s+)?ora(?=\b|[,!.?])",
        lambda match: (
            "Hey Aura" if match.group(1) else "Aura"
        ),
        text,
        count=1,
        flags=re.IGNORECASE,
    )


def normalize_text(text: str) -> str:
    text = normalize_assistant_name(text)
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text


def route_lifecycle_command(text: str) -> Optional[str]:
    """Identify exact wake, standby, and shutdown phrases."""

    normalized = normalize_text(text)

    if normalized in SHUTDOWN_COMMANDS:
        return "shutdown"

    if normalized in STANDBY_COMMANDS:
        return "standby"

    if normalized in WAKE_COMMANDS:
        return "wake"

    return None


def route_command(text: str, config: Optional[AURAConfig] = None) -> Optional[str]:
    normalized = normalize_text(text)

    if normalized in ("stop", "stop speaking", "be quiet"):
        return "stop"

    # Repeatedly remove common speech-recognition filler.
    while True:
        cleaned = re.sub(
            r"^(hey aura|hey|aura|please|all the)\s+",
            "",
            normalized,
        )

        if cleaned == normalized:
            break

        normalized = cleaned

    for app_name, aliases in APP_COMMANDS.items():
        for alias in aliases:
            commands = [
                f"open {alias}",
                f"launch {alias}",
                f"start {alias}",
                f"i meant {alias}",
                f"i mean {alias}",
            ]

            if normalized in commands:
                if config is None:
                    return execute_tool("open_application", {"name": app_name})
                return execute_tool("open_application", {"name": app_name}, config=config)

    return None
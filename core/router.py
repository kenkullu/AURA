import re
from typing import Optional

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


def route_command(text: str) -> Optional[str]:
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
                return execute_tool(
                    "open_application",
                    {"name": app_name},
                )

    return None
import json
import re

from tools.registry import execute_tool
from core.config import load_config
from core.logger import setup_logger


class ToolHandler:
    MAX_TOOL_CALLS_PER_BATCH = 8

    SAVE_INTENT_PATTERNS = [
        r"^\s*(please\s+)?remember\b",
        r"\bplease\s+remember\b",
        r"\bcan you remember\b",
        r"\bi want you to remember\b",
        r"\bi want you to save\b",
        r"\bsave\s+(this|that|it|the following)\b",
        r"\bstore\s+(this|that|it|the following)\b",
        r"\bkeep\s+(this|that|it)\s+in\s+(your\s+)?memory\b",
    ]

    NEGATIVE_INTENT_PATTERNS = [
        r"\bdon't\s+(remember|save|store)\b",
        r"\bdo not\s+(remember|save|store)\b",
        r"\bnever\s+(remember|save|store)\b",
        r"\bforget\s+(this|that|it)\b",
        r"\bnot\s+to\s+(remember|save|store)\b",
    ]

    def __init__(self):
        self.config = load_config()
        self.logger = setup_logger()
        self.executed_ids = set()

    @classmethod
    def has_explicit_save_intent(cls, user_message):
        """Check whether the user explicitly requested memory storage."""

        if not isinstance(user_message, str):
            return False

        text = user_message.lower().strip()

        if not text:
            return False

        for pattern in cls.NEGATIVE_INTENT_PATTERNS:
            if re.search(pattern, text):
                return False

        return any(
            re.search(pattern, text)
            for pattern in cls.SAVE_INTENT_PATTERNS
        )

    def execute_tool_calls(self, tool_calls, user_message=None):
        if not isinstance(tool_calls, list):
            raise ValueError("Tool calls must be a list.")

        if len(tool_calls) > self.MAX_TOOL_CALLS_PER_BATCH:
            raise ValueError("Too many tool calls in one batch.")

        results = []

        for tool_call in tool_calls:
            tool_id = None

            try:
                if not isinstance(tool_call, dict):
                    raise ValueError("Invalid tool call format.")

                tool_id = tool_call.get("id")

                if not isinstance(tool_id, str) or not tool_id:
                    raise ValueError("Missing tool call ID.")

                if tool_id in self.executed_ids:
                    raise ValueError("Duplicate tool call rejected.")

                function = tool_call.get("function")

                if not isinstance(function, dict):
                    raise ValueError("Invalid function format.")

                name = function.get("name")
                raw_arguments = function.get("arguments")

                if not isinstance(name, str):
                    raise ValueError("Invalid tool name.")

                if not isinstance(raw_arguments, str):
                    raise ValueError("Tool arguments must be JSON text.")

                arguments = json.loads(raw_arguments)

                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object.")

                if name == "remember_memory":
                    if not self.has_explicit_save_intent(user_message):
                        raise PermissionError(
                            "Memory saving requires an explicit request "
                            "from the user."
                        )

                result = execute_tool(name, arguments)

                self.executed_ids.add(tool_id)

                self.logger.info("Tool executed: %s", name)

                output = {
                    "success": True,
                    "result": result
                }

            except Exception as error:
                self.logger.warning(
                    "Tool execution rejected: %s",
                    error
                )

                output = {
                    "success": False,
                    "error": str(error)
                }

            results.append({
                "role": "tool",
                "tool_call_id": tool_id or "invalid_call",
                "content": json.dumps(output, default=str)
            })

        return results
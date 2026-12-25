import json

from tools.registry import execute_tool
from core.config import load_config
from core.logger import setup_logger


class ToolHandler:
    MAX_TOOL_CALLS_PER_BATCH = 8

    def __init__(self):
        self.config = load_config()
        self.logger = setup_logger()
        self.executed_ids = set()

    def execute_tool_calls(self, tool_calls):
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

                result = execute_tool(name, arguments)

                self.executed_ids.add(tool_id)

                self.logger.info("Tool executed: %s", name)

                output = {
                    "success": True,
                    "result": result
                }

            except Exception as error:
                self.logger.warning("Tool execution rejected: %s", error)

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
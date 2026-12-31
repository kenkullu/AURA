"""Manual smoke test for AURA's current tool schemas and local model server.

Run from the project root after the local OpenAI-compatible model server starts:
    python scripts/manual_tool_calling.py
"""

import json
import httpx

from core.config import load_config
from core.logger import setup_logger
from providers.tool_handler import ToolHandler
from tools.registry import get_tool_schemas


def main():
    config = load_config()
    logger = setup_logger(config)
    url = f"{config.llm.base_url.rstrip('/')}/chat/completions"
    tools = get_tool_schemas()
    messages = [
        {"role": "system", "content": config.llm.system_prompt},
        {"role": "user", "content": "What time is it right now? Use the available tool."},
    ]
    payload = {
        "model": config.llm.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": config.llm.temperature,
        "max_tokens": config.llm.max_tokens,
    }
    response = httpx.post(url, json=payload, timeout=config.llm.timeout)
    response.raise_for_status()
    assistant_message = response.json()["choices"][0]["message"]
    tool_calls = assistant_message.get("tool_calls") or []
    if not tool_calls:
        print(assistant_message.get("content", "No tool call was requested."))
        return
    handler = ToolHandler(config=config, logger=logger)
    messages.append(assistant_message)
    messages.extend(handler.execute_tool_calls(tool_calls, user_message="What time is it right now?"))
    final_payload = {
        "model": config.llm.model,
        "messages": messages,
        "temperature": config.llm.temperature,
        "max_tokens": config.llm.max_tokens,
    }
    final_response = httpx.post(url, json=final_payload, timeout=config.llm.timeout)
    final_response.raise_for_status()
    print(final_response.json()["choices"][0]["message"].get("content", ""))


if __name__ == "__main__":
    main()

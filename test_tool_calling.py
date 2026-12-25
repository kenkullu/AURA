import json
import httpx

from core.config import load_config
from tools.registry import execute_tool


config = load_config()

URL = f"{config.llm.base_url.rstrip('/')}/chat/completions"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current local system time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    }
]


def ask_qwen(messages):
    payload = {
        "model": config.llm.model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.2,
        "max_tokens": 300,
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    response = httpx.post(
        URL,
        json=payload,
        timeout=config.llm.timeout
    )

    response.raise_for_status()

    return response.json()["choices"][0]["message"]


def main():
    messages = [
        {
            "role": "user",
            "content": "What time is it right now? Use the available tool."
        }
    ]

    print("\nAURA: Asking Qwen...")

    assistant_message = ask_qwen(messages)

    tool_calls = assistant_message.get("tool_calls", [])

    if not tool_calls:
        print("Qwen did not request a tool.")
        print("Response:", assistant_message.get("content"))
        return

    messages.append(assistant_message)

    for tool_call in tool_calls:
        function = tool_call["function"]
        tool_name = function["name"]

        try:
            arguments = json.loads(function["arguments"])

            print(f"\nAURA: Requested tool: {tool_name}")

            result = execute_tool(tool_name, arguments)

            print("AURA: Tool executed successfully.")
            print("AURA: Tool result:", result)

        except Exception as error:
            result = {"error": str(error)}
            print("AURA: Tool execution rejected:", error)

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": json.dumps(result)
        })

    print("\nAURA: Sending tool result back to Qwen...")

    final_message = ask_qwen(messages)

    print("\nQWEN FINAL RESPONSE:")
    print(final_message.get("content"))


if __name__ == "__main__":
    main()
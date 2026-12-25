import httpx

from core.config import load_config
from core.logger import setup_logger
from providers.tool_handler import ToolHandler


class LLMProvider:
    def __init__(self):
        self.config = load_config()
        self.logger = setup_logger()

        self.base_url = self.config.llm.base_url.rstrip("/")
        self.model = self.config.llm.model
        self.timeout = self.config.llm.timeout

        self.messages = []
        self.tool_handler = ToolHandler()

        self.max_tool_iterations = (
            self.config.assistant.max_tool_iterations
        )

        self.tools = [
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
            },
            {
                "type": "function",
                "function": {
                    "name": "get_system_info",
                    "description": (
                        "Returns system information including CPU and RAM usage."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Safely evaluates a mathematical expression.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": (
                                    "Mathematical expression to calculate."
                                )
                            }
                        },
                        "required": ["expression"],
                        "additionalProperties": False
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "remember_memory",
                    "description": (
                        "Save information to persistent memory ONLY "
                        "when the user explicitly asks AURA to remember "
                        "or save it."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "category": {
                                "type": "string",
                                "description": (
                                    "Memory category, such as preference, "
                                    "skill, project, or goal."
                                )
                            },
                            "content": {
                                "type": "string",
                                "description": (
                                    "Information the user explicitly "
                                    "asked AURA to remember."
                                )
                            }
                        },
                        "required": ["category", "content"],
                        "additionalProperties": False
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_memories",
                    "description": (
                        "Search AURA's persistent memories for information "
                        "relevant to the user's question."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": (
                                    "Keywords to search for in saved memories."
                                )
                            }
                        },
                        "required": ["query"],
                        "additionalProperties": False
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "list_memories",
                    "description": (
                        "Retrieve all memories saved in AURA's "
                        "persistent memory."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                        "additionalProperties": False
                    }
                }
            }
        ]

    def _request_qwen(self, messages, use_tools=True):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.config.llm.temperature,
            "max_tokens": 512,
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }

        if use_tools:
            payload["tools"] = self.tools
            payload["tool_choice"] = "auto"

        response = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()

        data = response.json()

        return data["choices"][0]["message"]

    def chat(self, message: str) -> str:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty.")

        # Save the original conversation length for rollback.
        history_length = len(self.messages)

        self.messages.append({
            "role": "user",
            "content": message
        })

        try:
            for iteration in range(self.max_tool_iterations):

                assistant_message = self._request_qwen(
                    self.messages,
                    use_tools=True
                )

                if not isinstance(assistant_message, dict):
                    raise RuntimeError(
                        "Invalid response received from Qwen."
                    )

                tool_calls = assistant_message.get("tool_calls")

                if not tool_calls:
                    content = assistant_message.get("content")

                    if not isinstance(content, str) or not content.strip():
                        raise RuntimeError(
                            "Model returned an empty response."
                        )

                    content = content.strip()

                    self.messages.append({
                        "role": "assistant",
                        "content": content
                    })

                    self.logger.info("LLM response received.")

                    return content

                self.messages.append(assistant_message)

                self.logger.info(
                    "Qwen requested %s tool(s). Round %s.",
                    len(tool_calls),
                    iteration + 1
                )

                # Pass the original user message so the handler
                # can verify explicit permission before saving memory.
                tool_results = self.tool_handler.execute_tool_calls(
                    tool_calls,
                    user_message=message
                )

                self.messages.extend(tool_results)

            # Tool iteration limit reached.
            # Request a final response without allowing more tools.

            self.logger.warning("Tool iteration limit reached.")

            final_message = self._request_qwen(
                self.messages,
                use_tools=False
            )

            if not isinstance(final_message, dict):
                raise RuntimeError(
                    "Invalid final response received from Qwen."
                )

            content = final_message.get("content")

            if not isinstance(content, str) or not content.strip():
                raise RuntimeError(
                    "Qwen returned an empty final response."
                )

            content = content.strip()

            self.messages.append({
                "role": "assistant",
                "content": content
            })

            self.logger.info("Final LLM response received.")

            return content

        except Exception:
            # Restore conversation to its original state.
            del self.messages[history_length:]

            self.logger.exception(
                "LLM request or tool execution failed."
            )

            raise

    def reset_conversation(self):
        self.messages.clear()
        self.logger.info("Conversation history cleared.")
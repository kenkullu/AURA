import httpx

from core.config import load_config
from core.logger import setup_logger


class LLMProvider:
    def __init__(self):
        self.config = load_config()
        self.logger = setup_logger()

        self.base_url = self.config.llm.base_url.rstrip("/")
        self.model = self.config.llm.model
        self.timeout = self.config.llm.timeout

        self.messages = []

    def chat(self, message: str) -> str:
        if not message.strip():
            raise ValueError("Message cannot be empty.")

        self.messages.append({
            "role": "user",
            "content": message
        })

        payload = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.config.llm.temperature,
            "max_tokens": 512,
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }

        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            data = response.json()
            content = data["choices"][0]["message"]["content"]

            if not content:
                raise RuntimeError("Model returned an empty response.")

            content = content.strip()

            self.messages.append({
                "role": "assistant",
                "content": content
            })

            self.logger.info("LLM response received.")

            return content

        except httpx.HTTPError:
            self.messages.pop()
            self.logger.exception("LLM API request failed.")
            raise

        except (KeyError, IndexError, TypeError):
            self.messages.pop()
            self.logger.exception("Unexpected LLM API response.")
            raise RuntimeError("Invalid response received from Qwen.")

        except RuntimeError:
            self.messages.pop()
            raise

    def reset_conversation(self):
        self.messages.clear()
        self.logger.info("Conversation history cleared.")
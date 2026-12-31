import pytest

from providers.llm import LLMProvider


def test_history_restored_after_api_failure(monkeypatch):
    llm = LLMProvider()

    llm.messages = [
        {"role": "system", "content": llm.config.llm.system_prompt},
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"}
    ]

    original_history = llm.messages.copy()

    responses = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "rollback_test_001",
                    "type": "function",
                    "function": {
                        "name": "get_current_time",
                        "arguments": "{}"
                    }
                }
            ]
        }
    ]

    call_count = 0

    def mock_request(messages, use_tools=True):
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            return responses[0]

        raise RuntimeError("Simulated Qwen API failure")

    monkeypatch.setattr(
        llm,
        "_request_qwen",
        mock_request
    )

    with pytest.raises(RuntimeError):
        llm.chat("What time is it?")

    assert llm.messages == original_history


def test_history_preserved_after_success(monkeypatch):
    llm = LLMProvider()

    llm.messages = [
        {"role": "system", "content": llm.config.llm.system_prompt},
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"}
    ]

    original_length = len(llm.messages)

    def mock_request(messages, use_tools=True):
        return {
            "role": "assistant",
            "content": "Hello! How can I help?"
        }

    monkeypatch.setattr(
        llm,
        "_request_qwen",
        mock_request
    )

    response = llm.chat("Hello")

    assert response == "Hello! How can I help?"
    assert len(llm.messages) == original_length + 2
    assert llm.messages[-1]["role"] == "assistant"
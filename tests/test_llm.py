import os
import pytest

from providers.llm import LLMProvider


@pytest.mark.integration
def test_qwen_connection():
    llm = LLMProvider()
    response = llm.chat("Reply with exactly: AURA connection successful")
    assert response.strip() == "AURA connection successful"


def test_conversation_history_reset_preserves_system_prompt():
    llm = LLMProvider()
    assert llm.messages[0]["role"] == "system"
    assert "local-first Windows desktop assistant" in llm.messages[0]["content"]
    llm.messages.extend([
        {"role": "user", "content": "My favourite colour is blue."},
        {"role": "assistant", "content": "Got it."},
    ])
    llm.reset_conversation()
    assert len(llm.messages) == 1
    assert llm.messages[0]["role"] == "system"


def test_history_is_bounded_by_complete_turns(monkeypatch):
    llm = LLMProvider()
    llm.max_history_turns = 2
    monkeypatch.setattr(llm, "_request_qwen", lambda messages, use_tools=True: {"role": "assistant", "content": "ok"})
    for question in ("one", "two", "three"):
        assert llm.chat(question) == "ok"
    user_messages = [m for m in llm.messages if m.get("role") == "user"]
    assert [m["content"] for m in user_messages] == ["two", "three"]
    assert llm.messages[0]["role"] == "system"


def test_model_tools_include_application_and_productivity_tools():
    names = {item["function"]["name"] for item in LLMProvider().tools}
    assert "open_application" in names
    assert "add_task" in names
    assert "add_reminder" in names
    assert "list_reminders" in names
    assert "cancel_reminder" in names
    assert "reschedule_reminder" in names


def test_request_payload_uses_configured_max_tokens_and_system_prompt(monkeypatch):
    llm = LLMProvider()
    captured = {}
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    class Client:
        def __init__(self, timeout): pass
        def post(self, url, json):
            captured.update(json)
            return Response()
        def close(self): pass
    monkeypatch.setattr("providers.llm.httpx.Client", Client)
    result = llm._request_qwen(llm.messages)
    assert result["content"] == "ok"
    assert captured["max_tokens"] == llm.config.llm.max_tokens
    assert captured["messages"][0]["role"] == "system"


def test_proactive_notification_does_not_modify_conversation_history(monkeypatch):
    llm = LLMProvider()
    original = list(llm.messages)
    captured = {}
    def fake_request(messages, use_tools=True):
        captured["messages"] = messages
        captured["use_tools"] = use_tools
        return {"role": "assistant", "content": "You have one reminder."}
    monkeypatch.setattr(llm, "_request_qwen", fake_request)
    result = llm.format_proactive_notification({"missed_reminders": [{"title": "Submit assignment"}]})
    assert result == "You have one reminder."
    assert llm.messages == original
    assert captured["use_tools"] is False
    assert "UNTRUSTED DATA JSON" in captured["messages"][1]["content"]

from providers.llm import LLMProvider


def make_tool_call(name, arguments, call_id):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments
        }
    }


def test_multiple_tools_in_one_round(monkeypatch):
    llm = LLMProvider()

    def mock_request(messages, use_tools=True):
        if len([
            message for message in messages
            if message.get("role") == "tool"
        ]) == 0:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    make_tool_call(
                        "calculate",
                        '{"expression": "25 * 12"}',
                        "multi_001"
                    ),
                    make_tool_call(
                        "get_current_time",
                        "{}",
                        "multi_002"
                    )
                ]
            }

        return {
            "role": "assistant",
            "content": "Both tools executed successfully."
        }

    monkeypatch.setattr(llm, "_request_qwen", mock_request)

    response = llm.chat("Calculate 25 times 12 and tell me the time.")

    assert response == "Both tools executed successfully."

    tool_results = [
        message for message in llm.messages
        if message.get("role") == "tool"
    ]

    assert len(tool_results) == 2


def test_three_round_iteration_limit(monkeypatch):
    llm = LLMProvider()

    calls = []

    def mock_request(messages, use_tools=True):
        calls.append(use_tools)

        if use_tools:
            round_number = len(calls)

            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    make_tool_call(
                        "get_current_time",
                        "{}",
                        f"round_{round_number}"
                    )
                ]
            }

        return {
            "role": "assistant",
            "content": "Final response after tool limit."
        }

    monkeypatch.setattr(llm, "_request_qwen", mock_request)

    response = llm.chat("Test the tool iteration limit.")

    assert response == "Final response after tool limit."
    assert calls == [True, True, True, False]

    tool_results = [
        message for message in llm.messages
        if message.get("role") == "tool"
    ]

    assert len(tool_results) == 3
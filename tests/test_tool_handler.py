import json
import pytest

from providers.tool_handler import ToolHandler


@pytest.fixture
def handler():
    return ToolHandler()


def make_call(name, arguments="{}", call_id="test_001"):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments
        }
    }


def test_valid_time_tool(handler):
    calls = [make_call("get_current_time")]

    results = handler.execute_tool_calls(calls)

    output = json.loads(results[0]["content"])

    assert output["success"] is True
    assert isinstance(output["result"], str)


def test_valid_calculator(handler):
    calls = [
        make_call(
            "calculate",
            '{"expression": "25 * 12"}'
        )
    ]

    results = handler.execute_tool_calls(calls)

    output = json.loads(results[0]["content"])

    assert output["success"] is True
    assert output["result"] == 300


def test_unknown_tool_rejected(handler):
    calls = [make_call("run_powershell")]

    results = handler.execute_tool_calls(calls)

    output = json.loads(results[0]["content"])

    assert output["success"] is False


def test_invalid_json_rejected(handler):
    calls = [make_call("calculate", "{invalid json}")]

    results = handler.execute_tool_calls(calls)

    output = json.loads(results[0]["content"])

    assert output["success"] is False


def test_duplicate_call_rejected_within_one_request(handler):
    call = make_call("get_current_time")
    results = handler.execute_tool_calls([call, call])
    first = json.loads(results[0]["content"])
    second = json.loads(results[1]["content"])
    assert first["success"] is True
    assert second["success"] is False
    assert "Duplicate" in second["error"]


def test_tool_call_ids_can_be_reused_for_a_later_user_request(handler):
    call = make_call("get_current_time", call_id="reused_id")
    first = handler.execute_tool_calls([call])
    second = handler.execute_tool_calls([call])
    assert json.loads(first[0]["content"])["success"] is True
    assert json.loads(second[0]["content"])["success"] is True


def test_too_many_calls_rejected(handler):
    calls = [
        make_call("get_current_time", call_id=str(i))
        for i in range(9)
    ]

    with pytest.raises(ValueError):
        handler.execute_tool_calls(calls)


def test_non_object_arguments_rejected(handler):
    calls = [
        make_call("calculate", '["25 * 12"]')
    ]

    results = handler.execute_tool_calls(calls)

    output = json.loads(results[0]["content"])

    assert output["success"] is False
import pytest
from providers.tool_handler import ToolHandler


@pytest.mark.parametrize(
    "message",
    [
        "Remember that I prefer Python.",
        "Please remember my project details.",
        "Can you remember my preferences?",
        "I want you to remember this goal.",
        "Save this information.",
        "Store that information.",
    ],
)
def test_explicit_memory_save_intent_allowed(message):
    assert ToolHandler.has_explicit_save_intent(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "What do you remember about my project?",
        "Don't remember this.",
        "Do not save this information.",
        "Never store this.",
        "Forget this information.",
        "Hello, how are you?",
        "",
    ],
)
def test_memory_save_intent_rejected(message):
    assert ToolHandler.has_explicit_save_intent(message) is False


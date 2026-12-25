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


def test_duplicate_call_rejected(handler):
    call = make_call("get_current_time")

    handler.execute_tool_calls([call])
    results = handler.execute_tool_calls([call])

    output = json.loads(results[0]["content"])

    assert output["success"] is False
    assert "Duplicate" in output["error"]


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
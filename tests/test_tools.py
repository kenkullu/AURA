import pytest

from tools.registry import execute_tool


def test_calculator():
    result = execute_tool(
        "calculate",
        {"expression": "25 * (10 + 2)"}
    )

    assert result == 300


def test_current_time():
    result = execute_tool("get_current_time", {})

    assert isinstance(result, str)
    assert len(result) > 0


def test_system_info():
    result = execute_tool("get_system_info", {})

    assert result["system"] == "Windows"
    assert "ram_total_gb" in result


def test_unknown_tool_rejected():
    with pytest.raises(ValueError):
        execute_tool("run_powershell", {})


def test_unsafe_expression_rejected():
    with pytest.raises(ValueError):
        execute_tool(
            "calculate",
            {"expression": "__import__('os').system('whoami')"}
        )


def test_extra_arguments_rejected():
    with pytest.raises(ValueError):
        execute_tool(
            "get_current_time",
            {"command": "whoami"}
        )


def test_large_exponent_rejected():
    with pytest.raises(ValueError):
        execute_tool(
            "calculate",
            {"expression": "2 ** 100"}
        )
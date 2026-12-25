import pytest
from unittest.mock import patch

import tools.registry as registry

from tools.registry import execute_tool


@pytest.fixture(autouse=True)
def reset_app_launch_state():
    registry._last_app_launch.clear()
    yield
    registry._last_app_launch.clear()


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


def test_open_application():
    with patch("tools.registry.Path.is_file", return_value=True):
        with patch("tools.registry.subprocess.Popen") as mock_popen:
            result = execute_tool(
                "open_application",
                {"name": "chrome"}
            )

    assert result == "Opening chrome."
    mock_popen.assert_called_once()


def test_open_application_rejects_unknown_app():
    with pytest.raises(ValueError):
        execute_tool(
            "open_application",
            {"name": "powershell"}
        )


def test_open_application_rejects_missing_executable():
    with patch("tools.registry.Path.is_file", return_value=False):
        with pytest.raises(FileNotFoundError):
            execute_tool(
                "open_application",
                {"name": "chrome"}
            )


def test_open_application_rejects_extra_arguments():
    with pytest.raises(ValueError):
        execute_tool(
            "open_application",
            {
                "name": "chrome",
                "command": "whoami"
            }
        )


def test_duplicate_application_launch_blocked(monkeypatch):
    clock = [10.0]

    monkeypatch.setattr(
        registry.time,
        "monotonic",
        lambda: clock[0]
    )

    with patch("tools.registry.Path.is_file", return_value=True):
        with patch("tools.registry.subprocess.Popen") as mock_popen:

            first = execute_tool(
                "open_application",
                {"name": "chrome"}
            )

            clock[0] = 11.0

            second = execute_tool(
                "open_application",
                {"name": "chrome"}
            )

    assert first == "Opening chrome."
    assert "Duplicate launch ignored" in second
    assert mock_popen.call_count == 1


def test_different_applications_can_launch_immediately(monkeypatch):
    clock = [10.0]

    monkeypatch.setattr(
        registry.time,
        "monotonic",
        lambda: clock[0]
    )

    with patch("tools.registry.Path.is_file", return_value=True):
        with patch("tools.registry.subprocess.Popen") as mock_popen:

            chrome = execute_tool(
                "open_application",
                {"name": "chrome"}
            )

            notepad = execute_tool(
                "open_application",
                {"name": "notepad"}
            )

    assert chrome == "Opening chrome."
    assert notepad == "Opening notepad."
    assert mock_popen.call_count == 2


def test_application_can_launch_after_cooldown(monkeypatch):
    clock = [10.0]

    monkeypatch.setattr(
        registry.time,
        "monotonic",
        lambda: clock[0]
    )

    with patch("tools.registry.Path.is_file", return_value=True):
        with patch("tools.registry.subprocess.Popen") as mock_popen:

            first = execute_tool(
                "open_application",
                {"name": "chrome"}
            )

            clock[0] = 13.0

            second = execute_tool(
                "open_application",
                {"name": "chrome"}
            )

    assert first == "Opening chrome."
    assert second == "Opening chrome."
    assert mock_popen.call_count == 2
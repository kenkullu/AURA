from unittest.mock import patch

from core.router import route_command, normalize_assistant_name


def test_open_chrome():
    with patch("core.router.execute_tool", return_value="Opening chrome.") as mock:
        result = route_command("Open Chrome")

    assert result == "Opening chrome."
    mock.assert_called_once_with(
        "open_application",
        {"name": "chrome"},
    )


def test_open_vscode():
    with patch("core.router.execute_tool", return_value="Opening vscode.") as mock:
        result = route_command("Launch Visual Studio Code")

    assert result == "Opening vscode."
    mock.assert_called_once()


def test_open_notepad():
    with patch("core.router.execute_tool", return_value="Opening notepad.") as mock:
        result = route_command("Start Notepad")

    assert result == "Opening notepad."


def test_open_file_explorer():
    with patch("core.router.execute_tool", return_value="Opening explorer.") as mock:
        result = route_command("Open File Explorer")

    assert result == "Opening explorer."


def test_unknown_command_falls_through():
    assert route_command("What is machine learning?") is None


def test_compound_command_falls_through():
    assert route_command("Open Chrome and search for Python") is None


def test_stop_command():
    assert route_command("STOP!!!") == "stop"


def test_imperfect_chrome_transcription():
    with patch("core.router.execute_tool", return_value="Opening chrome.") as mock:
        result = route_command("I meant Chrome")

    assert result == "Opening chrome."
    mock.assert_called_once_with(
        "open_application",
        {"name": "chrome"},
    )


def test_filler_words_before_command():
    with patch("core.router.execute_tool", return_value="Opening chrome.") as mock:
        result = route_command("Hey, all the open chrome")

    assert result == "Opening chrome."
    mock.assert_called_once()


# AURA name normalization tests


def test_corrects_ora_at_sentence_start():
    assert normalize_assistant_name(
        "Ora, how are you?"
    ) == "Aura, how are you?"


def test_corrects_hey_ora():
    assert normalize_assistant_name(
        "Hey Ora, open Chrome"
    ) == "Hey Aura, open Chrome"


def test_preserves_ordinary_word_our():
    assert normalize_assistant_name(
        "Our college is good"
    ) == "Our college is good"


def test_preserves_ora_inside_sentence():
    assert normalize_assistant_name(
        "I spoke to Ora yesterday"
    ) == "I spoke to Ora yesterday"


def test_preserves_correct_aura():
    assert normalize_assistant_name(
        "Hey Aura, how are you?"
    ) == "Hey Aura, how are you?"
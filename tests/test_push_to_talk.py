from audio.push_to_talk import matches_exit_shortcut


def test_exit_shortcut_requires_full_chord():
    assert matches_exit_shortcut("q", {"ctrl", "alt", "shift"}, "ctrl+alt+shift+q")
    assert not matches_exit_shortcut("q", {"ctrl", "shift"}, "ctrl+alt+shift+q")
    assert not matches_exit_shortcut("esc", {"ctrl", "alt", "shift"}, "ctrl+alt+shift+q")


def test_escape_does_not_exit_voice_mode():
    from audio.push_to_talk import PushToTalk
    from pynput import keyboard

    exits = []
    listener = PushToTalk(lambda: None, lambda: None, on_exit=lambda: exits.append(True))
    listener._on_press(keyboard.Key.esc)

    assert exits == []


def test_configured_exit_chord_calls_exit_callback():
    from audio.push_to_talk import PushToTalk
    from pynput import keyboard

    exits = []
    listener = PushToTalk(
        lambda: None,
        lambda: None,
        on_exit=lambda: exits.append(True),
        exit_shortcut="ctrl+alt+shift+q",
    )
    listener._on_press(keyboard.Key.ctrl_l)
    listener._on_press(keyboard.Key.alt_l)
    listener._on_press(keyboard.Key.shift_l)

    class Key:
        char = "q"

    result = listener._on_press(Key())
    assert result is False
    assert exits == [True]

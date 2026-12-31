import pytest

from core.state import AuraState, StateManager


def test_initial_state_is_idle():
    manager = StateManager()
    assert manager.current == AuraState.IDLE


def test_state_transition():
    manager = StateManager()

    previous = manager.set_state(AuraState.LISTENING)

    assert previous == AuraState.IDLE
    assert manager.current == AuraState.LISTENING


def test_multiple_state_transitions():
    manager = StateManager()

    manager.set_state(AuraState.LISTENING)
    manager.set_state(AuraState.THINKING)
    manager.set_state(AuraState.SPEAKING)

    assert manager.current == AuraState.SPEAKING


def test_is_state():
    manager = StateManager()

    assert manager.is_state(AuraState.IDLE)
    assert not manager.is_state(AuraState.SPEAKING)


def test_invalid_state_type():
    manager = StateManager()

    with pytest.raises(TypeError):
        manager.set_state("speaking")


def test_stopping_state():
    manager = StateManager()

    manager.set_state(AuraState.STOPPING)

    assert manager.current == AuraState.STOPPING

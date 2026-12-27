
from enum import Enum
import threading


class AuraState(str, Enum):
    OFFLINE = "offline"
    STANDBY = "standby"
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    STOPPING = "stopping"


class StateManager:
    """Thread-safe manager for AURA's operating state."""

    def __init__(self):
        self._state = AuraState.IDLE
        self._lock = threading.RLock()

    @property
    def current(self) -> AuraState:
        with self._lock:
            return self._state

    def set_state(self, new_state: AuraState) -> AuraState:
        if not isinstance(new_state, AuraState):
            raise TypeError("new_state must be an AuraState")

        with self._lock:
            previous_state = self._state
            self._state = new_state
            return previous_state

    def is_state(self, state: AuraState) -> bool:
        with self._lock:
            return self._state == state

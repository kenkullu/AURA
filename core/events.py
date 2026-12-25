import threading
from collections import defaultdict
from typing import Callable


class EventBus:
    """Thread-safe event bus for communication between AURA components."""

    def __init__(self):
        self._subscribers = defaultdict(list)
        self._lock = threading.RLock()

    def subscribe(self, event_name: str, callback: Callable):
        if not isinstance(event_name, str) or not event_name.strip():
            raise ValueError("event_name must be a non-empty string")

        if not callable(callback):
            raise TypeError("callback must be callable")

        with self._lock:
            if callback not in self._subscribers[event_name]:
                self._subscribers[event_name].append(callback)

    def unsubscribe(self, event_name: str, callback: Callable):
        with self._lock:
            if callback in self._subscribers.get(event_name, []):
                self._subscribers[event_name].remove(callback)

                if not self._subscribers[event_name]:
                    del self._subscribers[event_name]

    def emit(self, event_name: str, data=None):
        with self._lock:
            callbacks = list(self._subscribers.get(event_name, []))

        for callback in callbacks:
            callback(data)

    def clear(self, event_name: str = None):
        with self._lock:
            if event_name is None:
                self._subscribers.clear()
            else:
                self._subscribers.pop(event_name, None)

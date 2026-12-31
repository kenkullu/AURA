import pytest

from core.events import EventBus


def test_subscribe_and_emit():
    bus = EventBus()
    received = []

    bus.subscribe("speech_started", lambda data: received.append(data))
    bus.emit("speech_started", {"source": "microphone"})

    assert received == [{"source": "microphone"}]


def test_multiple_subscribers():
    bus = EventBus()
    first = []
    second = []

    bus.subscribe("test", lambda data: first.append(data))
    bus.subscribe("test", lambda data: second.append(data))

    bus.emit("test", "hello")

    assert first == ["hello"]
    assert second == ["hello"]


def test_duplicate_subscription_is_prevented():
    bus = EventBus()
    received = []

    def callback(data):
        received.append(data)

    bus.subscribe("test", callback)
    bus.subscribe("test", callback)
    bus.emit("test", "hello")

    assert received == ["hello"]


def test_unsubscribe():
    bus = EventBus()
    received = []

    def callback(data):
        received.append(data)

    bus.subscribe("test", callback)
    bus.unsubscribe("test", callback)
    bus.emit("test", "hello")

    assert received == []


def test_clear_one_event():
    bus = EventBus()
    received = []

    bus.subscribe("first", lambda data: received.append(data))
    bus.subscribe("second", lambda data: received.append(data))

    bus.clear("first")
    bus.emit("first", 1)
    bus.emit("second", 2)

    assert received == [2]


def test_clear_all_events():
    bus = EventBus()
    received = []

    bus.subscribe("first", lambda data: received.append(data))
    bus.subscribe("second", lambda data: received.append(data))

    bus.clear()
    bus.emit("first", 1)
    bus.emit("second", 2)

    assert received == []


def test_invalid_event_name():
    bus = EventBus()

    with pytest.raises(ValueError):
        bus.subscribe("", lambda data: None)


def test_invalid_callback():
    bus = EventBus()

    with pytest.raises(TypeError):
        bus.subscribe("test", "not_callable")


def test_failing_subscriber_does_not_block_other_subscribers():
    bus = EventBus()
    received = []

    def broken(_data):
        raise RuntimeError("subscriber failure")

    bus.subscribe("test", broken)
    bus.subscribe("test", lambda data: received.append(data))
    bus.emit("test", "still delivered")
    assert received == ["still delivered"]

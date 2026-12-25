import pytest

from memory.service import MemoryService


@pytest.fixture
def memory(tmp_path):
    database_path = tmp_path / "test_memory.db"
    return MemoryService(str(database_path))


def test_memory_health(memory):
    assert memory.health_check() is True


def test_remember(memory):
    memory_id = memory.remember(
        "preference",
        "I prefer Python."
    )

    assert isinstance(memory_id, int)
    assert memory_id > 0


def test_recall(memory):
    memory.remember(
        "preference",
        "I prefer Python for data science."
    )

    results = memory.recall("Python")

    assert len(results) == 1
    assert results[0]["content"] == "I prefer Python for data science."


def test_get_all_memories(memory):
    memory.remember("skill", "I know Python.")
    memory.remember("project", "I am building AURA.")

    assert len(memory.get_all()) == 2


def test_update_memory(memory):
    memory_id = memory.remember(
        "skill",
        "I know Python."
    )

    result = memory.update(
        memory_id,
        "skill",
        "I know Python and C++."
    )

    assert result is True

    updated = memory.recall("C++")

    assert len(updated) == 1
    assert updated[0]["content"] == "I know Python and C++."


def test_forget_memory(memory):
    memory_id = memory.remember(
        "temporary",
        "This memory should be deleted."
    )

    assert memory.forget(memory_id) is True
    assert memory.recall("deleted") == []


def test_forget_nonexistent_memory(memory):
    assert memory.forget(999) is False


def test_empty_memory_rejected(memory):
    with pytest.raises(ValueError):
        memory.remember("preference", "   ")


def test_empty_search_rejected(memory):
    with pytest.raises(ValueError):
        memory.recall("   ")
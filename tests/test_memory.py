import pytest

from memory.database import MemoryDatabase


@pytest.fixture
def db(tmp_path):
    database_path = tmp_path / "test_memory.db"
    return MemoryDatabase(str(database_path))


def test_database_health(db):
    assert db.health_check() is True


def test_save_memory(db):
    memory_id = db.save_memory(
        "preference",
        "I prefer Python."
    )

    assert memory_id > 0


def test_get_memory(db):
    memory_id = db.save_memory(
        "preference",
        "I prefer Python."
    )

    memory = db.get_memory(memory_id)

    assert memory["category"] == "preference"
    assert memory["content"] == "I prefer Python."


def test_get_all_memories(db):
    db.save_memory("preference", "I prefer Python.")
    db.save_memory("project", "I am building AURA.")

    memories = db.get_all_memories()

    assert len(memories) == 2


def test_search_memory_content(db):
    db.save_memory("preference", "I prefer Python.")

    results = db.search_memories("python")

    assert len(results) == 1
    assert results[0]["content"] == "I prefer Python."


def test_search_memory_category(db):
    db.save_memory("project", "Building a desktop assistant.")

    results = db.search_memories("project")

    assert len(results) == 1


def test_delete_memory(db):
    memory_id = db.save_memory(
        "preference",
        "Temporary memory."
    )

    assert db.delete_memory(memory_id) is True
    assert db.get_memory(memory_id) is None


def test_delete_nonexistent_memory(db):
    assert db.delete_memory(999) is False


def test_get_nonexistent_memory(db):
    assert db.get_memory(999) is None


def test_empty_content_rejected(db):
    with pytest.raises(ValueError):
        db.save_memory("preference", "   ")


def test_empty_category_rejected(db):
    with pytest.raises(ValueError):
        db.save_memory("   ", "Some information.")


def test_empty_search_rejected(db):
    with pytest.raises(ValueError):
        db.search_memories("")


def test_invalid_memory_id_rejected(db):
    with pytest.raises(ValueError):
        db.get_memory(-1)


def test_memory_persistence(db):
    memory_id = db.save_memory(
        "project",
        "AURA uses SQLite."
    )

    reopened_db = MemoryDatabase(str(db.database_path))

    memory = reopened_db.get_memory(memory_id)

    assert memory is not None
    assert memory["content"] == "AURA uses SQLite."


def test_memory_timestamps(db):
    memory_id = db.save_memory(
        "project",
        "Testing timestamps."
    )

    memory = db.get_memory(memory_id)

    assert memory["created_at"]
    assert memory["updated_at"]


def test_update_memory(db):
    memory_id = db.save_memory(
        "preference",
        "I prefer Python."
    )

    result = db.update_memory(
        memory_id,
        "skill",
        "I know Python and C++."
    )

    memory = db.get_memory(memory_id)

    assert result is True
    assert memory["category"] == "skill"
    assert memory["content"] == "I know Python and C++."


def test_update_nonexistent_memory(db):
    assert db.update_memory(
        999,
        "project",
        "New content."
    ) is False


def test_update_memory_rejects_empty_content(db):
    memory_id = db.save_memory(
        "preference",
        "Original content."
    )

    with pytest.raises(ValueError):
        db.update_memory(memory_id, "preference", "   ")


def test_update_memory_rejects_invalid_id(db):
    with pytest.raises(ValueError):
        db.update_memory(
            -1,
            "preference",
            "Updated content."
        )



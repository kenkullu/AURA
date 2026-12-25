from memory.database import MemoryDatabase


class MemoryService:
    """High-level interface for AURA's persistent memory."""

    def __init__(self, database_path="database/aura.db"):
        self.database = MemoryDatabase(database_path)

    def remember(self, category: str, content: str) -> int:
        """Store an explicitly requested memory."""

        return self.database.save_memory(category, content)

    def recall(self, query: str):
        """Find memories relevant to a search query."""

        return self.database.search_memories(query)

    def get_all(self):
        """Return all stored memories."""

        return self.database.get_all_memories()

    def update(
        self,
        memory_id: int,
        category: str,
        content: str,
    ) -> bool:
        """Update an existing memory."""

        return self.database.update_memory(
            memory_id,
            category,
            content,
        )

    def forget(self, memory_id: int) -> bool:
        """Delete a stored memory."""

        return self.database.delete_memory(memory_id)

    def health_check(self) -> bool:
        """Check memory database availability."""

        return self.database.health_check()
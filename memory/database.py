
import sqlite3
from pathlib import Path
from contextlib import contextmanager


class MemoryDatabase:
    """SQLite database manager for AURA's persistent memory."""

    def __init__(self, database_path: str = "database/aura.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    @contextmanager
    def connect(self):
        """Open a database connection and always close it."""

        connection = sqlite3.connect(
            self.database_path,
            timeout=10,
        )

        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        try:
            yield connection
            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def initialize(self):
        """Create the memory table if it does not exist."""

        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_category
                ON memories(category)
                """
            )

    @staticmethod
    def _validate_text(value: str, field: str):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")

    @staticmethod
    def _validate_id(memory_id: int):
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise ValueError("memory_id must be an integer")

        if memory_id <= 0:
            raise ValueError("memory_id must be positive")

    def save_memory(self, category: str, content: str) -> int:
        """Save a memory and return its ID."""

        self._validate_text(category, "category")
        self._validate_text(content, "content")

        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO memories (category, content)
                VALUES (?, ?)
                """,
                (category.strip(), content.strip()),
            )

            return cursor.lastrowid

    def get_memory(self, memory_id: int):
        """Retrieve one memory by ID."""

        self._validate_id(memory_id)

        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()

            return dict(row) if row else None

    def get_all_memories(self):
        """Retrieve all memories, newest first."""

        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM memories ORDER BY id DESC"
            ).fetchall()

            return [dict(row) for row in rows]

    def search_memories(self, query: str):
        """Search memory content and categories."""

        self._validate_text(query, "query")

        search_term = f"%{query.strip()}%"

        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM memories
                WHERE content LIKE ? COLLATE NOCASE
                   OR category LIKE ? COLLATE NOCASE
                ORDER BY id DESC
                """,
                (search_term, search_term),
            ).fetchall()

            return [dict(row) for row in rows]

    def update_memory(
        self,
        memory_id: int,
        category: str,
        content: str,
    ) -> bool:
        """Update an existing memory and its timestamp."""

        self._validate_id(memory_id)
        self._validate_text(category, "category")
        self._validate_text(content, "content")

        with self.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE memories
                SET category = ?,
                    content = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (category.strip(), content.strip(), memory_id),
            )

            return cursor.rowcount > 0

    def delete_memory(self, memory_id: int) -> bool:
        """Delete a memory. Return True if one was deleted."""

        self._validate_id(memory_id)

        with self.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,),
            )

            return cursor.rowcount > 0

    def health_check(self) -> bool:
        """Check whether the database is accessible."""

        try:
            with self.connect() as connection:
                connection.execute("SELECT 1")

            return True

        except sqlite3.Error:
            return False

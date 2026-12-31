from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional


def _parse_local_datetime(value: str, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO-8601 datetime string.")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field} must be a valid ISO-8601 datetime.") from error
    # Normalize timestamps to the machine's local timezone for consistent
    # ordering and comparisons, even when the caller supplies an explicit offset.
    return parsed.astimezone()


def _local_now() -> datetime:
    return datetime.now().astimezone()


class TaskReminderService:
    """SQLite-backed source of truth for tasks and reminders."""

    def __init__(self, database_path: str = "database/tasks.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=10)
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
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_at TEXT,
                    priority TEXT NOT NULL DEFAULT 'normal'
                        CHECK(priority IN ('low', 'normal', 'high')),
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending', 'completed')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status_due ON tasks(status, due_at)")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    remind_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('active', 'delivered', 'cancelled')),
                    created_at TEXT NOT NULL,
                    notified_at TEXT
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS idx_reminders_status_time ON reminders(status, remind_at)")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS scheduler_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)

    @staticmethod
    def _validate_title(title: str):
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Title must be a non-empty string.")
        if len(title.strip()) > 300:
            raise ValueError("Title must be 300 characters or fewer.")

    @staticmethod
    def _validate_id(value: int, field="id"):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field} must be a positive integer.")

    def add_task(self, title: str, due_at: Optional[str] = None, priority: str = "normal") -> dict:
        self._validate_title(title)
        if priority not in {"low", "normal", "high"}:
            raise ValueError("priority must be low, normal, or high.")
        due = _parse_local_datetime(due_at, "due_at").isoformat() if due_at else None
        now = _local_now().isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO tasks(title, due_at, priority, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (title.strip(), due, priority, now, now),
            )
            task_id = cursor.lastrowid
        return {"task_id": task_id, "title": title.strip(), "due_at": due, "priority": priority, "status": "pending"}

    def list_tasks(self, status: str = "pending") -> list[dict]:
        if status not in {"pending", "completed"}:
            raise ValueError("status must be pending or completed.")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tasks WHERE status = ? ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, due_at IS NULL, due_at, id",
                (status,),
            ).fetchall()
        return [dict(row) for row in rows]

    def complete_task(self, task_id: int) -> dict:
        self._validate_id(task_id, "task_id")
        now = _local_now().isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE tasks SET status='completed', completed_at=?, updated_at=? WHERE id=? AND status='pending'",
                (now, now, task_id),
            )
            if cursor.rowcount:
                return {"task_id": task_id, "completed": True}
            exists = connection.execute("SELECT status FROM tasks WHERE id=?", (task_id,)).fetchone()
        reason = "not_found" if exists is None else "already_completed"
        return {"task_id": task_id, "completed": False, "reason": reason}

    def add_reminder(self, title: str, remind_at: str) -> dict:
        self._validate_title(title)
        reminder_time = _parse_local_datetime(remind_at, "remind_at")
        now_dt = _local_now()
        if reminder_time <= now_dt:
            raise ValueError("remind_at must be in the future.")
        now = now_dt.isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO reminders(title, remind_at, created_at) VALUES (?, ?, ?)",
                (title.strip(), reminder_time.isoformat(), now),
            )
            reminder_id = cursor.lastrowid
        return {"reminder_id": reminder_id, "title": title.strip(), "remind_at": reminder_time.isoformat(), "status": "active"}

    def list_reminders(self, status: str = "active") -> list[dict]:
        if status not in {"active", "delivered", "cancelled"}:
            raise ValueError("status must be active, delivered, or cancelled.")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM reminders WHERE status=? ORDER BY remind_at, id",
                (status,),
            ).fetchall()
        return [dict(row) for row in rows]

    def cancel_reminder(self, reminder_id: int) -> dict:
        self._validate_id(reminder_id, "reminder_id")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE reminders SET status='cancelled' WHERE id=? AND status='active'",
                (reminder_id,),
            )
            if cursor.rowcount:
                return {"reminder_id": reminder_id, "cancelled": True}
            exists = connection.execute("SELECT status FROM reminders WHERE id=?", (reminder_id,)).fetchone()
        return {
            "reminder_id": reminder_id,
            "cancelled": False,
            "reason": "not_found" if exists is None else f"status_{exists['status']}",
        }

    def reschedule_reminder(self, reminder_id: int, remind_at: str) -> dict:
        self._validate_id(reminder_id, "reminder_id")
        reminder_time = _parse_local_datetime(remind_at, "remind_at")
        if reminder_time <= _local_now():
            raise ValueError("remind_at must be in the future.")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE reminders SET remind_at=?, notified_at=NULL WHERE id=? AND status='active'",
                (reminder_time.isoformat(), reminder_id),
            )
            if cursor.rowcount:
                return {"reminder_id": reminder_id, "rescheduled": True, "remind_at": reminder_time.isoformat()}
            exists = connection.execute("SELECT status FROM reminders WHERE id=?", (reminder_id,)).fetchone()
        return {
            "reminder_id": reminder_id,
            "rescheduled": False,
            "reason": "not_found" if exists is None else f"status_{exists['status']}",
        }

    def due_reminders(self, now: Optional[datetime] = None) -> list[dict]:
        now = now or _local_now()
        if now.tzinfo is None:
            now = now.astimezone()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM reminders WHERE status='active' ORDER BY remind_at, id"
            ).fetchall()
        due = []
        for row in rows:
            scheduled = _parse_local_datetime(row["remind_at"], "remind_at")
            if scheduled <= now:
                due.append(dict(row))
        return due

    def mark_reminders_delivered(self, reminder_ids: list[int], now: Optional[datetime] = None) -> int:
        if not reminder_ids:
            return 0
        for reminder_id in reminder_ids:
            self._validate_id(reminder_id, "reminder_id")
        delivered_time = now or _local_now()
        if delivered_time.tzinfo is None:
            delivered_time = delivered_time.astimezone()
        delivered_at = delivered_time.isoformat()
        placeholders = ",".join("?" for _ in reminder_ids)
        with self._connect() as connection:
            cursor = connection.execute(
                f"UPDATE reminders SET status='delivered', notified_at=? WHERE id IN ({placeholders}) AND status='active'",
                [delivered_at, *reminder_ids],
            )
            return cursor.rowcount

    def daily_briefing(self, now: Optional[datetime] = None) -> dict:
        now = now or _local_now()
        if now.tzinfo is None:
            now = now.astimezone()
        today = now.date().isoformat()
        pending = self.list_tasks("pending")
        due_today = [task for task in pending if task.get("due_at") and _parse_local_datetime(task["due_at"], "due_at").date().isoformat() == today]
        overdue = [task for task in pending if task.get("due_at") and _parse_local_datetime(task["due_at"], "due_at") < now and _parse_local_datetime(task["due_at"], "due_at").date().isoformat() != today]
        return {
            "date": today,
            "pending_task_count": len(pending),
            "tasks_due_today": due_today,
            "overdue_tasks": overdue,
            "due_reminders": self.due_reminders(now),
        }


    def get_scheduler_value(self, key: str) -> Optional[str]:
        with self._connect() as connection:
            row = connection.execute("SELECT value FROM scheduler_state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_scheduler_value(self, key: str, value: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO scheduler_state(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def export_markdown(self, destination: str) -> Path:
        """Export a read-only Markdown snapshot; SQLite remains authoritative."""
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = self.list_tasks("pending")
        completed = self.list_tasks("completed")
        lines = ["# AURA Tasks Export", "", "This is an export. SQLite is the source of truth.", "", "## Pending", ""]
        for task in pending:
            due = f" (due: {task['due_at']})" if task.get("due_at") else ""
            lines.append(f"- [ ] #{task['id']} [{task['priority']}] {task['title']}{due}")
        if not pending:
            lines.append("- None")
        lines.extend(["", "## Completed", ""])
        for task in completed:
            lines.append(f"- [x] #{task['id']} {task['title']}")
        if not completed:
            lines.append("- None")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

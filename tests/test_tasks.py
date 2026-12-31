from datetime import datetime, timedelta

import pytest

from tasks.service import TaskReminderService
from tasks.scheduler import ProactiveScheduler, is_quiet_time


@pytest.fixture
def service(tmp_path):
    return TaskReminderService(str(tmp_path / "tasks.db"))


def test_add_and_complete_task(service):
    task = service.add_task("Finish DSA assignment", priority="high")
    assert task["status"] == "pending"
    assert service.list_tasks("pending")[0]["title"] == "Finish DSA assignment"
    assert service.complete_task(task["task_id"])["completed"] is True
    assert service.list_tasks("pending") == []
    assert len(service.list_tasks("completed")) == 1


def test_invalid_task_priority_rejected(service):
    with pytest.raises(ValueError):
        service.add_task("Task", priority="urgent")


def test_add_reminder_and_due_query(service):
    now = datetime.now().astimezone()
    remind_at = (now + timedelta(minutes=1)).isoformat()
    reminder = service.add_reminder("Take a break", remind_at)
    assert service.due_reminders(now) == []
    due = service.due_reminders(now + timedelta(minutes=2))
    assert len(due) == 1
    assert due[0]["id"] == reminder["reminder_id"]
    assert service.mark_reminders_delivered([reminder["reminder_id"]], now) == 1
    assert service.due_reminders(now + timedelta(minutes=3)) == []


def test_past_reminder_rejected(service):
    past = (datetime.now().astimezone() - timedelta(minutes=1)).isoformat()
    with pytest.raises(ValueError):
        service.add_reminder("Past reminder", past)


def test_daily_briefing_contains_pending_and_overdue_tasks(service):
    now = datetime.now().astimezone()
    service.add_task("Due today", (now + timedelta(hours=1)).isoformat())
    service.add_task("Old task", (now - timedelta(days=1)).isoformat())
    briefing = service.daily_briefing(now)
    assert len(briefing["tasks_due_today"]) == 1
    assert len(briefing["overdue_tasks"]) == 1


def test_markdown_is_an_export_not_source_of_truth(service, tmp_path):
    service.add_task("Export me")
    export_path = service.export_markdown(str(tmp_path / "tasks.md"))
    assert "SQLite is the source of truth" in export_path.read_text(encoding="utf-8")
    assert "Export me" in export_path.read_text(encoding="utf-8")


def test_quiet_hours_support_overnight_window():
    assert is_quiet_time(datetime(2026, 12, 31, 23, 0), "22:00", "08:00")
    assert is_quiet_time(datetime(2027, 1, 1, 7, 0), "22:00", "08:00")
    assert not is_quiet_time(datetime(2027, 1, 1, 10, 0), "22:00", "08:00")


def test_scheduler_combines_missed_reminders_and_waits_for_quiet_hours(service, monkeypatch):
    now = datetime.now().astimezone()
    service.add_reminder("First", (now - timedelta(minutes=5)).isoformat()) if False else None
    # Insert overdue rows directly to simulate a machine that was asleep/off.
    with service._connect() as connection:
        connection.execute(
            "INSERT INTO reminders(title, remind_at, created_at) VALUES (?, ?, ?)",
            ("First", (now - timedelta(minutes=5)).isoformat(), now.isoformat()),
        )
        connection.execute(
            "INSERT INTO reminders(title, remind_at, created_at) VALUES (?, ?, ?)",
            ("Second", (now - timedelta(minutes=2)).isoformat(), now.isoformat()),
        )
    from core.config import TasksConfig
    config = TasksConfig(daily_briefing_enabled=False, quiet_hours_start="00:00", quiet_hours_end="00:00")
    delivered = []
    scheduler = ProactiveScheduler(service, config, lambda item: delivered.append(item) or True)
    assert scheduler.run_once(now) is True
    assert len(delivered) == 1
    assert len(delivered[0]["missed_reminders"]) == 2
    assert service.due_reminders(now) == []


def test_scheduler_does_not_deliver_when_busy(service):
    from core.config import TasksConfig
    now = datetime.now().astimezone()
    with service._connect() as connection:
        connection.execute(
            "INSERT INTO reminders(title, remind_at, created_at) VALUES (?, ?, ?)",
            ("Wait", (now - timedelta(minutes=1)).isoformat(), now.isoformat()),
        )
    scheduler = ProactiveScheduler(
        service,
        TasksConfig(quiet_hours_start="00:00", quiet_hours_end="00:00"),
        lambda item: True,
        can_notify=lambda: False,
    )
    assert scheduler.run_once(now) is False
    assert len(service.due_reminders(now)) == 1


def test_list_cancel_and_reschedule_reminders(service):
    now = datetime.now().astimezone()
    initial = (now + timedelta(hours=1)).isoformat()
    later = (now + timedelta(hours=2)).isoformat()
    first = service.add_reminder("Move appointment", initial)
    assert service.list_reminders("active")[0]["id"] == first["reminder_id"]
    changed = service.reschedule_reminder(first["reminder_id"], later)
    assert changed["rescheduled"] is True
    assert changed["remind_at"] == datetime.fromisoformat(later).astimezone().isoformat()
    cancelled = service.cancel_reminder(first["reminder_id"])
    assert cancelled["cancelled"] is True
    assert service.list_reminders("active") == []
    assert len(service.list_reminders("cancelled")) == 1


def test_cannot_reschedule_reminder_to_past(service):
    now = datetime.now().astimezone()
    reminder = service.add_reminder("Later", (now + timedelta(hours=1)).isoformat())
    past = (now - timedelta(minutes=1)).isoformat()
    with pytest.raises(ValueError):
        service.reschedule_reminder(reminder["reminder_id"], past)

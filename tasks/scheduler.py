from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Callable, Optional

from core.config import TasksConfig
from tasks.service import TaskReminderService


def _clock_minutes(value: str) -> int:
    try:
        hour, minute = (int(part) for part in value.split(":", 1))
    except (ValueError, AttributeError) as error:
        raise ValueError(f"Invalid clock time: {value!r}. Expected HH:MM.") from error
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid clock time: {value!r}. Expected HH:MM.")
    return hour * 60 + minute


def is_quiet_time(now: datetime, start: str, end: str) -> bool:
    current = now.hour * 60 + now.minute
    start_minute = _clock_minutes(start)
    end_minute = _clock_minutes(end)
    if start_minute == end_minute:
        return False
    if start_minute < end_minute:
        return start_minute <= current < end_minute
    return current >= start_minute or current < end_minute


class ProactiveScheduler:
    """Deterministic reminder/daily-briefing scheduler.

    The scheduler decides *when* a notification is due. The callback receives
    structured, local data; it does not execute task text as instructions.
    Pending alerts remain in SQLite until the callback confirms delivery.
    """

    def __init__(
        self,
        service: TaskReminderService,
        config: TasksConfig,
        on_notification: Callable[[dict], bool],
        can_notify: Optional[Callable[[], bool]] = None,
        logger=None,
    ):
        self.service = service
        self.config = config
        self.on_notification = on_notification
        self.can_notify = can_notify or (lambda: True)
        self.logger = logger or logging.getLogger("AURA")
        self.stop_event = threading.Event()
        self.thread = None

    def _daily_briefing_due(self, now: datetime) -> bool:
        if not self.config.daily_briefing_enabled:
            return False
        try:
            target_minute = _clock_minutes(self.config.daily_briefing_time)
        except ValueError:
            self.logger.exception("Invalid daily briefing time in config.")
            return False
        if now.hour * 60 + now.minute < target_minute:
            return False
        return self.service.get_scheduler_value("last_daily_briefing_date") != now.date().isoformat()

    def poll_once(self, now: Optional[datetime] = None) -> Optional[dict]:
        now = now or datetime.now().astimezone()
        if now.tzinfo is None:
            now = now.astimezone()
        if is_quiet_time(now, self.config.quiet_hours_start, self.config.quiet_hours_end):
            return None
        reminders = self.service.due_reminders(now)
        briefing_due = self._daily_briefing_due(now)
        if not reminders and not briefing_due:
            return None
        briefing = self.service.daily_briefing(now) if briefing_due else None
        return {
            "kind": "daily_briefing_and_reminders",
            "date": now.date().isoformat(),
            "missed_reminders": reminders,
            "daily_briefing": briefing,
        }

    @staticmethod
    def format_notification(notification: dict) -> str:
        pieces = []
        reminders = notification.get("missed_reminders") or []
        briefing = notification.get("daily_briefing")
        if reminders:
            if len(reminders) == 1:
                pieces.append(f"You have a reminder: {reminders[0]['title']}.")
            else:
                titles = "; ".join(item["title"] for item in reminders[:6])
                extra = len(reminders) - 6
                suffix = f" And {extra} more." if extra > 0 else "."
                pieces.append(f"You have {len(reminders)} reminders due: {titles}{suffix}")
        if briefing:
            due_today = briefing.get("tasks_due_today") or []
            overdue = briefing.get("overdue_tasks") or []
            pending = briefing.get("pending_task_count", 0)
            if not pieces:
                pieces.append("Here is your daily briefing.")
            pieces.append(f"You have {pending} pending task(s).")
            if due_today:
                pieces.append(f"{len(due_today)} task(s) are due today.")
            if overdue:
                pieces.append(f"{len(overdue)} task(s) are overdue. I will not reschedule them without asking.")
        return " ".join(pieces) or "You have an AURA notification."

    def run_once(self, now: Optional[datetime] = None) -> bool:
        notification = self.poll_once(now)
        if notification is None or not self.can_notify():
            return False
        delivered = bool(self.on_notification(notification))
        if not delivered:
            return False
        reminders = notification.get("missed_reminders") or []
        if reminders:
            self.service.mark_reminders_delivered([item["id"] for item in reminders], now)
        if notification.get("daily_briefing"):
            delivered_at = now or datetime.now().astimezone()
            self.service.set_scheduler_value("last_daily_briefing_date", delivered_at.date().isoformat())
        self.logger.info("Proactive notification delivered.")
        return True

    def _run(self):
        interval = self.config.poll_interval_seconds
        while not self.stop_event.is_set():
            try:
                self.run_once()
            except Exception:
                self.logger.exception("Proactive scheduler iteration failed.")
            self.stop_event.wait(interval)

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name="AURA-proactive-scheduler", daemon=True)
        self.thread.start()
        self.logger.info("Proactive scheduler started.")

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.thread = None

from __future__ import annotations

import ast
import operator
import platform
import psutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from core.config import AURAConfig, load_config
from memory.service import MemoryService
from tasks.service import TaskReminderService


APP_LAUNCH_COOLDOWN = 2.0
_last_app_launch: dict[str, float] = {}
_app_launch_lock = threading.Lock()
_services_lock = threading.Lock()
_memory_services: dict[str, MemoryService] = {}
_task_services: dict[str, TaskReminderService] = {}


def _config_or_load(config: Optional[AURAConfig] = None) -> AURAConfig:
    return config if config is not None else load_config()


def get_memory_service(config: Optional[AURAConfig] = None) -> MemoryService:
    config = _config_or_load(config)
    if not config.memory.enabled:
        raise RuntimeError("AURA memory is disabled in configuration.")
    path = str(Path(config.memory.database_path).expanduser().resolve())
    with _services_lock:
        if path not in _memory_services:
            _memory_services[path] = MemoryService(path)
        return _memory_services[path]


def get_task_service(config: Optional[AURAConfig] = None) -> TaskReminderService:
    config = _config_or_load(config)
    if not config.tasks.enabled:
        raise RuntimeError("AURA tasks and reminders are disabled in configuration.")
    path = str(Path(config.tasks.database_path).expanduser().resolve())
    with _services_lock:
        if path not in _task_services:
            _task_services[path] = TaskReminderService(path)
        return _task_services[path]


def get_current_time() -> str:
    return datetime.now().astimezone().strftime("%A, %d %B %Y, %I:%M:%S %p %Z")


def get_system_info() -> dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "processor": platform.processor(),
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "ram_used_percent": psutil.virtual_memory().percent,
    }


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}


def calculate(expression: str):
    if len(expression) > 100:
        raise ValueError("Expression is too long.")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp):
            operation = ALLOWED_OPERATORS.get(type(node.op))
            if operation is None:
                raise ValueError("Operator not allowed.")
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent is too large.")
            result = operation(left, right)
            if abs(result) > 1e100:
                raise ValueError("Result is too large.")
            return result
        if isinstance(node, ast.UnaryOp):
            operation = ALLOWED_OPERATORS.get(type(node.op))
            if operation is None:
                raise ValueError("Operator not allowed.")
            return operation(evaluate(node.operand))
        raise ValueError("Invalid mathematical expression.")

    return evaluate(tree)


def open_application(name: str, config: Optional[AURAConfig] = None) -> str:
    if not isinstance(name, str):
        raise ValueError("Application name must be text.")
    name = name.strip().lower()
    config = _config_or_load(config)
    applications = config.applications.model_dump()
    if name not in applications:
        raise ValueError(f"Application not allowed: {name}")
    configured_path = applications[name]
    if not configured_path:
        raise FileNotFoundError(
            f"No executable path is configured for {name}. Update config.yaml."
        )
    executable = Path(configured_path).expanduser()
    if not executable.is_file():
        raise FileNotFoundError(f"Application executable not found: {executable}")
    with _app_launch_lock:
        current_time = time.monotonic()
        last_launch = _last_app_launch.get(name, 0.0)
        if current_time - last_launch < APP_LAUNCH_COOLDOWN:
            return f"{name} was opened recently. Duplicate launch ignored."
        subprocess.Popen([str(executable)], shell=False)
        _last_app_launch[name] = current_time
    return f"Opening {name}."


def remember_memory(category: str, content: str, config: Optional[AURAConfig] = None):
    memory_id = get_memory_service(config).remember(category, content)
    return {"success": True, "memory_id": memory_id, "message": "Memory saved successfully."}


def search_memories(query: str, config: Optional[AURAConfig] = None):
    return get_memory_service(config).recall(query)


def list_memories(config: Optional[AURAConfig] = None):
    return get_memory_service(config).get_all()


# Tool schemas and argument validation live together so the model-facing schema
# cannot silently drift away from the runtime validator.
TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "get_current_time": {
        "description": "Returns the current local date and time.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    "get_system_info": {
        "description": "Returns system information including CPU and RAM usage.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    "calculate": {
        "description": "Safely evaluates a mathematical expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "Mathematical expression to calculate."}}, "required": ["expression"], "additionalProperties": False},
    },
    "open_application": {
        "description": "Open an application that is explicitly allowed in AURA's applications configuration. Never use this for arbitrary commands or paths.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string", "enum": ["chrome", "vscode", "notepad", "explorer"], "description": "Configured application name."}}, "required": ["name"], "additionalProperties": False},
    },
    "remember_memory": {
        "description": "Save information to persistent memory only when the user explicitly asks AURA to remember or save it.",
        "parameters": {"type": "object", "properties": {"category": {"type": "string", "description": "Memory category, such as preference, skill, project, or goal."}, "content": {"type": "string", "description": "Information the user explicitly asked AURA to remember."}}, "required": ["category", "content"], "additionalProperties": False},
    },
    "search_memories": {
        "description": "Search AURA's persistent memories for information relevant to the user's question.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Keywords to search for in saved memories."}}, "required": ["query"], "additionalProperties": False},
    },
    "list_memories": {
        "description": "Retrieve all memories saved in AURA's persistent memory.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    "add_task": {
        "description": "Add a task to AURA's local task list. due_at is optional ISO-8601 local datetime, priority is low, normal, or high.",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "due_at": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "normal", "high"]}}, "required": ["title"], "additionalProperties": False},
    },
    "list_tasks": {
        "description": "List local tasks. status may be pending or completed.",
        "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["pending", "completed"]}}, "required": [], "additionalProperties": False},
    },
    "complete_task": {
        "description": "Mark an existing task as completed using its numeric task ID.",
        "parameters": {"type": "object", "properties": {"task_id": {"type": "integer"}}, "required": ["task_id"], "additionalProperties": False},
    },
    "add_reminder": {
        "description": "Create a local reminder for an ISO-8601 date and time. The reminder is stored locally.",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "remind_at": {"type": "string"}}, "required": ["title", "remind_at"], "additionalProperties": False},
    },
    "get_daily_briefing": {
        "description": "Return a deterministic summary of today's pending tasks and due reminders.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    "list_reminders": {
        "description": "List local reminders. status may be active, delivered, or cancelled.",
        "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["active", "delivered", "cancelled"]}}, "required": [], "additionalProperties": False},
    },
    "cancel_reminder": {
        "description": "Cancel an active reminder using its numeric reminder ID.",
        "parameters": {"type": "object", "properties": {"reminder_id": {"type": "integer"}}, "required": ["reminder_id"], "additionalProperties": False},
    },
    "reschedule_reminder": {
        "description": "Reschedule an active reminder to a future ISO-8601 local date-time, only when the user asks for the change.",
        "parameters": {"type": "object", "properties": {"reminder_id": {"type": "integer"}, "remind_at": {"type": "string"}}, "required": ["reminder_id", "remind_at"], "additionalProperties": False},
    },
}


def get_tool_schemas() -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": name, **definition}}
        for name, definition in TOOL_DEFINITIONS.items()
    ]


def _validate_arguments(name: str, arguments: dict[str, Any]):
    schema = TOOL_DEFINITIONS[name]["parameters"]
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    properties = schema.get("properties", {})
    unknown = set(arguments) - set(properties)
    if unknown and schema.get("additionalProperties") is False:
        raise ValueError(f"Unexpected argument(s): {', '.join(sorted(unknown))}")
    missing = set(schema.get("required", [])) - set(arguments)
    if missing:
        raise ValueError(f"Missing required argument(s): {', '.join(sorted(missing))}")
    type_map = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
    for key, value in arguments.items():
        spec = properties[key]
        expected = type_map.get(spec.get("type"))
        if expected and (isinstance(value, bool) and spec.get("type") != "boolean" or not isinstance(value, expected)):
            raise ValueError(f"Argument '{key}' must be {spec.get('type')}.")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"Argument '{key}' must be one of: {', '.join(spec['enum'])}.")


def execute_tool(name: str, arguments: dict, config: Optional[AURAConfig] = None):
    if name not in TOOL_DEFINITIONS:
        raise ValueError(f"Tool not allowed: {name}")
    _validate_arguments(name, arguments)
    handlers = {
        "get_current_time": lambda: get_current_time(),
        "get_system_info": lambda: get_system_info(),
        "calculate": lambda: calculate(**arguments),
        "open_application": lambda: open_application(config=config, **arguments),
        "remember_memory": lambda: remember_memory(config=config, **arguments),
        "search_memories": lambda: search_memories(config=config, **arguments),
        "list_memories": lambda: list_memories(config=config),
        "add_task": lambda: get_task_service(config).add_task(**arguments),
        "list_tasks": lambda: get_task_service(config).list_tasks(**arguments),
        "complete_task": lambda: get_task_service(config).complete_task(**arguments),
        "add_reminder": lambda: get_task_service(config).add_reminder(**arguments),
        "get_daily_briefing": lambda: get_task_service(config).daily_briefing(),
        "list_reminders": lambda: get_task_service(config).list_reminders(**arguments),
        "cancel_reminder": lambda: get_task_service(config).cancel_reminder(**arguments),
        "reschedule_reminder": lambda: get_task_service(config).reschedule_reminder(**arguments),
    }
    return handlers[name]()

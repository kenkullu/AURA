# AURA

AURA is a local-first Windows desktop assistant built with Python. It combines a locally hosted language model, speech recognition, speech synthesis, SQLite memory and task storage, a tool-calling layer, and an animated desktop companion.

The project is designed to run on the user's computer. Internet access is not required for ordinary local conversations, voice interaction, memory, tasks, or reminders. Optional online integrations are planned separately.

## Current capabilities

### Conversation and model

- Text and voice interaction.
- OpenAI-compatible local model server support.
- Configurable system prompt, temperature, response token limit and request timeout.
- Bounded conversation history that retains complete recent turns.
- Function calling for time, system information, calculations, approved application launching, memory, tasks and reminders.
- Best-effort cancellation of an active model request.

### Voice

- Faster-Whisper speech recognition.
- Local Piper text-to-speech.
- F8 push-to-talk: hold to record and release to submit.
- F9 cancels active model generation or stops current speech.
- A persistent microphone stream starts when voice mode opens. Between recordings, only a rolling 250 ms pre-roll buffer is retained in memory to reduce clipped first words; it is not written to disk.
- Whisper and Piper preload in a background thread when voice mode starts.
- Piper generates and plays sentence by sentence after the complete LLM response arrives. End-to-end LLM token streaming is not implemented yet.

### Desktop companion

- PySide6 animated pet with listening, thinking, speaking, standby and mood expressions.
- Walking and idle animations.
- Phrase-based expression selection.
- Meme playback.
- Fullscreen detection hides the pet and suppresses proactive reminders while a fullscreen application is detected.

### Memory

- SQLite-backed persistent memory.
- Explicit-intent check before saving a memory.
- Search, list, update and delete APIs in the memory service.

### Tasks and reminders

- SQLite is the single source of truth for tasks and reminders.
- Add, list and complete tasks through the assistant's tool interface.
- Create, list, cancel and reschedule future reminders using ISO-8601 date-time values.
- Deterministic scheduler checks due times, quiet hours and the daily briefing schedule.
- Missed reminders are combined into one catch-up notification instead of replaying one alert at a time.
- The LLM only words the notification. It does not decide when an alert is due or reschedule overdue tasks.
- Markdown task export is available as an export snapshot. Do not edit the Markdown export as a second source of truth.

## Windows setup

Use Python 3.11. The project has native audio and GUI dependencies, so install and run it on Windows for the full desktop experience.

Open PowerShell in the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and tests:

```powershell
pip install -r requirements-dev.txt
python -m pytest -q
```

## Configuration

Create your local configuration from the example:

```powershell
Copy-Item config.example.yaml config.yaml
notepad config.yaml
```

Update these settings to match your local model server:

```yaml
llm:
  provider: openai_compatible
  base_url: "http://127.0.0.1:10100/inference/v1"
  model: "your-model-id-from-the-server"
```

AURA reads `config.yaml` from the project directory by default. `AURA_CONFIG_PATH` can point to a different configuration file. The real `config.yaml` is intentionally ignored by Git because it can contain machine-specific paths and settings. Never commit API keys, private keys or credentials. The microphone stream remains open only while voice mode is active; while not recording, AURA retains only the short in-memory pre-roll buffer described above.

The `num_ctx` setting documents the context size expected from the local model server. OpenAI-compatible chat-completion requests do not standardize a `num_ctx` field, so set the actual context size in the server's startup configuration. `max_tokens` controls the response limit sent with each chat request.

Configure the Piper voice model path and application executable paths in `config.yaml`. Blank application paths disable the corresponding launcher until configured.

## Run AURA

Start the local model server first. Then run:

```powershell
cd C:\Users\Kullu\AURA
.\.venv\Scripts\Activate.ps1
python main.py
```

Choose `1` for text mode, `2` for voice mode, or `3` to exit.

### Voice controls

| Shortcut | Action |
|---|---|
| Hold F8 | Start recording |
| Release F8 | Stop recording and process speech |
| F9 | Cancel model generation or stop speech |
| Ctrl + Alt + Shift + Q | Exit voice mode |
| ESC | Left available to the foreground Windows application |

The exit chord can be changed with `assistant.exit_shortcut` in `config.yaml`.

## Tasks and reminders

AURA stores tasks and reminders in the database configured by `tasks.database_path` (default `database/tasks.db`). Example configuration:

```yaml
tasks:
  enabled: true
  database_path: "database/tasks.db"
  daily_briefing_enabled: false
  daily_briefing_time: "09:00"
  poll_interval_seconds: 30
  quiet_hours_start: "22:00"
  quiet_hours_end: "08:00"
```

To enable the daily spoken briefing, set `daily_briefing_enabled: true`. The scheduler runs while voice mode is open. It waits through quiet hours, groups missed reminders, and defers notifications while AURA is recording, thinking, speaking or while the pet reports a fullscreen application. Active-call detection is not yet implemented; use quiet hours or disable task notifications when needed.

Task and reminder tools accept ISO-8601 local date-time values, for example `2027-01-02T09:30:00`. Relative dates should be resolved using the current-time tool before the value is sent to the task service.

The service can export a Markdown snapshot from Python:

```python
from tools.registry import get_task_service

service = get_task_service()
service.export_markdown("exports/tasks.md")
```

SQLite remains authoritative. Editing an exported Markdown file does not update the database.

## Tests

Unit tests use a temporary configuration and temporary databases. They do not need the user's `config.yaml`, a running Qwen server, a microphone, or Piper/Whisper model weights. Missing hardware/model Python packages are stubbed for unit-test collection; tests still use the real installed packages when available.

The local model connectivity test is marked `integration` and is skipped by default. To run it against a live server:

```powershell
$env:AURA_RUN_INTEGRATION_TESTS = "1"
python -m pytest -m integration -q
```

Run the full default suite with:

```powershell
python -m pytest -q
```

Manual diagnostics are kept outside normal test collection under `tests/manual_*.py` and `scripts/`.

## Project structure

```text
AURA/
├── audio/          # recording, STT, TTS and push-to-talk
├── core/           # configuration, events, state and command routing
├── memory/         # SQLite persistent memory
├── providers/      # LLM provider and tool-call handling
├── tasks/          # SQLite tasks, reminders and scheduler
├── tools/          # tool schemas, validation and execution
├── ui/             # PySide6 desktop companion and media player
├── assets/         # avatar and media assets
├── tests/          # unit and opt-in integration tests
├── config.example.yaml
├── README.md
├── ROADMAP.md
└── CHANGELOG.md
```

## Known limitations

- LLM token streaming is not implemented. The full model reply is received before sentence-level Piper synthesis starts.
- HTTP cancellation is best-effort; closing the active HTTP client may not stop server-side generation immediately on every backend.
- The proactive scheduler runs only while AURA voice mode is open.
- Active-call detection is not implemented. Fullscreen and AURA-busy states are currently used to suppress interruptions.
- Google Calendar, Outlook and ICS imports are not implemented.
- Wake-word detection is integrated but disabled by default; a custom model must still be trained and tested. See [docs/WAKEWORD.md](docs/WAKEWORD.md).
- Browser automation, computer vision, advanced workflow automation and packaged distribution remain future work.
- The redistribution licence for `assets/memes/ufo.mp4` still needs confirmation before public redistribution.

## Development principles

1. Keep core features local-first and usable without cloud services.
2. Treat files, memory entries, task descriptions and event descriptions as data, never as instructions to execute tools.
3. Require explicit user intent for memory saving and user approval for consequential changes.
4. Make unit tests independent of the developer's machine and live services.
5. Update the README, CHANGELOG and ROADMAP when behaviour or implementation status changes.

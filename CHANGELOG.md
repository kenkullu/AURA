# Changelog

All notable changes to AURA are documented here. This project is under active development.

## Unreleased

### Added

- Configurable system prompt and concise spoken-response guidance.
- Bounded conversation history that keeps complete recent turns.
- Model-facing tool schemas generated from the same definitions used for runtime argument validation.
- LLM access to the approved `open_application` tool.
- Local SQLite task and reminder storage, task tools, reminder listing/cancellation/rescheduling, daily briefing data and deterministic scheduler.
- Quiet-hour handling, fullscreen/busy-state suppression and combined catch-up reminders.
- Markdown task export as a one-way snapshot of SQLite data.
- Sentence-level Piper synthesis and playback.
- Background preload of Whisper and Piper when voice mode starts.
- Persistent microphone stream started at voice-mode launch, with a short in-memory pre-roll buffer ready before the first F8 press.
- Configurable Ctrl+Alt+Shift+Q voice-mode exit chord; ESC no longer exits AURA globally.
- Best-effort F9 cancellation for active LLM generation and current speech.
- Temporary test configuration, opt-in integration test marker and hardware-library test stubs.
- Runtime/development requirements split.

### Fixed

- Corrected default provider and removed machine-specific VS Code path from configuration defaults.
- Passed one loaded configuration through the LLM, tool handler and voice audio components.
- Isolated EventBus subscriber failures so other callbacks still run.
- Scoped duplicate tool-call IDs to a user request rather than the lifetime of the process.
- Made system-information tests portable across operating systems.
- Removed UTF-8 BOMs from affected text source files.
- Renamed manual diagnostics so they are not collected as unit tests.
- Replaced the hard-coded model banner with the configured model ID.

### Notes

- True end-to-end LLM token streaming is still planned. Sentence-level TTS begins only after the complete model answer is returned.
- HTTP request cancellation is best-effort and backend-dependent.
- The licence/redistribution rights for `assets/memes/ufo.mp4` remain to be verified.

## 0.1.0 - 2026-12-28

- Initial public repository baseline with text and voice modes, local LLM integration, Faster-Whisper, Piper, SQLite memory, tool calling and the animated desktop companion.

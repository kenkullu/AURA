# AURA Development Roadmap

A practical roadmap for developing AURA into a capable, local-first Windows AI assistant. This document distinguishes implemented functionality from partial foundations and future work. A checkbox is marked complete only when the current source implements it and there is a corresponding test or an explicit implementation path.

**Current version:** 0.1.0 (development changes unreleased)
**Primary platform:** Windows 10/11
**Language:** Python 3.11
**Model interface:** OpenAI-compatible local inference server
**Repository:** https://github.com/kenkullu/AURA

## Current status

AURA has text and voice interaction, local model connectivity, Faster-Whisper STT, Piper TTS, a PySide6 desktop companion, SQLite memory, tool calling, and a new local task/reminder foundation.

The updated portable unit-test checkpoint is **173 passed, 1 skipped** in the current development environment. The skipped test is the opt-in live-model integration test. This is not a claim that every hardware combination or live model backend has been tested.

### Immediate stability work completed in this update

- [x] Add a configurable system prompt.
- [x] Bound chat history by complete conversation turns.
- [x] Configure response token limits instead of hard-coding `max_tokens`.
- [x] Make approved application launching callable by the LLM.
- [x] Generate tool schemas from the same registry definitions used for argument validation.
- [x] Scope duplicate tool-call IDs to one user request.
- [x] Add best-effort F9 cancellation for an active LLM request and speech playback.
- [x] Replace global ESC exit with a configurable multi-key exit chord.
- [x] Isolate EventBus subscriber exceptions.
- [x] Preload Whisper and Piper on a background thread when voice mode starts.
- [x] Reuse a persistent microphone stream and keep a short pre-roll buffer.
- [x] Start the stream when voice mode starts so the pre-roll buffer is ready before the first F8 press.
- [x] Pass the loaded configuration into the LLM, tool handler and audio components.
- [x] Remove the user-specific VS Code path from configuration defaults.
- [x] Make unit tests use a temporary configuration and temporary databases.
- [x] Mark live-model tests as integration tests and skip them by default.
- [x] Make system-information tests portable across operating systems.
- [x] Move manual diagnostics out of normal test collection.
- [x] Split runtime and development requirements.
- [x] Remove UTF-8 BOMs from affected text source files.
- [x] Display the configured model name instead of a hard-coded Qwen label.

Remaining stability work:

- [ ] Verify F9 cancellation behaviour against each supported local inference backend. HTTP client closure is best-effort and may not terminate server-side generation immediately.
- [ ] Add a Windows desktop smoke test for the pet and notification interactions.
- [ ] Add active-call detection or a user-controlled Do Not Disturb mode for proactive notifications.
- [ ] Verify the redistribution rights for `assets/memes/ufo.mp4`.

---

# Phase 1: Core Foundation

**Status: Implemented foundation**

- [x] Modular Python architecture.
- [x] YAML configuration with Pydantic validation.
- [x] Logging system.
- [x] Event-based communication.
- [x] Centralized assistant state management.
- [x] Local LLM integration through an OpenAI-compatible API.
- [x] Text conversation mode.
- [x] Tool-calling framework.
- [x] Tool iteration limit.
- [x] Automated unit-test suite.
- [x] Local configuration excluded from Git.
- [x] Example configuration supplied.
- [x] Configuration passed into runtime components instead of repeatedly loaded in common tool/audio paths.

Future improvements:

- [ ] Formal provider interface for multiple local inference backends.
- [ ] Provider capability detection.
- [ ] Stronger startup health checks.
- [ ] Better model-server reconnect and recovery strategy.

# Phase 2: Voice Interaction

**Status: Implemented foundation; performance improvements in progress**

- [x] Microphone recording.
- [x] Faster-Whisper speech recognition.
- [x] Piper local text-to-speech.
- [x] Push-to-talk interaction.
- [x] F8 recording control.
- [x] F9 speech interruption and best-effort generation cancellation.
- [x] Persistent microphone stream.
- [x] Short pre-roll buffer to reduce clipped first words.
- [x] Background Whisper/Piper preload.
- [x] English recognition configuration.
- [x] Voice lifecycle management.
- [x] Sentence-level Piper generation and playback after a complete model response.

Remaining:

- [ ] True LLM token streaming.
- [ ] Generate and play speech while the LLM is still producing the answer.
- [ ] Better speech endpoint detection and voice activity tuning.
- [ ] Noise reduction and echo cancellation.
- [ ] More reliable microphone recovery after device changes.
- [ ] Optional multilingual recognition.
- [ ] Test interruption across Qwen/llama.cpp and other supported servers.

# Phase 3: Desktop Companion

**Status: Implemented foundation**

- [x] PySide6 desktop interface.
- [x] Animated avatar.
- [x] Listening, thinking and speaking expressions.
- [x] Happy, confused, annoyed, concerned, flustered and neutral expressions.
- [x] Standby state.
- [x] Walking animation.
- [x] Phrase-based expression selection.
- [x] Meme playback.
- [x] Desktop pet controls.
- [x] Fullscreen detection that hides the pet.
- [x] Scheduler can defer notifications while AURA is busy or fullscreen is detected.

Remaining:

- [ ] More natural transitions between expressions.
- [ ] Better lip synchronization.
- [ ] More idle and interaction animations.
- [ ] Settings and notification interface.
- [ ] User-configurable avatar and appearance.
- [ ] Windows multi-monitor and DPI smoke testing.

# Phase 4: Memory and Tool System

**Status: Foundation implemented**

Memory:

- [x] SQLite memory database.
- [x] Memory service.
- [x] Explicit-intent check before saving memory.
- [x] Memory search and listing.
- [x] Memory update and delete service methods.

Tools:

- [x] Central tool registry.
- [x] Current time tool.
- [x] System information tool.
- [x] Safe AST-based calculator.
- [x] Approved application-opening tool.
- [x] LLM can now call the application-opening tool.
- [x] Memory tools.
- [x] Shared tool definitions for model schemas and runtime validation.
- [x] Strict argument validation and additional-argument rejection.
- [x] Tool-call IDs scoped to the current user request.

Remaining:

- [ ] Better memory retrieval and relevance ranking.
- [ ] Context-aware memory selection.
- [ ] Memory cleanup and deduplication.
- [ ] Conversation summarization into long-term context.
- [ ] User-facing memory management interface.
- [ ] Explicit forget/update tools exposed through the LLM.

# Phase 5: Conversation Quality and Responsiveness

**Status: Foundation implemented; streaming remains planned**

- [x] System prompt with AURA identity, tone and safe tool-use instructions.
- [x] Concise-response guidance for voice interactions.
- [x] Bounded conversation history that preserves recent complete turns.
- [x] Configurable maximum response tokens.
- [x] Best-effort cancellation of an active model request.
- [x] F9 stops current speech and requests cancellation of active generation.
- [x] Sentence-level Piper playback to avoid synthesizing the entire answer into one large audio buffer.

Remaining:

- [ ] True LLM token streaming.
- [ ] Sentence segmentation while tokens arrive.
- [ ] End-to-end LLM-to-TTS streaming.
- [ ] Stronger context-window budgeting. `num_ctx` must be set at the local server because it is not a standard OpenAI-compatible chat-completion request parameter.
- [ ] Automatic conversation summarization when old turns are trimmed.
- [ ] Tool calling during streaming.
- [ ] Model-independent provider abstraction.
- [ ] Cancellation confirmation and backend-specific cancellation tests.

# Phase 6: Personality and Conversational Intelligence

**Status: Partial foundation**

- [x] Phrase-based expression classification.
- [x] Multiple expression categories.
- [x] System-level personality and response style instructions.

Remaining:

- [ ] Context-aware emotional interpretation.
- [ ] More consistent personality across sessions.
- [ ] Better conversational continuity using selected memories.
- [ ] Adaptive response length and style.
- [ ] Better ambiguity detection.
- [ ] Improved intent detection beyond exact command routing.

# Phase 7: Local Tasks, Reminders and Proactive Assistance

**Status: Local foundation implemented; calendar integrations deferred**

The first version is deliberately small and local. SQLite is the one source of truth. Markdown is an export format only; it must not become a second editable task store.

Task and reminder storage:

- [x] SQLite tables for tasks and reminders.
- [x] Add tasks.
- [x] List pending and completed tasks.
- [x] Mark a task completed.
- [x] Create future reminders.
- [x] Query due reminders.
- [x] Store reminder delivery state.
- [x] Export tasks to Markdown as a snapshot.
- [x] Daily briefing data built from the database.

Deterministic proactive scheduler:

- [x] Code decides when reminders are due.
- [x] LLM is used only to word a due notification; it does not decide whether something is due.
- [x] Combine missed reminders into one catch-up notice.
- [x] Defer notifications during configured quiet hours.
- [x] Defer while AURA is recording, thinking or speaking.
- [x] Defer when the pet detects a fullscreen application.
- [x] Optional daily briefing at a configurable time.
- [x] Persist daily-briefing delivery date to avoid duplicates.
- [x] Do not automatically reschedule overdue tasks; tell the user and wait for approval.
- [x] Task/reminder text is passed as untrusted data, not executed as tool instructions.

Remaining:

- [ ] Add a user-controlled Do Not Disturb mode.
- [ ] Detect active calls where Windows exposes a reliable signal.
- [x] List, cancel and reschedule active reminders through tool calls.
- [ ] Add an explicit snooze action for reminders.
- [ ] Add task editing/deletion and explicit due-date rescheduling tools with confirmation.
- [ ] Add desktop popup notification mode.
- [ ] Add notification history and per-day alert limits.
- [ ] Add daily/weekly task summaries.
- [ ] Import local ICS calendars.
- [ ] Add Google Calendar integration later, with account sign-in and explicit permissions.
- [ ] Add Outlook Calendar integration later, with account sign-in and explicit permissions.

Google and Outlook are intentionally postponed until local tasks and reminders are dependable.

# Phase 8: Wake-Word Activation

**Status: Runtime integrated and unit-tested; custom model and hardware testing pending**

- [x] Wake-word recording dataset preparation.
- [x] Positive and negative recording collection.
- [ ] Custom wake-word model training.
- [ ] False activation reduction.
- [ ] Missed activation reduction.
- [ ] Background wake-word detection (code complete; not tested on a real microphone).
- [ ] Reliable always-listening microphone lifecycle.
- [ ] CPU and memory optimization.

Target phrase: to be confirmed from the recorded dataset (this roadmap previously said **"Hey AURA"**). Wake-word activation remains disabled until false-trigger behaviour is tested.

# Phase 9: Computer and Application Control

**Status: Basic application opening implemented; other controls planned**

- [x] Allowlisted application launcher.
- [x] Configurable executable paths.
- [x] `shell=False` process launch.
- [x] Duplicate-launch cooldown.
- [x] LLM tool schema for approved application opening.
- [ ] Application closing with confirmation where needed.
- [ ] Application/window switching.
- [ ] Volume and brightness control.
- [ ] Media controls.
- [ ] Browser automation.
- [ ] Safe file and folder operations.
- [ ] Permission system for sensitive commands.
- [ ] Action history and recovery.

# Phase 10: Internet and Information Access

**Status: Planned**

- [ ] Optional internet search.
- [ ] Website retrieval.
- [ ] Source-aware answer generation.
- [ ] Search result summarization.
- [ ] Multiple-source comparison.
- [ ] Clear separation between local-only and online actions.
- [ ] User-controlled online-service permissions.

# Phase 11: Computer Vision and Visual Assistance

**Status: Planned**

- [ ] Screenshot understanding.
- [ ] Visual question answering.
- [ ] Object recognition.
- [ ] Screen-aware assistance.
- [ ] Optional camera integration.
- [ ] Local vision model support.
- [ ] Visible camera activity indicator and permission control.

# Phase 12: Automation Engine

**Status: Planned**

- [ ] Multi-step task execution.
- [ ] Task planning and workflow management.
- [ ] Conditional automation.
- [ ] Background task execution.
- [ ] Execution monitoring.
- [ ] Retry and recovery mechanisms.
- [ ] Cancellation and approval checkpoints.
- [ ] Task history.

# Phase 13: Security, Reliability and Testing

**Status: Core improvements implemented; further hardening planned**

- [x] Local `config.yaml` ignored by Git.
- [x] `config.example.yaml` supplied.
- [x] Application allowlist and `shell=False`.
- [x] Safe calculator expression evaluation.
- [x] Explicit-intent gate for memory saving.
- [x] Tool iteration limit.
- [x] Strict tool argument validation.
- [x] Confirmation before full shutdown.
- [x] Configurable exit chord instead of global ESC exit.
- [x] Subscriber exception isolation in EventBus.
- [x] Temporary config and databases in tests.
- [x] Live model test marked integration.
- [x] Portable system-information test.
- [x] Manual diagnostics excluded from test collection.
- [x] `requirements-dev.txt` separated from runtime dependencies.
- [x] UTF-8 BOM cleanup.

Remaining:

- [ ] Active-call detection or manual Do Not Disturb.
- [ ] Better secret storage if cloud credentials are introduced.
- [ ] Crash recovery and startup diagnostics.
- [ ] Resource monitoring for CPU, RAM and VRAM.
- [ ] More integration tests on Windows hardware.
- [ ] Cancellation tests against all supported inference servers.
- [ ] Dependency/security update process.
- [ ] Verify all third-party asset and model licences.

# Phase 14: User Interface Improvements

**Status: Planned**

- [ ] Settings interface.
- [ ] Memory management interface.
- [ ] Task/reminder dashboard.
- [ ] Conversation history.
- [ ] Audio device selection.
- [ ] Model/provider settings.
- [ ] Permission management.
- [ ] Notification controls and Do Not Disturb.
- [ ] Customizable avatar appearance.

# Phase 15: Distribution

**Status: Planned**

- [ ] Windows installation package.
- [ ] First-run configuration wizard.
- [ ] Model setup assistance.
- [ ] Dependency and hardware checks.
- [ ] Startup integration.
- [ ] Update mechanism.
- [ ] Backup and restore support.
- [ ] Release builds.
- [ ] Troubleshooting guide.
- [ ] Asset and model licence audit.
- [ ] Confirm redistribution rights for the UFO meme before public redistribution.

---

# Additional Future Features

## Ask About Selected Text

**Status: Planned**

- [ ] Select text in another Windows application and use a global shortcut.
- [ ] Silent mode: text-only answer in a dismissible popup, with no voice or pet reaction.
- [ ] AURA mode: speak the answer with an appropriate expression.
- [ ] Separate configurable shortcuts.
- [ ] Restore the user's clipboard after temporary selection capture.
- [ ] Handle applications that do not expose selected text.

## Anime-Style Female Voice

**Status: Planned**

- [ ] Local voice model with a licence that permits the intended use.
- [ ] Expressive delivery that matches avatar expressions.
- [ ] Voice selection and configuration.
- [ ] Responsive synthesis suitable for the target hardware.

## Advanced Activation and Closing Commands

**Status: Basic lifecycle commands implemented**

- [x] Wake command routing.
- [x] Standby command routing.
- [x] Shutdown confirmation flow.
- [ ] User-editable activation phrase list.
- [ ] Additional natural-language lifecycle commands.
- [ ] Better confirmation UX.

## People Recognition and Camera Features

**Status: Long-term; privacy-sensitive**

- [ ] Object identification through an explicitly activated camera.
- [ ] Enrolment only for people who have given informed consent.
- [ ] Store face data locally.
- [ ] Provide deletion of enrolled face data.
- [ ] Label unenrolled people as unknown.
- [ ] Camera active only when requested, with a visible indicator.

# Long-Term Vision

AURA should become a personal desktop assistant that can understand voice commands, maintain useful context, manage tasks and reminders, control permitted applications, automate workflows and interact naturally through its desktop companion.

The development rule is: **make each layer reliable before adding autonomy on top of it.** The assistant should remain local-first, user-controlled and explicit about what it has and has not done.

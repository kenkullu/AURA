# AURA Development Roadmap



A roadmap for developing AURA into a capable, local-first Windows AI assistant.



## Current Status



AURA has an operational foundation with text and voice interaction, local LLM connectivity, speech recognition, speech synthesis, persistent memory components, tool calling and an animated desktop companion.



The current automated test checkpoint is 152 passing tests.



\---



## Phase 1: Core Foundation

Status: Implemented



\- \[x] Modular Python architecture

\- \[x] YAML configuration with Pydantic validation

\- \[x] Logging system

\- \[x] Event-based communication

\- \[x] Centralized assistant state management

\- \[x] Local LLM integration

\- \[x] Text conversation mode

\- \[x] Tool-calling framework

\- \[x] Automated test suite



## Phase 2: Voice Interaction

Status: Implemented



\- \[x] Microphone recording

\- \[x] Faster-Whisper speech recognition

\- \[x] Piper text-to-speech

\- \[x] Push-to-talk interaction

\- \[x] F8 recording control

\- \[x] F9 speech interruption

\- \[x] Voice controller

\- \[x] English recognition configuration

\- \[x] Voice lifecycle management



## Phase 3: Desktop Companion

Status: Implemented



\- \[x] PySide6 desktop interface

\- \[x] Animated avatar

\- \[x] Listening and thinking expressions

\- \[x] Speaking expressions

\- \[x] Walking animation

\- \[x] Phrase-based expression detection

\- \[x] Meme playback

\- \[x] Desktop pet controls



## Phase 4: Memory and Tools

Status: Foundation implemented



\- \[x] SQLite memory database

\- \[x] Memory service

\- \[x] Explicit memory-saving functionality

\- \[x] Tool registry

\- \[x] System information tool

\- \[x] Current time tool

\- \[x] Calculator tool

\- \[x] Memory tool integration



Future improvements:

\- \[ ] Better memory retrieval

\- \[ ] Context-aware memory selection

\- \[ ] Memory cleanup and organization

\- \[ ] Conversation summarization

\- \[ ] User-controlled memory management



## Phase 5: Faster and More Natural Conversations

Status: Planned



\- \[ ] True LLM token streaming

\- \[ ] Sentence-by-sentence speech generation during streaming

\- \[ ] Lower response latency

\- \[ ] Improved interruption handling

\- \[ ] Better conversation context management

\- \[ ] Improved speech naturalness

\- \[ ] Model-independent provider architecture



## Phase 6: Personality and Intelligence

Status: Planned



\- \[ ] Consistent assistant personality

\- \[ ] Context-aware emotional responses

\- \[ ] Improved expression classification

\- \[ ] Better conversational continuity

\- \[ ] Adaptive response style

\- \[ ] Improved intent detection



## Phase 7: Reminders and Personal Assistance

Status: Planned



\- \[ ] Reminder creation

\- \[ ] Scheduled notifications

\- \[ ] Persistent reminder storage

\- \[ ] Reminder management

\- \[ ] Background task scheduling

\- \[ ] Non-disruptive queued speech notifications



## Phase 8: Wake-Word Activation

Status: Experimental groundwork



\- \[x] Wake-word recording dataset preparation

\- \[x] Positive and negative recording collection

\- \[ ] Custom wake-word model training

\- \[ ] False activation reduction

\- \[ ] Background wake-word detection

\- \[ ] Reliable microphone lifecycle management



Target wake phrase: "Hey AURA"



## Phase 9: Computer and Application Control

Status: Planned



\- \[ ] Application launching

\- \[ ] Application closing

\- \[ ] Browser automation

\- \[ ] Media playback controls

\- \[ ] File and folder operations

\- \[ ] System automation

\- \[ ] Permission-based command execution



## Phase 10: Internet and Information Access

Status: Planned



\- \[ ] Internet search

\- \[ ] Website information retrieval

\- \[ ] Search result summarization

\- \[ ] Source-aware answers

\- \[ ] Optional online service integration



## Phase 11: Computer Vision

Status: Planned



\- \[ ] Screenshot understanding

\- \[ ] Visual question answering

\- \[ ] Object recognition

\- \[ ] Screen-aware assistance

\- \[ ] Optional camera integration



## Phase 12: Automation Engine

Status: Planned



\- \[ ] Multi-step task execution

\- \[ ] Task planning

\- \[ ] Workflow management

\- \[ ] Conditional automation

\- \[ ] Background task execution

\- \[ ] Task history and recovery



## Phase 13: Security and Reliability

Status: Planned



\- \[ ] Permission system for sensitive actions

\- \[ ] Confirmation before destructive operations

\- \[ ] Secure configuration management

\- \[ ] Better error recovery

\- \[ ] Resource monitoring

\- \[ ] Crash recovery

\- \[ ] Reliable startup and shutdown



## Phase 14: User Interface Improvements

Status: Planned



\- \[ ] Advanced desktop pet interactions

\- \[ ] Settings interface

\- \[ ] Memory management interface

\- \[ ] Conversation history

\- \[ ] Customizable appearance

\- \[ ] Improved animations

\- \[ ] Notification system



## Phase 15: Distribution

Status: Planned



\- \[ ] Windows startup integration

\- \[ ] Installation package

\- \[ ] Dependency management

\- \[ ] Model setup assistance

\- \[ ] First-run configuration

\- \[ ] Documentation and troubleshooting guide

\- \[ ] Release builds



\---



## Long-Term Vision



The long-term objective is to make AURA a personal desktop assistant capable of understanding voice commands, maintaining useful context, controlling permitted applications, automating workflows and interacting naturally through its desktop companion.



The priority is to build reliable capabilities incrementally rather than adding features before their foundations are stable.

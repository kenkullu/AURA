# AURA



### A Local AI Voice Assistant for Windows



AURA is a personal AI assistant designed to run locally on Windows. It combines a language model, speech recognition, text-to-speech, persistent memory, desktop controls and an animated desktop companion.



The goal is to build a capable desktop assistant that prioritizes local processing, user control, modular architecture and extensibility.



\---



## Current Features



### AI and Conversation

\- Integration with locally hosted language models through an OpenAI-compatible API.

\- Text-based conversation mode.

\- Voice-based conversation mode.

\- Conversation reset support.

\- Function/tool calling support.

\- Configurable model endpoint, temperature, context size and timeout.



### Voice System

\- Speech recognition using Faster-Whisper.

\- Piper text-to-speech.

\- English speech recognition configuration.

\- Push-to-talk recording.

\- Speech interruption.

\- Voice activity detection.

\- Configurable microphone and audio settings.



### Keyboard Controls



| Key | Action |

|---|---|

| F8 (hold) | Start recording |

| F8 (release) | Stop recording and process speech |

| F9 | Interrupt current speech |

| ESC | Exit voice mode |



### Desktop Companion

\- Animated desktop pet built with PySide6.

\- Multiple expressions and visual states.

\- Listening, thinking, speaking and standby states.

\- Walking animation.

\- Meme playback support.

\- Expression selection using a 500-phrase library.



### Memory

\- Persistent local memory using SQLite.

\- Memory service and database modules.

\- Explicit memory-saving functionality.



### Tools

The assistant includes a tool-calling framework with capabilities such as:

\- Current system time.

\- System information.

\- Mathematical calculations.

\- Persistent memory operations.



### Assistant Controls

\- Wake, standby and shutdown command routing.

\- Centralized assistant state management.

\- Event-based communication between components.



\---



## Architecture



```text

&#x20;                   USER

&#x20;                    |

&#x20;         +----------+----------+

&#x20;         |                     |

&#x20;      TEXT MODE             VOICE MODE

&#x20;         |                     |

&#x20;         |               Microphone

&#x20;         |                     |

&#x20;         |                Faster-Whisper

&#x20;         |                     |

&#x20;         +----------+----------+

&#x20;                    |

&#x20;               LLM PROVIDER

&#x20;                    |

&#x20;            Local LLM Server

&#x20;                    |

&#x20;             Tool Handling

&#x20;                    |

&#x20;         +----------+----------+

&#x20;         |          |          |

&#x20;       Memory     Tools     Response

&#x20;         |                     |

&#x20;       SQLite                 Piper

&#x20;                               |

&#x20;                            Speakers

&#x20;                               |

&#x20;                        Desktop Companion

```



\---



## Project Structure



```text

AURA/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ assets/

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ avatar/

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ memes/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ audio/

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ push\_to\_talk.py

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ recorder.py

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ stt.py

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ tts.py

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ voice\_controller.py

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ characters/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ core/

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ config.py

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ events.py

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ expression\_phrases.py

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ logger.py

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ router.py

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ state.py

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ data/

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ wakeword/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ memory/

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ database.py

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ service.py

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ monitoring/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ providers/

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ llm.py

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ tool\_handler.py

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ tests/

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ tools/

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ registry.py

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ ui/

Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ meme\_player.py

Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ pet.py

Ã¢â€â€š

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ config.yaml

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ requirements.txt

Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ main.py

Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ README.md

```



\---



## Requirements



AURA is currently developed for Windows.



Recommended development environment:



\- Windows 10 or Windows 11

\- Python 3.11

\- 16 GB RAM recommended

\- NVIDIA GPU recommended for local LLM workloads

\- Microphone and speakers

\- A locally hosted model with an OpenAI-compatible API



The language model has its own hardware requirements, depending on its size and quantization.



\---



## Installation



### 1. Clone the repository



```powershell

git clone https://github.com/kenkullu/AURA.git

cd AURA

```



### 2. Create a virtual environment



```powershell

python -m venv .venv

```



### 3. Activate it



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



### 4. Install dependencies



```powershell

python -m pip install --upgrade pip

pip install -r requirements.txt

```



### 5. Configure AURA



Create your local `config.yaml` using the provided configuration example.



Configure:

\- LLM provider and API endpoint.

\- Model name.

\- Audio input and output devices.

\- Speech recognition settings.

\- TTS voice model.

\- Assistant preferences.



Make sure the configured LLM server is running before starting a conversation.



### 6. Start AURA



```powershell

python main.py

```



Choose the desired mode from the terminal menu.



\---



## Configuration



AURA uses YAML configuration validated through Pydantic.



Important settings include:



| Setting | Purpose |

|---|---|

| `llm.base\_url` | Local LLM API endpoint |

| `llm.model` | Model identifier |

| `llm.temperature` | Response randomness |

| `audio.stt.model` | Speech recognition model |

| `audio.stt.language` | Recognition language |

| `audio.push\_to\_talk\_key` | Recording shortcut |

| `assistant.wake\_word\_enabled` | Wake-word activation setting |

| `memory.enabled` | Persistent memory switch |

| `memory.database\_path` | SQLite database location |



Never commit personal machine paths, API keys, private recordings or local database files.



\---



## Running Tests



Run the automated test suite:



```powershell

python -m pytest -q

```



The current development checkpoint has \*\*152 passing tests\*\*.



Tests cover areas including:

\- Configuration.

\- Event handling.

\- LLM integration.

\- Tool handling.

\- Memory.

\- State management.

\- Speech recognition.

\- Command routing.

\- Voice controller behavior.



\---



## Development Philosophy



AURA is being developed around these principles:



1\. Local-first: prioritize locally hosted models and services.

2\. Modular: keep audio, AI, memory, tools and UI independent.

3\. Configurable: avoid hard-coding model and hardware dependencies.

4\. Reliable: test individual components before integrating them.

5\. User-controlled: provide clear controls for recording, interruption and shutdown.

6\. Extensible: make future capabilities possible without rebuilding the entire system.



\---



## Roadmap



Planned improvements include:



\- True sentence-by-sentence LLM streaming.

\- Improved conversational personality.

\- Context-aware expression detection.

\- More advanced persistent memory.

\- Reminders and scheduled tasks.

\- Custom wake-word activation.

\- Browser and application automation.

\- Media playback controls.

\- Internet search integration.

\- Computer vision.

\- Improved security and permission controls.

\- Startup automation and reliability improvements.

\- Packaging and distribution for Windows.



These are development goals, not claims that the features are already implemented.



\---



## Project Status



AURA is an actively developed personal project.



The current implementation includes a working text and voice interface, local LLM integration, speech recognition, speech synthesis, an animated desktop companion, memory components and a tool-calling framework.



The long-term goal is to develop AURA into a capable personal desktop assistant while keeping its architecture modular and its core functionality locally controlled.



\---



## Repository



GitHub: https://github.com/kenkullu/AURA



\*\*Built as an independent project.\*\*

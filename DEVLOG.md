# Dev Log

## 2025-11-14

- **Context**: Preparing Jarvis for always-on listening, richer personality/reward loops, GUI "thoughts" feed, and a coding-capable assistant with durable multi-tier memory.
- **Goals for this session**:
  1. Promote the new 3-tier memory stack (`newest memory.py`) into `jarvis/memory.py`, keeping compatibility helpers like `get_fact`.
  2. Replace `jarvis/core.py` with the upgraded orchestrator (`Newest core.py`) while re-incorporating legacy conveniences (weather/location handling, name lookups, session logs).
  3. Keep config/env wiring aligned so future Codex agents can continue layering audio + GUI features.
- **Changes completed**:
  - Copied `jarvis/newest memory.py` into place as `jarvis/memory.py` and added `get_fact`, `recall_context`, and flexible `MemoryManager.create(...)` args so legacy callers still work.
  - Copied `jarvis/Newest core.py` into `jarvis/core.py`, then merged back the legacy direct handlers (weather/location/name) plus the session log writer.
  - Extended `Config` with `episode_collection`/`docs_collection` env wiring.
  - Added this `DEVLOG.md` so future Codex agents can quickly see project state + remaining roadmap.
- **2025-11-14 (later the same day)**:
  - Added orchestration trace support: every turn now records gap-fill results, memory recall stats, tool calls, and memory saves (`jarvis/core.py`), retrievable via `Orchestrator.get_trace()`.
  - Updated the PySide GUI to show a live "Thinking Trace" panel so you can see what Jarvis considered before replying (`jarvis/gui.py`).
  - Next up: connect continuous audio capture + speaker verification, add reward/personality persistence, and expose file-edit tools so Jarvis can act on coding tasks.

## 2025-11-15
- **Continuous listening scaffolding**:
  - `Config` now exposes `always_listen`, `mic_device`, `loopback_device`, `wake_phrase`, and `require_verified_voice` so we can control audio routing without editing code.
  - `Speech` grew support for configurable input devices, optional loopback capture, wake-phrase gating, and background listener threads (`start_continuous_listener` / `stop_continuous_listener`). The transcriber can now record from mic or loopback sources and feeds callbacks so the CLI/GUI can react in real time.
  - CLI (`jarvis/main.py`) wires the new mode: when `--always_listen` is set, Jarvis continuously ingests mic audio, displays transcripts, filters on the wake phrase, and responds hands-free; loopback audio is captured for context but ignored for command routing for now.
  - GUI instantiates the upgraded `Speech` class (still uses push-to-talk UI, but device + wake configuration is now consistent).
- **Speaker verification, rewards, and coding tools**:
  - Optional speaker verification now lives in `Speech` (voiceprint enrollment via `--enroll_voice`, SpeechBrain embeddings, verified flag passed through callbacks, and wake gating respects the verification result). CLI ignores unapproved voices automatically.
  - Added a `reward_log` table in SQLite plus `MemoryManager.log_reward()` / `reward_snapshot()`. The orchestrator detects short praise/criticism phrases, updates the reward score, acknowledges the feedback, and includes the running score in the system prompt.
  - Code-editing tools (`read_file`, `write_file`, `append_file`) were added to `jarvis/tools.py` and exposed through the LLM tool schema so Jarvis can inspect and edit local files safely.
- **Ambient listening**:
  - Loopback transcripts are now summarized via `Orchestrator.log_ambient_audio()` and saved as episodic memories tagged `ambient`. When this triggers, the CLI prints a dim “Ambient noted …” line so you know Jarvis captured what was playing on your speakers.
- **Ambient-aware prompting**:
  - The orchestrator keeps a rolling buffer of the latest ambient summaries and injects them into the prompt so Jarvis can react to what’s happening in the room without being explicitly asked.
- **GUI controls + insight**:
  - Added start/stop listening buttons and a one-click voice-enrollment action in the PySide6 GUI so you can toggle hands-free mode without relaunching. When the listener is active, mic/loopback transcripts stream into the chat pane, verified voices trigger responses, and ambient snippets update a dedicated label.
  - Reward totals now display in the GUI along with the latest ambient summary, so you can see how Jarvis perceives feedback directly from the desktop app.
- **Reward-aware tone + migration**:
  - The orchestrator now interprets the reward log into concrete tone guidance for the LLM (more proactive when praise accumulates, more cautious/apologetic when feedback is negative). Reward context is injected into the system prompt each turn.
  - Legacy single-collection Chroma data migrates automatically on startup via `migrate_legacy_collection_to_new_layout(...)`, with a marker file so it only runs once.
- **Voice init fallback**:
  - `Speech` now retries Whisper initialization on CPU if the GPU/cuDNN path fails (e.g., missing `cudnn_ops64_9.dll`), preventing the GUI from closing when CUDA libraries aren’t available.
- **Force CPU audio option**:
  - Added `--force_cpu_audio` / `JARVIS_FORCE_CPU_AUDIO` so you can skip GPU entirely; the GUI now respects this flag and Whisper starts in CPU mode without touching CUDA.
- **TTS fallback**:
  - If the Piper command isn’t configured, Speech automatically falls back to pyttsx3 (when installed) so you still hear replies instead of silent responses.
- **Cleaner chat display**:
  - Tool-call JSON and other meta info now stay in the thinking trace; the main chat only shows the final assistant reply.
- **Greeting + brevity tweaks**:
  - Added a fast path for simple greetings so Jarvis answers instantly with a short acknowledgement and no extra suggestions.
  - System prompt now emphasizes concise replies (≤2 sentences) unless you ask for detail, helping keep responses faster and tighter.
- **CPU-friendly defaults**:
  - Default STT model switched to `small.en` and the launcher now forces CPU audio + pyttsx3 TTS so everything runs smoothly on the i5-12400F without GPU dependencies.
- **Faster listening loop**:
  - Reduced the continuous-listening capture window from 4s to 2s and trimmed push-to-talk recordings to 3s, so Jarvis responds more quickly after you say “Jarvis…”.
- **Chroma metadata fix**:
  - Episode tags now serialize as comma-separated strings (`memory.py`), fixing the crash when saving ambient/auto memories.
- **Female TTS voice**:
  - pyttsx3 now auto-selects a female (e.g., Zira/Jenny) voice when available so spoken replies sound more natural per your preference.
- **Still pending**:
  - Feed loopback transcripts + meeting context into episodic memory instead of dropping them.
  - Expose GUI controls for always-listen + voice enrollment, and surface reward stats in the UI.
  - Flesh out the personality/reward interplay (e.g., adjust responses based on score) and add migration helpers for legacy Chroma data.

All subsequent changes will append notes here so fresh agents can resume with full context.

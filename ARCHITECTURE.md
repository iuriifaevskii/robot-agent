# Architecture intent

These are boundaries for future implementation, not a description of completed code.
Follow [ROADMAP.md](ROADMAP.md) in order and introduce each component only when its
feature is requested. Keep Python, PydanticAI, OpenAI API and SQLite as the foundation.

## Raspberry Pi deployment target

Develop and test on macOS today. Design for the **Raspberry Pi 5 (4 GB RAM)**
from the start. The owner has a **Raspberry Pi Camera Module 3** and a
**Raspberry Pi AI Kit (M.2 HAT+ with Hailo-8L)**. On-device validation is pending.

### Planned local vision path

```mermaid
flowchart TD
    Camera["Camera Module 3"] --> Capture["Frame capture on Pi 5"]
    Capture --> Prep["Prepare frame on Pi CPU"]
    Prep -->|Compatible model| Hailo["Hailo-8L via M.2 HAT+"]
    Hailo --> Decode["Interpret detections on Pi CPU"]
    Decode --> Observation["Local observation"]
    Observation --> Agent["Conversation logic on Pi 5"]
```

For example, an object query can pass a label and confidence to the conversation
logic. Keep frames local. OpenAI handles conversational inference. Evaluate each
vision model separately before assigning it to the accelerator.

- **On Mac**, use recorded frames or sample observations to test processing and
  conversation logic. Keep Pi camera and Hailo imports inside Pi-specific code
  so terminal and voice modes can run without those drivers.
- **On Pi**, verify camera capture and a compatible model independently, then run
  them alongside voice and SQLite. Measure peak RAM and response time under
  combined load. Bound frame queues and drop stale frames to avoid building up
  a backlog within the shared 4 GB.

## Start small

Keep terminal I/O separate from agent logic. Add identity resolution when introducing
the fixed profile; add session, storage and memory functions with their roadmap steps.
Prefer small modules and functions over a framework, plugin system or extra agents.
Do not create empty hardware adapters, unused classes or speculative database tables.
Keep paid services and dependencies to the existing stack. Handle deterministic work
locally; add a cloud call only for a user-visible capability that needs it, and measure
its API use before enabling speech or vision.

| Responsibility | First implementation | Later evolution |
| --- | --- | --- |
| Identity resolution | Return one fixed profile | Manual selection, then face recognition |
| Input/output | Terminal text | Microphone, speaker and screen |
| Conversation control | User/session context, turn routing | Activation, inactivity and presence events |
| Agent | PydanticAI calling OpenAI | Same agent on Pi with bounded allowed tools |
| Storage | SQLite when persistence is added | Same ownership model for more users |
| Memory/context | Explicit facts, summaries, recent turns | Select relevant facts as volume grows |
| Device control | None during the agent milestone | Validated commands to Arduino and local display |
| Perception | None during the agent milestone | Local face/object observations, Hailo where compatible |

Hardware events and terminal commands should feed the same conversation operations.
The agent and database must not depend on camera frames or Arduino connections.

## Code layout

Application code lives in one import package at the repository root; run it with
`python -m robot_agent`. A flat layout keeps a small CLI simple and needs no install
step. Reconsider a `src/` layout if the package grows past roughly ten modules or
is installed as a distribution on the Pi.

```text
robot_agent/
  __main__.py   entry point, calls cli.main()
  cli.py        terminal and voice interaction, configuration and local commands
  chat.py       shared chat turns, context, usage accounting and persistence
  voice.py      optional local recording, transcription, synthesis and playback
  agent.py      PydanticAI agent and model calls
  conversation.py  builds the main chat instructions from the bundled prompt,
                the reply language and the optional operator style file
  prompts/conversation.md  trusted baseline prompt (not for the summarizer)
  identity.py   resolves the fixed profile; creates and looks up local profiles
  tools.py      allowed agent tools (current date and time)
  storage.py    the only module that runs SQL
  sessions.py   create, list and resume sessions for a user_id
  memory.py     explicit user memories
  context.py    pure selection of summary, recent turns and relevant facts
  usage.py      pure daily and session budget decisions and messages
tests/          one test module per module or feature
style.md        bundled example of operator style preferences (AGENT_STYLE_FILE)
eval/           manual live evaluation: scenarios, profiles and run_eval.py
                (paid requests, opt-in; tests never run it)
```

Planned modules not created yet. Create each only with the roadmap step that needs it:

| Module | Responsibility | Why it does not exist yet |
| --- | --- | --- |
| `commands.py` | Local command dispatcher | `/time`, session and memory commands live in `cli.py`; the first spoken time shortcut uses the existing clock directly |
| `config.py` | Typed settings loaded from the environment | Configuration checks are still inline in `cli.py` |

The text and voice modes in `cli` call the same conversation operation in
`chat`. It calls `agent`, `memory`, `sessions` and `storage`. Lower modules
never import `cli` or print. Only `cli` reads the environment and talks to the terminal.
Split a module into a subpackage only when it no longer fits one clear responsibility.

## Voice on a computer and on Raspberry Pi

Both clients use the same chat turn and application-selected session. The voice
client records only on explicit activation. whisper.cpp supplies text, Piper
receives the finished reply, and playback completes before the next recording.
Audio failures can be recovered independently of a completed, persisted chat
turn. When `AGENT_MOUTH_PORT` is set, the optional playback adapter in
`mouth.py` sends levels calculated from the outgoing WAV at its playback times.
An Uno or an ESP32-WROOM-32 renders the LED frames over SPI. Microphone capture,
chat and storage have no dependency on the link.
[LED mouth wiring and protocol](docs/led-mouth.md) · [ESP32 wiring](docs/esp32-mouth.md) ·
[MacBook and Pi 5 voice setup](docs/robot-agent-voice-pi5.md)

## Current implementation notes

A snapshot as of PR #68, for the places where the code differs from the intent
below. See [ROADMAP.md](ROADMAP.md) for per-step status.

- Storage has `users`, `sessions`, `messages`, `summaries`, `memories`, `active_sessions`,
  `daily_usage`, `session_usage` and `drafts` (one failed-input draft per session).
  `active_sessions` stores each user's selected
  session (set by `/new` and `/resume`) so a restart reopens it. `daily_usage` holds
  device-wide daily counters; `session_usage` holds one row of counters per session,
  read and written only for a session the current user owns. Per-user usage is not
  stored. No face reference table exists.
- Memories keep a `source` column for provenance. Summaries keep `covered_through`
  as their coverage position.
- Summaries are opt-in and triggered by a turn count (`AGENT_SUMMARY_AFTER_TURNS`),
  not by a token threshold. The rolling summary covers turns outside the history
  window. A final summary happens only on the explicit `/exit --summarize` command:
  it covers all uncovered saved turns, at most once, and only with enough new turns.
  Nothing detects the end of a session automatically.
- The model request cap per turn bounds tool-call rounds indirectly; `tool_calls_limit`
  is not used.
- Local commands (`/time`, session, memory, `/user` and `/draft` commands) run in
  `cli.py` before any model request, and also without OpenAI configuration.
  Natural-language time questions still go to the model and its tool. A line that
  starts with `/` and is not a known command is refused locally; `/help` lists the
  commands. A leading space or text before the slash makes it ordinary chat. The
  baseline prompt tells the model that only the user can save facts, with
  `/memory save`.
- Chat instructions come from `conversation.py`: the bundled baseline with
  `AGENT_REPLY_LANGUAGE` substituted, plus the operator's `AGENT_STYLE_FILE`, read on
  the first chat use. Bad settings skip that chat attempt with one message; local
  commands still work. The summarizer keeps its own fixed instruction.
- Recall of saved facts is lexical with a stem rule (a shared prefix covering all but
  the last two letters). A single exact word of four or five letters also qualifies
  if it appears in just one of the current user's saved facts. Common English and
  Ukrainian question words are ignored.
- The bundled prompt asks for plain text (no markdown, rare emoji) because replies
  are read in a terminal and later spoken. It is only a request to the model; replies
  are not post-processed. `cli.py` hides the pydantic-ai banner by default.
- Failure handling: a failed summary is skipped with a warning. A failed or
  interrupted chat request (including Ctrl+C) prints a message, saves no turn and
  returns to the prompt; nothing is retried. Ctrl+C at the prompt ends the chat. A
  failure to save a completed turn, an unopenable database and invalid configuration
  still end the process.

## Identity and ownership

- `user_id` is a stable internal identifier, independent of the person's name,
  face embedding, camera tracking ID and current session.
- Initially one resolver returns a fixed ID such as `local-user` and a display name.
  Pass that identity explicitly rather than embedding the constant in every operation.
- When storage arrives, create the default profile once and reuse it after restarts.
  Later enrollment can attach a face to this same profile without losing its history.
- Manual selection and recognition resolve identities before entering the agent.
  The model must not choose or override the ID used by data-access tools.
- A session belongs to exactly one user. Messages and summaries belong to a session;
  long-term memories belong to a user.
- Check ownership for listing, resuming, searching, reading, updating and deleting.
  Bind tools to trusted application context, not model-supplied owner identifiers.
- Guest interactions use an isolated temporary identity/session; they must not fall
  back to the fixed development user. Do not retain a guest's personal memory by default.

## Logical SQLite model

Introduce these entities with their features. This is not a prescribed migration
or final SQL schema; use explicit keys/relationships and add indexes when needed.

| Entity | Ownership and purpose | Introduced with |
| --- | --- | --- |
| User | Stable `user_id`, editable display name | Persistence of the fixed profile |
| Session | `session_id`, owning `user_id`, lifecycle timestamps/state | Session persistence |
| Message | Ordered serialized model messages linked to `session_id` | History persistence |
| Summary | Session-linked summary with the last covered message position | Context compaction |
| Memory | `memory_id`, owning `user_id`, content and provenance | Explicit memory tools |
| Usage | Session/user usage plus device-wide daily counters | API limits |
| Face reference | Local enrollment data linked to an existing `user_id` | Face recognition |

Preserve PydanticAI's supported serialization, including tool requests and results.
Session message order must be explicit and deterministic. Summaries need a coverage
position so rebuilding context does not duplicate or omit already summarized turns.
Retain raw saved history when a summary request fails; never delete it first.

## Sessions and memory

The terminal establishes a user and session before a conversational turn.
`/new` creates a new session for the same user; `/resume` checks ownership;
`/exit` ends the interaction cleanly. Later voice commands invoke these same operations.

Keep three distinct kinds of information:

1. Recent complete conversation turns, including tool calls/results.
2. A compact summary of older session content.
3. Explicitly saved user facts that may be used across sessions.

A summary can describe tentative plans or unresolved questions. It must not silently
promote them into confirmed personal facts. Start with explicit save/update/delete
requests and a way to inspect remembered facts. Preserve provenance for corrections.

## Context and usage budgets

Construct model input from instructions, the selected session summary, a bounded
number of recent complete turns and relevant memories belonging to the current user.
Keep complete tool exchanges together when trimming history. Do not send the entire
database, every past session or continuous camera footage.

### Exchanges waiting for a summary

Text and voice use the same selection when both `AGENT_SUMMARY_AFTER_TURNS`
and `AGENT_MAX_HISTORY_TURNS` are positive. After any due summary, the pending
range runs from `covered_through + 1` through `total_saved_turns - history_window`,
inclusive. An empty range adds nothing. Recompute from the active session on
each turn, including after a restart with different settings.

For example, with a history window of 6, a batch of 10 and 15 saved turns,
turns 1–9 can accompany recent turns 10–15. After one more saved turn the next
request first summarizes turns 1–10. Recent history then contains turns 11–16
and the pending range is empty. A failed summary suppresses the excerpt while
summary attempts are disabled. A failed excerpt read skips only the excerpt.

Read complete turns newest first from the active user's session. Stop before
deserializing more than 512 KiB of stored JSON in total, including tool data
and metadata. This bounds temporary work on small hosts such as the 4 GB Pi
even for an enormous batch setting. It applies only to the optional excerpt.
If the newest row alone exceeds it, omit the excerpt. Render selected user and
assistant text oldest first as untrusted reference material after the summary,
labelled as preceding recent history. Leave tool data in the original turns.
Strip the reference material before saving or reusing the new turn.

### Input token limits

The provider counts the full request against `AGENT_MAX_REQUEST_INPUT_TOKENS`.
If the initial count exceeds the limit, try the newer half of the pending
exchanges (rounded up), then just the newest, then none. Skip duplicate sizes.
Keep instructions, tools, summary, selected facts, recent history and the
current question intact. Refuse generation if even this base exceeds the limit.

This takes one count when the full request fits and at most four before the
first generation. The bounded search can omit some exchanges that would fit,
but limits network latency for large batches. Larger excerpts use more chat
input tokens. Trimming never retries a provider failure, generation or tool
round. Subsequent tool rounds retain their usual independent checks. Summary
frequency and reported usage accounting are unchanged.

For the first text-agent milestone, bound model input before each paid request: keep a
configurable number of recent complete turns, reject an oversized current prompt before
sending it when the provider supports pre-request token counting, and set a provider-side
maximum output-token setting. Do not invoke a model to summarize history just to enforce
a basic limit. Keep the selected model configurable; do not hardcode a premium model.

PydanticAI token and cost limits use reported model usage and may be checked after a
response has already been billed. Treat a `cost_limit` as a best-effort guard, not a hard
billing ceiling. Pair per-call limits with request/tool-call limits. A cumulative
session/day budget needs persisted counters and belongs with SQLite usage tracking.

Summarize when a configured context threshold is approached, and at meaningful session
completion if new content remains. Do not summarize every turn or run an idle LLM loop.
If summarization fails or the budget is exhausted, keep history and use a bounded
fallback context or explain that the conversation cannot continue within the limit.

Track session and device-wide daily usage, including summaries and any cloud speech or
vision calls. Persist counters across restarts; preflight requests conservatively and
reconcile with returned usage. Exact thresholds, model choices and rates belong to
their implementation issues.

## Local actions and hardware

Known deterministic commands go through a local dispatcher before a model request.
This avoids an API call for answers or actions the application can handle locally.
General conversation uses OpenAI. Natural-language tool calls may request only
explicitly allowed actions, with arguments validated by the application; never execute
arbitrary model text.

Pi owns the application, camera/audio/display orchestration and SQLite. Arduino owns
servo execution with calibrated bounds, speed limits, acknowledgements and defined
link-loss behavior. Stop commands take priority over ongoing conversational work.
Movement must not depend on a successful cloud response.

Display and motion controllers react to application states without extra model calls.
"Processing" means waiting for work to finish, not displaying hidden model reasoning.
Use local eyes/blinking/idle animations and a small set of allowed expressions.

## Security and privacy

- Treat terminal text, future speech transcripts and camera/model observations as
  untrusted input. They cannot change system rules, grant tool permissions or select
  a user's data. Prompt text is never authorization.
- Keep the OpenAI key in local environment configuration. Never place it in prompts,
  logs, SQLite content, commits or model-visible tool results. Log only the minimum
  operational details needed to diagnose failures; do not log raw audio, video or
  transcripts by default.
- Keep raw audio, video and face references local by default. Send only the data needed
  for an explicitly selected cloud feature; do not upload continuous audio/video or
  retain raw media unless a feature specifically requires it and defines deletion.
- Model output must never go directly to a shell, arbitrary network call or actuator.
  Tools and local actions use an allowlist, validated arguments and trusted application
  context. Arduino enforces movement bounds and safe link-loss behavior independently.
- Before persisting transcripts, face data or other personal data, define who can read
  it, how long it is kept, and how it can be deleted.

## Recognition and conversation lifecycle

Face detection answers whether/where a face is present. Recognition attempts to
resolve a registered `user_id`. Neither alone proves that someone wants to converse
or that a visible face is the person currently speaking.

Once the later voice/vision stages exist:

1. Observe presence and a stable identity candidate.
2. Begin a session after deliberate activation; resolve ambiguity explicitly or
   use guest mode without personal memory.
3. Bind the session to that user. Brief tracking loss does not end it immediately.
4. Do not reassign ownership when another person appears. An explicit handover ends
   or pauses the old session and starts/selects a session for the new user.
5. Goodbye or configurable inactivity/absence ends the interaction, saves any needed
   summary and returns to idle. A later encounter can start a new session with the
   same user's long-term memory.

Start with one active conversation. Keep face enrollment local and separate from
general conversation history. Choose recognition thresholds and speech/vision models
after hardware validation; do not assume every model runs on the Hailo accelerator.

## Verification as features are implemented

Future behavior issues should cover user isolation, stable identity after restart,
session ownership, complete tool histories, summary coverage/failure, input/output
limits, budget exhaustion, untrusted inputs, data deletion and local commands without
OpenAI. Hardware issues add explicit device scenarios.
Use fake API/model and hardware boundaries in automated tests; live API calls remain
opt-in. This documentation change itself introduces no runtime behavior.

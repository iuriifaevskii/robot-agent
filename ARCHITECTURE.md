# Architecture intent

This document distinguishes current entry points from planned robot behavior.
Follow [ROADMAP.md](ROADMAP.md) in order and introduce each component only when its
feature is requested. Keep Python, PydanticAI, OpenAI API and SQLite as the foundation.

## Raspberry Pi deployment target

Develop and test on macOS today. Design for the **Raspberry Pi 5 (4 GB RAM)**
from the start. The owner has a **Raspberry Pi Camera Module 3** and a
**Raspberry Pi AI Kit (M.2 HAT+ with Hailo-8L)**. On-device validation is pending.

### Standalone Mac preview (#138)

The [Mac preview](docs/mac-camera.md) runs YuNet locally in a dedicated OpenCV
process with a 640-pixel maximum edge and a 15 FPS processing limit.
Frames stay in memory. The detector returns rectangles. The tracker assigns
short-lived IDs by overlap and highlights one provisional target after three
consecutive unambiguous frames. A brief miss keeps the track for less than
0.75 seconds without drawing a stale box. If the target expires or competing
matches make its path ambiguous, clear focus. Wait for a reset or an empty
scene with all tracks expired before acquiring again.

Two people can occupy the same position. A track ID proves neither identity
nor who is speaking. The preview runs independently of text and voice, even
when both processes are open. It never starts the microphone, selects a user,
stores images or templates, opens a chat database or contacts OpenAI.

### Local face diagnostics (#139 and #109)

The separate [local face tool](docs/local-faces.md) uses the agent database
for profiles and versioned references only. A trusted operator selects the
target ID before enrollment. Explicit consent and a single stable face are
required. The unmirrored YuNet landmarks drive SFace alignment. Compare
five normalized samples and reject conflicting matches. The preview alone
never performs identity matching.

SQLite stores the encrypted centroid. AES-GCM binds each reference to the
owner and pipeline. The key stays in the local account outside the database.
Enrollment checks the reference snapshot under a write lock. Removal checks
the exact link confirmed by the operator. The diagnostic CLI never opens a
session, loads a memory or sends a provider request. Device calibration is
outstanding. The [registered voice trial](docs/registered-voice.md) reuses
these references after a deliberate wake.

### Camera capture and local vision on Pi

The robot opens a camera after wake. With `AGENT_CAMERA_BACKEND=auto`, the
device tree identifies a Raspberry Pi and selects `rpicam-vid` for Camera
Module 3. Mac and ordinary Linux use OpenCV. Select `opencv` explicitly
for a USB camera on Pi, or `rpicam` to require the native camera path.
`AGENT_CAMERA_INDEX` is the nonnegative camera number for that backend.

```mermaid
flowchart TD
    Wake["Local wake"] --> Backend{"Camera backend"}
    Backend -->|rpicam| Module["Camera Module 3 via rpicam-vid"]
    Backend -->|opencv| USB["OpenCV capture"]
    Module --> Worker["Face worker"]
    USB --> Worker
    Worker --> Face["YuNet and SFace on CPU"]
    Face --> Access{"Verified owner?"}
    Access -->|Yes| Agent["Open owner's conversation"]
    Access -->|No| Prompt["Profile setup or refusal"]
```

For Camera Module 3, request unmirrored 640 × 480 YUV420 frames at 10 FPS
from `rpicam-vid` without a preview. Read its pipe continuously and retain
only the latest frame in memory. A new request waits for fresh data. The
Pi service uses headless OpenCV for local face processing on either camera
route. After verification, optional object checks and [neck tracking](#two-axis-neck-168)
reuse the same stream and frame timestamps. Keep frames local. The chat
model can receive a tentative object category for a requested discussion
or related follow-up. Hailo-8L acceleration needs separate integration and
validation with compatible models.

- **On Mac**, exercise the camera locally and use synthetic observations for
  repeatable tests. Keep Pi camera and Hailo imports inside Pi-specific code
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
Keep deterministic actions, identity checks and playback on the device.
Chat and optional speech recognition have independent provider settings,
permissions and usage limits. A chat credential alone never enables audio uploads.

| Responsibility | First implementation | Later evolution |
| --- | --- | --- |
| Identity resolution | Return one fixed profile | Manual selection, then face recognition |
| Input/output | Terminal text | Microphone, speaker and two round eye displays |
| Conversation control | User/session context, turn routing | Activation, inactivity and presence events |
| Agent | PydanticAI calling OpenAI | Same agent on Pi with bounded allowed tools |
| Storage | SQLite when persistence is added | Same ownership model for more users |
| Memory/context | Explicit facts, summaries, recent turns | Select relevant facts as volume grows |
| Device control | None during the agent milestone | Bounded servo commands and independent mouth and eye controllers |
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
  voice_loop.py shared voice interaction, wake and confirmation prompts
  speech_session.py  per-encounter notice or opt-in, STT routing and cancellation
  cloud_stt.py  bounded WAV upload, provider selection and daily audio budget
  registered.py hands-free activation and verified conversation lifetime
  face_watch.py camera worker and freshness checks for one encounter
  pi_camera.py  headless rpicam-vid capture for Camera Module 3
  neck.py       verified face tracking, eye direction and acknowledged neck commands
  objects_runtime.py  one cancellable visual question and lazy ONNX sessions
  yolo.py       letterbox, COCO labels, box suppression and pose decoding
  objects.py    decision rules for presented items and hand motion
  onboarding.py profile notice, name validation and enrollment checks
  greeting.py   per-user greetings and a trusted terminal name preference
  voice_tools.py  spoken shortcuts and PydanticAI output tool definitions
  commands.py   application-owned choices, confirmation and action handlers
  camera.py     standalone Mac camera, local face detection and debug preview
  tracking.py   geometric association and temporary visual focus
  face_cli.py   local operator actions, separate from chat and voice
  face_capture.py  one-person capture with cancellation
  faces.py      YuNet alignment, SFace features and match decisions
  face_store.py local template encryption and owner binding
  audio_routing.py  select and validate hands-free input and output
  pipewire.py   check the Pi echo cancellation graph
  detection.py  local Silero VAD, segmentation and playback echo reference
  speaker_cli.py  optional operator enrollment and removal
  speaker_enrollment.py  local voice enrollment, prompted samples and challenge
  speaker.py    local speaker segmentation and one-to-one verification
  speaker_store.py  encrypted, versioned per-owner voice references
  spoken.py     fixed spoken phrases and parsing of short spoken answers
  background.py one blocking provider call off the main thread (summaries)
  duplex.py     hands-free listening windows and playback
  interrupt.py  cancellation of in-flight model work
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
| `config.py` | Typed settings loaded from the environment | Configuration checks are still inline in `cli.py` |

The text and voice modes in `cli` call the same conversation operation in
`chat`. It calls `agent`, `memory`, `sessions` and `storage`. Lower modules
never import `cli` or print. The preview handles its own arguments. The face
CLI shares `AGENT_DB_PATH` and can override it with `--db` for isolated trials.
Split a module into a subpackage only when it no longer fits one clear responsibility.

## Voice on a computer and on Raspberry Pi

Set `AGENT_MODE=robot` once in `.env` to start registered hands-free voice
with `.venv/bin/python -m robot_agent`. Optional `--registered` and `--voice` take
precedence over the setting. With no mode configured, an interactive launch
opens text chat and the Pi launcher uses hands-free voice. Python reads
`.env` in both cases. The service rejects text mode. Robot mode requires
`AGENT_FACE_RECOGNITION=1` and checks the face dependencies and pinned
weights before listening. A missing prerequisite stops startup. Setting
`AGENT_SPEAKER_VERIFICATION=0` blocks profiles with an enrolled voice.

Robot mode defaults to `AGENT_VOICE_CONFIRMATIONS=0` for a private device
with informed participants. It announces data use and acts on clear requests.
Recognition errors and nearby voices can cause uploads or changes without
another check. Set `AGENT_VOICE_CONFIRMATIONS=1` for explicit spoken
permission, setup confirmations and approval prompts. This setting leaves
terminal and development voice behavior unchanged.

On Pi 5, set `AGENT_MODE=robot` before `./scripts/pi.sh setup`. The
[installer](docs/robot-agent-voice-pi5.md#pi-5-automatic-start) adds the
headless face stack, models and video access in robot mode. It installs
the camera tools for `auto` or `rpicam` when needed. The Pi installer and
Linux ARM64 CI share `scripts/pi-voice.sh` for whisper.cpp and the speech
models. Speaker verification and object detection require separate models.

The installer enables a lingering systemd user service. Both the service
and `./scripts/pi.sh run` read the same `.env` from the checkout. Stop the
service before a foreground run. The service waits for default PipeWire input
and output, runs the same voice CLI in hands-free mode from the checkout and
retries failures after 15 seconds. A requested exit ends that process until
the next boot or manual start. Model installation happens only during setup.
The hands-free player retries an unavailable serial mouth before a later reply.

Both clients use the same chat turn and application-selected session.
Enter mode records on request and automatically listens for a choice after a
confirmation prompt. In hands-free mode the microphone stays open. Both modes
default to whisper.cpp and Piper. Robot mode supports a
[cloud provider as the primary recognizer](#optional-cloud-recognition).
Audio failures can be recovered independently of a completed, persisted chat
turn. When `AGENT_MOUTH_PORT` is set, the optional playback adapter in
`mouth.py` sends levels calculated from the outgoing WAV at its playback times.
An Uno or an ESP32-WROOM-32 renders the LED frames over SPI. Microphone capture,
chat and storage have no dependency on the link.
[LED mouth wiring and protocol](docs/led-mouth.md) · [ESP32 wiring](docs/esp32-mouth.md) ·
[MacBook and Pi 5 voice setup](docs/robot-agent-voice-pi5.md)

### Hands-free mode

Enable with `AGENT_HANDS_FREE=1` in `--voice`. Robot mode is
always hands-free and checks [identity after wake](#recognition-and-conversation-lifecycle)
before giving a personal cue or dispatching a request.
Silero runs locally on 32 ms frames of 16 kHz
mono audio. It segments speech without recognizing words. A bounded pre-roll
keeps the start of the request. Whisper transcribes standby clips locally.
The application matches a leading alias from `AGENT_WAKE_WORDS` and discards
unrelated standby transcripts. Temporary audio and STT files are cleaned up.

| Event | Response |
| --- | --- |
| Wake phrase alone | Give a local cue, then listen for a bounded time. |
| Wake phrase followed by speech | Strip the leading address and dispatch the remainder once. Skip the cue. |
| Active conversation | Use local speech activity detection and bounded capture. The prefix is optional. Reuse the selected session. |
| Processing | Finish recognition, model work, local tools and synthesis once. Audio heard while busy cannot replace the request. |
| Speaking | Finish the prompt, reply or replay. Discard overlapping speech, including «Стоп». Wait 350 ms for the room echo to fade before listening. |
| Waiting | After 4 seconds without a reply say one local cue. Keep the same request active. |
| Sound without words | Keep listening. It neither starts a turn nor ends the conversation. |
| Goodbye or inactivity | Cancel pending work, clear replay, say once that the robot must be called again and return to wake-only standby. In manual mode return to the prompt. |
| Explicit program exit | Close capture and playback, stop the mouth and quit. Restart is required to hear a wake word again. |

Wake is a local event before tool selection. It cannot authenticate a speaker,
create a new chat session or authorize an operation. Silence or failed capture
must never start a model retry loop. Release a failed device and offer manual
recovery by restarting in Enter mode.

The microphone stream stays open for both hands-free modes. Only
`Capture.next_clip()` can accept an utterance. Each call owns a fresh
segmenter, pre-roll and one result. A timeout, context change or return
closes that window. A late result cannot enter another window. Between
windows the input worker uses local activity detection to tell whether
speech is already in progress. It builds no clip. If speech continues into
listening, wait for silence before accepting a new utterance.

The main loop owns the agent, SQLite, approvals, serial writes and replay.
Loss of verified access still cancels provider work, terminates unfinished
synthesis and silences playback. The output callback checks only in-memory
state. On exit or abort the mouth stops. A completed exchange stays in
history if output fails. Ctrl+C releases the devices. Provider cancellation
does not guarantee a refund.

Timestamp input at the first sample of each frame using the audio clock. A
frame crossing the end of a question cannot approve it. If a clip fills the
15-second buffer before a pause, discard it and drain input until silence.
This prevents a truncated instruction or its tail becoming a separate action.
An awake robot asks for a shorter request. Three failed transcriptions in a row
end the program.

Silero scores each 32 ms frame once. Standby and conversation use the
same minimum speech duration, 256 ms by default and 320 ms in the example.
The first fresh reply to a choice, face setup or voice consent prompt
can qualify after three frames (96 ms). Normal sensitivity resumes after
the clip, timeout or discard. Local Whisper output containing only the
supplied recognition hint is treated as empty.

### Speakerphone audio

One hands-free route carries every prompt, reply, notice and replay.
`AGENT_AUDIO_AEC` selects where echo cancellation happens before Silero.

| Mode | Capture and playback | Echo processing |
| --- | --- | --- |
| `local` (default) | Default devices or named PortAudio endpoints | Align the direct signal, adapt to early room reflections and subtract up to two further delayed copies. |
| `device` | Named input and output of an echo-cancelling device | The speakerphone processes the signal. |
| `pipewire` | Paired virtual source and sink on Pi | PipeWire WebRTC AEC uses the sink as playback reference and delivers cleaned input through its source. |

The local filter retains up to 18 output windows (450 ms) and runs on the
input worker. It keeps quiet residual speech and rejects a predicted
reflection if subtracting it would increase the remaining signal energy.
External routes bypass the software reference subtraction. The robot still
uses one microphone stream, one Silero session and the same turn-taking and
consent rules. An unavailable selected endpoint is a setup error. PipeWire
uses process-local Pulse device names. See [Pi audio](docs/pi-audio-connections.md)
for the paired nodes and a reversible setup. On exit, `AudioStats` reports
completed capture windows and dropped input frames.

### Optional cloud recognition

`AGENT_STT_PROVIDER=local` selects Whisper. In robot mode, `openai` or
`elevenlabs` selects a primary recognizer for eligible clips. The robot names
the service, warns about possible retention and explains how to stop uploads
once per encounter. By default the notice requires no reply. Strict mode
requires a fresh local opt-in. For a clearly unknown person, give the notice before
face setup so the name can use the selected service. For a known user,
verify identity first. Stop uploads on loss of identity, goodbye or
«Тільки локально». The local wake phrase «Робот, тільки локально» skips
uploads for that encounter. A new wake starts a new encounter.

```mermaid
flowchart TD
    Clip["Completed microphone clip"] --> Route{"Cloud active for this step?"}
    Route -->|No| Local["Local Whisper"]
    Route -->|Yes| Check{"Identity and clip still valid?"}
    Check -->|No| Drop["Discard"]
    Check -->|Yes| Budget{"Provider available and budget reserved?"}
    Budget -->|No| Offline["Whisper fallback"]
    Budget -->|Yes| Upload["One HTTPS WAV request"]
    Upload -->|Failure or timeout| Offline
    Upload -->|Transcript| Current{"Still current?"}
    Offline --> Current
    Local --> Current
    Current -->|No| Drop
    Current -->|Yes| Handle["Apply the current prompt or command rules"]
```

Route by the current dialogue step and audio timing **before** transcription.
A successful cloud turn never runs Whisper. Silence, discarded audio and lost
identity cannot trigger a second attempt. For unclear consent, request a
fresh answer when that step permits it. Local code validates replies and
authorizes any change.

Whisper is the only local speech recognizer in both hands-free modes.
It handles standby, wake, strict cloud permission, voice enrollment,
spoken codes and protected approvals on the device, regardless of the
conversation provider.
A command on a fresh turn, even «Стоп» or «Тільки локально»,
can reach the provider before the application recognizes it. The service
receives one utterance without profile metadata, memory, camera frames or
biometric references.

One bounded worker uses a separate SQLite connection to reserve 16 kHz
samples in `stt_usage` before upload. The device limit covers both providers
and all profiles by local calendar date. Count attempted audio conservatively
even after timeout. The main loop checks audio health and face validity
while waiting. A late worker blocks further uploads until it finishes and its
result is ignored. There is no provider cascade. Piper and the selected audio
route serve every reply. [Configuration and comparison](docs/registered-voice.md#optional-cloud-recognition)

## Current implementation notes

See [ROADMAP.md](ROADMAP.md) for the feature sequence and pending device checks.

- Storage has `users`, `sessions`, `messages`, `summaries`, `memories`, `active_sessions`,
  `daily_usage`, `session_usage` and `drafts` (one failed-input draft per session).
  `active_sessions` stores each user's selected
  session (set by `/new` and `/resume`) so a restart reopens it. `daily_usage` holds
  device-wide daily counters; `session_usage` holds one row of counters per session,
  read and written only for a session the current user owns. Per-user usage is not
  stored. The face CLI and registered voice share `face_references` for
  encrypted templates. `speaker_references` optionally links one encrypted
  voice template to each face. `voice_encounters` holds each user's last
  verified wake time and optional greeting name. Cloud STT adds daily
  attempted sample and request counts per provider in `stt_usage`.
- Memories keep a `source` column for provenance. Summaries keep `covered_through`
  as their coverage position.
- A positive `AGENT_SUMMARY_AFTER_TURNS` enables rolling summaries in all
  modes. The threshold counts saved exchanges outside the recent window.
  An explicit final summary and optional voice standby summary also consider
  recent turns. Each can cover one batch if enough turns are still uncovered.
- The model request cap per turn bounds tool-call rounds indirectly; `tool_calls_limit`
  is not used.
- Local commands (`/time`, session, memory, `/user` and `/draft` commands) run in
  `cli.py` before any model request, and also without OpenAI configuration.
  Natural-language time questions still go to the model and its tool. A line that
  starts with `/` and is not a known command is refused locally; `/help` lists the
  commands. A leading space or text before the slash makes it ordinary chat. The
  text prompt explains `/memory save`. Spoken requests can propose a save.
- Chat instructions come from `conversation.py`: the bundled baseline with
  `AGENT_REPLY_LANGUAGE` substituted, plus the operator's `AGENT_STYLE_FILE`, read on
  the first chat use. Bad settings skip that chat attempt with one message; local
  commands still work. The summarizer keeps its own fixed instruction.
- Recall of saved facts is lexical with a stem rule (a shared prefix covering all but
  the last two letters, or a short noun such as «чай» and «чаю»). A single exact word of three to five letters also qualifies
  if it appears in just one of the current user's saved facts. Common English and
  Ukrainian question words are ignored.
- The bundled prompt asks for plain text (no markdown, rare emoji) because replies
  are read in a terminal and later spoken. It is only a request to the model; replies
  are not post-processed. `cli.py` hides the pydantic-ai banner by default.
- Failure handling: a failed background summary is logged and tried again after
  1, 3, 7, then at most 15 further turns. The third failure in a row is reported
  once. Voice speaks a failed request, whether a draft was saved and the next
  step. In the terminal,
  a failed or interrupted request (including Ctrl+C) prints a message, saves no turn and
  returns to the prompt; nothing is retried. Ctrl+C at the prompt ends the chat. A
  failure to save a completed turn (in the terminal), an unopenable database and invalid configuration
  still end the process.

## Identity and ownership

- `user_id` is a stable internal identifier, independent of the person's name,
  face embedding, camera tracking ID and current session.
- Text and ordinary voice start with the development profile
  `local-user`. In robot mode, a verified face or completed new
  enrollment is required to open a chat. A profile with an optional voice
  reference also requires a matching utterance. Using `local-user` here
  requires an explicit link from the trusted face CLI. There is no fallback.
- Manual selection and recognition resolve identities before entering the agent.
  The model must not choose or override the ID used by data-access tools.
- A session belongs to exactly one user. Messages and summaries belong to a session;
  long-term memories belong to a user.
- Check ownership for listing, resuming, searching, reading, updating and deleting.
  Bind tools to trusted application context, not model-supplied owner identifiers.
- Only a registered owner can start a robot conversation. Unverified visitors
  can use the local setup dialogue or stop the robot. They get no chat session.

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
| Face reference | Removable, versioned local template linked to a stable `user_id` | Explicit enrollment (#109) |
| Voice encounter | Latest verified wake time and optional greeting name per `user_id` | Registered greetings (#142) |
| Speaker reference | Encrypted template and pipeline version for one linked face | Spoken enrollment (#159), operator enrollment and removal (#143) |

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
turns 1–9 can accompany recent turns 10–15. Once turn 16 is saved, turns 1–10
are summarized in the background. Until that summary is stored they stay
eligible for the bounded pending excerpt. A failed excerpt read
skips only the excerpt.

### Background summaries

After a saved turn, at most one worker summarizes the oldest eligible
exchanges. With a 12-turn window and a threshold of 5, turn 17 starts a
summary of turns 1–5. Once the main thread stores it, the next prompt uses
that summary plus turns 6–17. A slow worker never holds up the current reply.
The main thread owns SQLite. It compares `covered_through` and saves in one
statement, so another process advancing the same session wins over a late result.

In robot mode the worker polls the verified face and owner in memory. The
main thread checks the enrolled references and verifies access again at
commit. Loss of verification, a switch to another session or encounter
teardown revokes the job. Cancellation cannot retract data already sent.
The next verified conversation resumes from stored coverage. Reported usage
is charged once to the original session and daily counters when collected,
even for discarded output. An in-flight request can exceed a budget, and
calls interrupted before usage arrives can still be billed.

`AGENT_SUMMARY_ON_STANDBY=1` lets voice and robot modes finish a batch on
goodbye or idle after new dialogue. The example enables this. Omitting the
setting disables it. The eight-second window includes waiting for a rolling
job, then checking coverage, the threshold, failure backoff and budgets again.
There is no periodic work in standby. A plain exit starts no final request.
`/exit --summarize` and «Підсумуй і вийди» wait up to 30 seconds for a
rolling job and can request one additional batch before quitting. Text and
ordinary voice can abandon an unfinished rolling job at process exit.

One batch includes up to 24,000 transcript characters and less for small
input budgets. The first oversized exchange keeps its beginning and end.
Later exchanges wait for another batch. Summaries use up to 2,048 output
tokens. Their character target is half the configured input token count,
clamped to 500–4,000. A smaller input limit after restart shortens the prior
summary for chat and refresh without altering the stored original on failure.

The five lines use `[Topic]`, `[Decisions]`, `[Details]`, `[Corrections]`
and `[Open]`. Values follow the conversation language. An unchanged section
can use `=` to copy its previous value. A dash marks an empty section. Short
sections leave more space for long ones. Legacy prose remains readable.
A malformed tagged update or a provider length stop preserves old coverage.
A summary is untrusted session context. Only explicit memory operations
change saved personal facts.

### Pending context limits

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
If the request still exceeds the cap, try the same sequence with recent
history. Keep whole turns with their tool calls and results. This costs one
count for a normal request and up to seven before the first generation.
Counts add latency and the bounded search can skip exchanges that would fit.
The original window stays available for future requests. If instructions,
tools, summary, selected facts and the question still exceed the limit,
refuse generation. Never repeat a generation, provider error or tool round
to shrink the request.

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

Known deterministic commands go through a local dispatcher before a chat request.
This avoids a chat call. Transcribing the request can still incur a speech charge.
General conversation uses OpenAI. Natural-language tool calls may request only
explicitly allowed actions, with arguments validated by the application; never execute
arbitrary model text.

Pi owns the application, camera, audio, displays, SQLite and target selection.
A dedicated ESP32 controls both neck servos through a PCA9685. Movement
does not depend on a successful chat response.

Display and motion controllers react to application states without extra model calls.
"Processing" means waiting for work to finish, not displaying hidden model reasoning.

### Two-axis neck (#168)

[Wiring, calibration, protocol and tests](docs/esp32-neck.md) cover the
third ESP32. A blank `AGENT_NECK_PORT` disables the link. The Pi example
reserves UART4 for the neck. Use a head-mounted unmirrored camera.

The single Camera Module 3 moves with the head. One verified encounter
owns both the direction of the pupils and any automatic motor corrections.
The eye and neck ports can be enabled independently.

```mermaid
flowchart TD
    camera["Head-mounted camera"] --> watch["FaceWatch"]
    watch -->|"Fresh verified face"| track["Per-axis thresholds and timing"]
    track -->|"Bounded corrections"| neck["ESP32 neck"]
    local["Local direction, center, stop, follow"] --> neck
    neck -->|"I²C and OE"| driver["PCA9685"]
    driver -->|"CH0 pan and CH1 tilt"| motors["Two positional MG995 servos"]
    watch -->|"Face offset"| gaze["Pupil direction"]
    watch -->|"Three requested frames"| objects["Local YOLO observation"]
    objects -->|"Fresh item offset"| gaze
    gaze -->|"UART"| eyes["ESP32 with two GC9A01 displays"]
```

- #179 uses only the latest verified face box from `FaceWatch`. A new
  frame can cause at most one correction. Start after at least 200 ms
  beyond 15% of frame width or 12% of height from center in one direction.
  Each axis settles independently within 7% horizontally or 6% vertically.
  A reversal requires fresh confirmation. Repeated frames cannot advance
  the timer. Stale or ambiguous evidence, microphone failure and teardown
  cancel pending movement. Hold position without scanning or automatically
  centering after identity loss. Revalidation stays under the existing
  access policy.
- Local steps and explicit centering override face tracking for three
  seconds. A stop recognized while listening latches until explicit follow
  or a new verified encounter. Manual moves remain available. The chat
  model, eye display and mouth cannot issue motor commands.
- Freeze corrections during the object burst. Discard pre-burst tracking
  state. Only new face samples can restart automatic head movement.
  A fresh, unambiguous presented or held item can direct the pupils for
  the remainder of its 750 ms capture lifetime. Never poll YOLO to extend
  a look or use a remembered label as a position.
- #181 uses separate logic and servo supplies with a common ground.
  Ordinary motion stays locked until calibration. The ESP32 limits per-axis travel,
  speed and acceleration, with immediate hold on stop or 450 ms of UART
  silence. ACK confirms acceptance only. Missing or mismatched ACK disables
  host motion until restart. The controller checks the PCA9685 even while
  holding. An I²C fault disables PWM until reset. Support the head against
  loss of torque and provide a physical servo supply cutoff.
- #189 uses one firmware on USB and GPIO UART. The first accepted host
  owns the port. A watchdog hold cannot transfer control. The manual
  bench blocks ordinary commands and releases control on a clean exit.
  Only explicit bench setup can exercise an uncalibrated neck within
  temporary limits. The ESP32 records commanded positions and persists
  a validated pair on `save`. Loading or changing profiles disables PWM.
  [Commissioning and handover](docs/esp32-neck.md#перевірка-без-камери-й-мікрофона)
  require physical support and a separate servo power switch.

### Two GC9A01 eyes

One dedicated ESP32-WROOM-32 drives both 240×240 displays over a shared SPI
bus with separate chip selects and a shared reset. It draws each pair from
one animation clock using a scanline buffer. No frame data, transcripts or
identity information leave the host for the eyes.

The [two-controller guide](docs/esp32-eyes.md) covers Mac USB and Pi 5
GPIO UART. The mouth keeps its own controller, firmware and volume protocol.
On the Pi the mouth uses UART0 and the eyes use UART2. Both ports are
optional. The host never opens a display port for text chat.

Voice and registered mode share the same eye feedback. Capture, recognition,
waiting for a reply and audio playback drive the state directly. The two
controllers share the playback clock for PortAudio output. The eyes stay
in the speaking state throughout playback. Once the speaker drains, the
mouth stops. The listening cue follows the echo guard when another reply
is expected. SoX signals playback at the player boundary.

In robot mode (#180) the pupils respond before the neck and ease back
as the face approaches center. Only normalized direction travels on the
eye UART. The independent `eyes.py` worker combines expression heartbeats
with signed `G±dd±dd` offsets. Stop, lost access and exit release the gaze.
The ESP32 expires the offset after 500 ms without refresh and preserves
expression and blink timing. The host retries an unavailable display port.
A lost host link returns the eyes to idle after two seconds.
The agent does not infer emotion from reply text. Hardware validation is pending.

### Voice tool policy

Both [stage 4 voice modes](ROADMAP.md#hands-free-conversation-and-voice-tools)
use the same handlers. The clock remains a function tool. Other spoken actions
use PydanticAI output tools so the model can return a single typed command
instead of reply text. Tool functions construct data only. The application
decides whether to execute it after the original model run ends.

1. After transcription, route a clear supported phrase locally. For other
   requests the voice agent can select a typed PydanticAI tool during its budgeted
   turn. Do not add a separate model call to classify every utterance.
   Ordinary conversation needs no tool. Keep the summarizer tool-free.
2. A typed CLI command, a local phrase and an agent-selected call share the
   same underlying operation. Keep CLI parsing and presentation separate.
   Offer only enabled tools. Check current intent, mode, arguments, ownership
   and confirmation policy in application code. Reject invented actions,
   quoted or negated instructions and spoken slash syntax. Clarify ambiguity.
3. Use trusted context for user and session IDs. Resolve “the second one”
   against a short, current list of permitted choices. Keep private lists and
   draft text local. Never treat their content as instructions. A choice can
   resolve a target only within the user's current request.
4. Dispatch at most one action per utterance. Deduplicate repeated calls and
   never retry a side effect after a failed response. Use the handler result
   for feedback. Preserve complete model tool exchanges and usage accounting.
   Local shortcuts add no synthetic chat turns. Finish any model tool exchange
   in its original session before switching context. A control action such as
   exit must not wait for another model response.

The last column describes ordinary `--voice` and strict robot mode
(`AGENT_VOICE_CONFIRMATIONS=1`). Profile tools require explicit
`AGENT_VOICE_PROFILES=1` on a trusted device. This gives anyone within earshot
local profile administration rights. Other commands act on the active profile.
Registered voice ignores this flag and disables these development profile tools.
Enrollment and profile linking must follow the local identity checks below.

| CLI equivalent | Tool | Example after activation | Ask first in strict mode? |
| --- | --- | --- | --- |
| `/help` | `show_help` | Що ти вмієш? | No |
| `/time` | `current_local_time` | Котра година? | No |
| `/replay` | `replay_last_reply` | Повтори відповідь | No, only for the current user and session |
| Registered voice | `identify_object` | Що це? / Що в мене в руці? / Дивись, що я купив | Only for ambiguous intent, one check after verification |
| Registered voice | `request_voice_enrollment` | Запам’ятай мій голос | Separate consent, three samples and a fresh spoken code |
| Cancel a pending choice or hold the neck while listening | `stop_speech` | Стоп | No |
| Voice standby | `sleep` | До побачення | No |
| `/exit` | `exit_agent` | Заверши програму | No |
| `/exit --summarize` | `summarize_and_exit` | Підсумуй і вийди | Yes, may use a paid request |
| `/memory list`, `/memory search` | `list_memories`, `search_memories` | Що ти пам’ятаєш про каву? | No, authorized reads only |
| `/memory save` | `propose_memory_save` | Запам’ятай, що я люблю каву | Yes, exact fact |
| `/memory update`, `/memory delete` | `propose_memory_update`, `propose_memory_delete` | Зміни факт два на люблю чай / Забудь про каву | Yes, exact target and change |
| `/sessions` | `list_sessions` | Покажи мої розмови | No |
| `/new`, `/resume` | `new_session`, `resume_session` | Почни нову розмову / Повернись до попередньої | Yes |
| Resend a draft | `retry_draft` (local phrase only) | Спробуй ще раз | No, the draft is the person's own request. Removed after success |
| `/draft show`, `/draft discard` | `show_draft`, `discard_draft` | Прочитай чернетку / Видали чернетку | Show immediately, confirm discard |
| `/user list` | `list_profiles` | Які є профілі? | No, allowed choices only |
| `/user create`, `/user use` | `create_profile`, `switch_profile` | Створи профіль Марія / Перемкни профіль Марія | Yes, after local authorization |

#### Confirmation belongs to the application

In default robot mode, act once on an explicit, unambiguous request after
checking ownership, current arguments and the selected target. This covers
memory changes, starting or resuming sessions, discarding drafts and
summarizing on exit. Speak the outcome and never retry a change automatically.
Clarify an ambiguous selection. A model proposal alone cannot authorize
a destructive action or an object check. Voice enrollment requires an
explicit request and still includes local samples and a challenge.

In strict mode and development voice, a protected tool returns a proposal.
Keep one expiring, single-use request in memory bound to the user, session,
action, target and exact arguments. Speak
the proposed change and ask for approval. Only successful playback opens a
ten-second window for a separate local yes or no (Ukrainian or English).
No Enter, wake phrase or model round is required. A model cannot supply
approval, and a recorded “yes” in history cannot be reused.

On a clear yes, recheck ownership and unchanged target, consume the request
and execute once. Announce success only after the operation succeeds. Cancel
on refusal, uncertainty, timeout, interrupted playback, a different request,
sleep, exit, restart or context change. A correction needs a new read-back.
A yes may name the proposed action («так, збережи») but no other action. Say why
nothing changed after any other answer. After a storage failure offer another
attempt, at most three in total, each with its own approval.
Keep pending state and confirmation replies out of chat, summaries, drafts
and replay. A clear replacement question in hands-free mode gets its own turn.
If read-back is cut short, consume a standalone decision or choice locally,
even when the last chat answer ended in a question. Keep the earlier reply
available for explicit replay. Ignore numbers embedded in a denial
or correction. For model-selected voice actions, persist a neutral request
with paired call names, IDs and proposal status. Drop an invalid call together
with its validation retry prompt. Omit the original request
and private arguments from both SQLite and the in-memory history used for
future turns and summaries. The provider already received the original
request for tool selection. Ordinary chat and clock results keep their content.
This policy applies to new exchanges and does not rewrite existing history.
Clear choices and replay on user or session change. Plain exit starts no
summary. Standby can request one when the operator enables it.

## Security and privacy

- Treat terminal text, future speech transcripts and camera/model observations as
  untrusted input. They cannot change system rules, grant tool permissions or select
  a user's data. Prompt text is never authorization.
- Keep the OpenAI key in local environment configuration. Never place it in prompts,
  logs, SQLite content, commits or model-visible tool results. Log only the minimum
  operational details needed to diagnose failures; do not log raw audio, video or
  transcripts by default.
- Keep camera frames, biometric references and voice enrollment samples local.
  Exclude them from chat, history, prompts and logs. Never retain raw media
  on the device. A configured speech provider can receive and retain face
  setup replies including the name after the notice. Strict mode requires
  separate spoken permission first.
- Model output must never go directly to a shell, arbitrary network call or actuator.
  Tools and local actions use an allowlist, validated arguments and trusted application
  context. The neck ESP32 independently enforces motion bounds and a link watchdog.
- Before persisting transcripts, face data or other personal data, define who can read
  it, how long it is kept, and how it can be deleted.

## Recognition and conversation lifecycle

The [registered voice flow](docs/registered-voice.md) runs one face watch per
wake. Its camera worker handles frames and local inference. The main thread
owns the verified user, SQLite and conversation state.

1. **Match locally (#139, #109).** Validate preprocessing, model versions and
   thresholds on Mac and the Pi. Compare compatible templates only. Require
   fresh enrollment if compatibility is unknown. Never enroll a passerby or
   silently update a reference from camera observations.
2. **Wait for wake (#140).** Presence alone starts no dialogue. After wake,
   use five consistent samples to identify one person. Only a clearly unknown
   face can enter setup. Announce configured cloud STT first. Explain local
   storage of the name and encrypted face reference. Ask for one name. In
   strict mode also ask for profile consent and confirm the name aloud.
   Wait out the speaker echo before signalling readiness. Only fresh,
   unambiguous replies count. For missed or unclear input, repeat just that
   question once while the same face stays verified.
   A refusal or loss of the face ends setup. Collect fresh samples and commit the new
   profile and encrypted reference together. A name never links an account.
3. **Refuse locally.** If the person declines, the retry fails or the camera
   loses the face, discard pending samples and speech. Give one brief,
   cause-specific explanation and return to standby. Do not create a chat,
   draft or memory. A transcription request may already have been sent.
4. **Bind one owner (#141–#143).** For an enrolled voice, require a
   [speaker match](#local-speaker-verification) before opening the selected
   session or greeting by name. For these profiles, a wake word alone
   triggers a neutral prompt for a full sentence. In notice mode the first
   full sentence can use cloud STT after its local speaker match, with no
   extra round trip through Whisper. Profiles without a voice
   reference keep their existing greeting on wake. Announce configured
   cloud recognition only after verification for a returning user.
   Use the previous verified wake time and preferred name for greetings.
   Dispatch a known user's verified one-breath request once, skipping the
   greeting. Discard requests that preceded enrollment.
5. **Pause on uncertainty.** Check the face up to five times per second.
   Missing, multiple, inconsistent or stale observations invalidate access.
   A sample expires after 0.75 seconds. Stop playback, clear approvals,
   replay and queued audio, discard late results and guard personal writes
   before commit. A request already sent to the provider cannot be recalled.
6. **Resume or end.** Only the same known owner can reverify within three
   seconds of loss. Resume listening with no repeated greeting or command.
   A different known person, timeout or goodbye requires a fresh wake.
   Stored history stays with its original owner.

### Local speaker verification

[Voice enrollment](docs/local-speaker.md#enroll-during-a-conversation)
is optional. By default, start only on a verified user's explicit request
at wake or mid-conversation. Explain local storage and proceed to the sample
prompts. In strict mode, offer enrollment once after enrolling a new face
if both speaker models are installed and enabled. Require separate voice
consent in that mode. The face match supplies the owner. Cancelling leaves
the face-only profile usable.

Reuse the active camera and microphone. Collect three fresh
samples and check a new spoken confirmation code against the resulting
speaker reference. Keep setup answers and samples out of provider requests,
history, drafts and replay. Interruptions or loss of the linked face cancel
enrollment. Recheck access through commit and insert only if the original
face link is still current and no voice reference exists. Apply the new
check before the next turn in the same session. Keep the first turn after
voice capture local to catch late samples. If voice enrollment times out,
keep transcription local for the rest of the encounter.

AES-GCM binds the encrypted reference to its format, owner and model
pipeline under the local key. The trusted terminal still supports enrollment
by ID and removal. Replacing a reference requires removal and fresh consent.
Removing the voice preserves the face. Removing the face cascades to its
voice reference.

After a face match, read only that person's optional voice reference. Use the
same 16 kHz mono clip for local verification and the selected recognizer. Run checks
on completed utterances outside the audio callback. Reject likely playback
echo, clipping, insufficient speech, multiple speakers and suspected overlap.
The pyannote model checks segmentation. WeSpeaker compares one speaker
embedding with the stored reference by cosine similarity. Both run on CPU.
[Trial thresholds](robot_agent/speaker.py) require calibration on each device.

Check each request and approval before dispatch. In strict mode with an
enrolled voice, each proposed change asks for a fresh three-digit code.
Only a timely verified response with those digits becomes a local approval.
The code is cleared on
return or interruption and stays out of chat history. A rejection ends the
encounter and requires a fresh wake. Model failure, incompatible templates
and changed references block access. Stop is available when listening. Biometric references stay local.
With cloud STT active, a query can send the same verified audio to the
speech provider. The chat model receives text. No voice can choose a profile,
restore a missing face match or authorize a handover.

A photo can fool the camera. Overlap can go undetected and recorded speech
can match the owner. Neither check proves liveness. Keep sensitive operations
behind independent authorization.

## On-demand object questions (#110)

The [Mac trial](docs/local-objects.md) uses the existing face worker.
Only a verified owner can request a fresh, unmirrored frame. The worker
supplies its resized BGR image, matching face box and monotonic timestamp
to one waiter. Each sample must start after the previous processing step
and finish within the same 750 ms freshness limit as face verification.
No frame is queued between requests.

The verified conversation owns the only callable that can request images.
It is present when `AGENT_OBJECT_RECOGNITION=1` and the detector file exists.
The worker verifies weights on first use. A missing detector leaves the
rest of the conversation available.

- Clear object questions run locally. An explicit paraphrase can use the
  restricted identify-or-clarify path. For other direct speech the normal
  model turn offers `identify_object` alongside memory, conversation and
  control tools. No extra classification request is needed.
- The model proposes a look without arguments. Before collecting frames
  the application checks the original utterance, access and cancellation.
  The transcript selects the stricter hand check. A strong invitation
  like «Дивись, що я купив» requires a local observation or clarification.
  A model suggestion without a clear visual cue cannot start an observation.
  In strict mode the robot can ask for approval before collecting images.
  A replay or draft retry cannot trigger another
  observation.
- For 15 seconds the conversation can hold the owner, session, question
  type and one tentative category from the detector vocabulary. «А зараз?»
  always takes new samples. An uncertain result clears the category.
  A reference such as «Як ним користуватися?» can send only that category
  as additional text with the usual request. The answer can repeat it, so
  a text exchange using this context is charged to the budget and excluded
  from replay, stored turns and summaries. Normal tool proposals retain
  their neutral history. No image, coordinates, biometric reference or
  local detector reply goes to the model.
- A stop command, loss of identity, unrelated turns, sleep and changing
  sessions clear the reference. A correction does not save a fact. An
  explicit request uses the person's own words and the current confirmation policy.

| Task | Current ONNX Runtime CPU | Planned Pi 5 Hailo-8L (#110) |
| --- | --- | --- |
| Object categories and boxes | [yolov8s.onnx][detector] | [yolov8s.hef][objects] |
| Person and wrist keypoints | [yolov8s_pose.onnx][pose] | [yolov8s_pose.hef][poses] |

[detector]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/yolov8s.yaml
[pose]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/yolov8s_pose.yaml
[objects]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/docs/public_models/HAILO8L/HAILO8L_object_detection.rst
[poses]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/docs/public_models/HAILO8L/HAILO8L_pose_estimation.rst

The Mac installer pins the full ONNX graphs from Model Zoo v2.20.0 by
SHA-256. Use 640×640 RGB float input scaled by 1/255, with padding 114.
Both graphs return decoded coordinates. Apply class-aware suppression once
at IoU 0.70 and undo letterboxing to normalized camera coordinates.

1. #150 requires one supported central object in three consistent frames.
   #151 additionally matches a unique pose nose to the verified face,
   looks for a single item near a visible wrist and checks shared motion
   relative to the face. Reject competing wrists and ambiguous items.
   Keep these thresholds experimental until tested in the room.
2. Run one burst at a time, with sequential CPU inference. Allow two
   intra-op threads on Macs with at least three logical CPUs, one elsewhere.
   Disable idle spinning. Keep the 750 ms limit on both paths.
   Load pose only for a hand question. Start sampling after the movement
   cue. The voice thread checks cancellation every 20 ms during inference.
   A late native call can finish but blocks any new burst until it drains.
   Identity checks continue independently.
3. For the Pi, check HailoRT and firmware compatibility, pin the HEFs
   and verify preprocessing, decoding and embedded suppression separately.
   Compare the same scenes on both platforms. Measure attribution errors,
   abstentions, p95 latency, peak RAM, audio drops and face-check gaps
   against a voice-plus-face baseline. Keep detection off under overload.

## Verification as features are implemented

Future behavior issues should cover user isolation, stable identity after restart,
session ownership, complete tool histories, summary coverage/failure, input/output
limits, budget exhaustion, untrusted inputs, data deletion and local commands without
OpenAI. Hardware issues add explicit device scenarios.
Use fake API, model and hardware boundaries in automated tests. Live API calls
remain opt-in. Record Mac camera checks separately from on-device Pi results.

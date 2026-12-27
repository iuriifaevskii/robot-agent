# Roadmap: agent first, robot head later

Build and use the agent on a computer first. Add physical robot capabilities
incrementally after the agent, sessions and memory work well.

This is an ordered product plan. An item being listed does not authorize
implementing it. Track actual work in GitHub issues, with one observable outcome
per implementation issue. The **Status** notes in stage 1 are a snapshot as of
PR #79; the linked issues and PRs remain the source of truth.
See [ARCHITECTURE.md](ARCHITECTURE.md) for the boundaries to preserve.

## Product goal

A stationary robot head that recognizes familiar people, talks through OpenAI API,
remembers each person's explicitly saved information, turns toward the speaker,
and displays expressive eyes and interaction states. It handles simple commands
locally and identifies a single object presented to its camera on request.

The application runs on Raspberry Pi; conversational model inference uses OpenAI API.
Develop on Mac for the [Raspberry Pi 5 (4 GB) deployment target](ARCHITECTURE.md#raspberry-pi-deployment-target).
The Camera Module 3 and Raspberry Pi AI Kit (M.2 HAT+ with Hailo-8L) are on hand.
Run stage 3 hardware checks alongside Mac development. Other planned peripherals include a microphone,
speaker, two GC9A01 eye displays and a dedicated ESP32 for the two neck servos.

## Current priority

Make the robot usable through its own speakers. Use a Mac for development
and repeat measurements on the 4 GB Pi with its fan and camera running.

1. Verify [profile setup](docs/registered-voice.md#manual-checks) in
   [PR #167](https://github.com/iuriifaevskii/robot-agent/pull/167). On a
   private device, test «Робот», the notice and one name. Try silence, a
   refusal, an unclear name and a reply during playback. In strict mode test
   [short setup replies](docs/registered-voice.md#if-the-robot-misses-так) (#162).
   Verify that a reply must start after the listening cue.
2. Test hands-free turn-taking (#175) with the built-in echo filter,
   [PipeWire WebRTC AEC](docs/pi-audio-connections.md) on Pi and a speakerphone.
   The earlier interruption targets in #103 and #164 are superseded. Measure
   unintended pauses, false turns, missed first words, CPU and peak memory.
3. Compare [local and cloud recognition](docs/registered-voice.md#compare-recognizers)
   on the same approved Ukrainian recordings. Keep the local model comparison
   in #107. Under #165 test the disclosure before face setup, spoken
   opt-out, strict permission, names, refusal, cancellation, offline
   fallback and cost for OpenAI and ElevenLabs.
   Confirm a successful cloud turn skips Whisper. Measure end-of-speech to
   first reply, idle CPU and peak memory with Whisper handling wake and
   private replies (#177) before changing any Pi defaults.
4. Check [registered voice](docs/registered-voice.md) with two consenting
   people, one at a time. Verify enrollment, refusal, owner isolation, face
   calibration and greetings (#139–#142), [speaker checks](docs/local-speaker.md)
   (#143, #159) and [object questions](docs/local-objects.md). Test loss of
   identity during playback and recognition.

Set `AGENT_MODE=robot` before `./scripts/pi.sh setup` for registered voice
at boot. With no mode configured, the Pi launcher uses ordinary voice.

## 1. Usable text agent on a computer

Complete this milestone before introducing hardware dependencies. Each numbered
step is a candidate for a separate future issue; split a step if necessary.

1. Project environment, configuration and minimal entry point.
   Status: done (#1, #6).
2. One OpenAI request and a printed response, with clear configuration/API errors.
   Status: done (#1, #4).
3. One fixed local profile with a stable `user_id` (for example `local-user`).
   Resolve it in one place and pass it into application operations. No registration,
   switching UI, camera or recognition is required yet.
   Status: done (#15).
4. Interactive terminal chat with `/exit` and clean handling of empty input.
   Status: done (#19).
5. In-memory conversation history tied to the current user and session;
   preserve tool calls and results as well as text.
   Status: done (#21).
6. Bound per-turn model use before adding more model-driven features: retain only a
   configurable number of recent complete turns, reject oversized input before sending
   it where supported, and set a provider-side output-token limit. Do not call a
   summarizer just to enforce these limits.
   Status: done (#25).
7. One simple PydanticAI tool: current date and time, to exercise model tool calling.
   Keep exact deterministic shortcuts (such as a later `/time` command) local so they
   do not need an OpenAI request.
   Status: done (#27 tool, #41 `/time`).
8. SQLite persistence for the default user, sessions and messages, with restoration
   after restart. Reuse the same user ID; never create a new identity on each run.
   Status: done (#29).
9. Session commands: `/new`, `/sessions`, `/resume`. Scope listing and resume to
   the current user. A new session starts a fresh conversation, not a new profile.
   Status: done (#31).
10. Persistent user memory: save, search, update, delete and inspect remembered facts.
    Initially store long-term facts only when explicitly requested.
    Status: done (#33): `/memory save|list|search|update|delete`.
11. Conversation summaries and relevant context: summary + recent complete turns +
    relevant user memories. Summarize near a context threshold and at the end of
    a meaningful session; avoid repeatedly summarizing unchanged content.
    Status: partly done. Matching saved facts are added to a request when enabled
    (#35). Rolling session summaries are opt-in and triggered by a turn count, not a
    token threshold (#37). An explicit final summary is available with
    `/exit --summarize` (#53). Text and voice can use complete exchanges waiting
    for the next summary, subject to the input budget and a bounded local read
    (#115, #119). Rolling summaries run after replies in text and voice (#130)
    and during verified robot encounters (#191). Oversized inputs can shrink
    the recent window for a single request (#192). Voice can summarize on
    goodbye or inactivity (#193). Summary status and usage follow the original
    session (#194). Five bounded sections preserve important details (#195).
    Real-device checks remain for wake latency and long conversations.
12. Persistent usage limits: session and daily request/token budgets, tool-call rounds,
    and summary/speech/vision costs. Persist counters so restarting or opening a new
    session does not reset the daily limit. Per-turn input/output limits are step 6.
    Status: done. Opt-in daily (#39) and per-session (#49) request/token budgets,
    persisted in SQLite and counting chat and summary requests. A cap on model
    requests per chat turn (#43); `tool_calls_limit` is not used.
    Speech and vision costs belong to their stages.
13. Route supported deterministic commands locally, without asking the model to
    decide every time. Include date/time and session commands; reuse these operations
    later from voice and hardware adapters.
    Status: partly done. `/time`, `/new`, `/sessions`, `/resume` and `/memory` run
    locally (#31, #33, #41), but the code lives in `cli.py`, so other adapters cannot
    reuse it yet. Voice now has a direct local time shortcut. Stage 4 shares
    these operations across CLI shortcuts and spoken tools (#121).
14. Stabilize interrupted requests, failed summary generation and restart recovery.
    Keep saved history if summarization fails; show clear errors without retry loops.
    Status: partly done. A failed summary is retried after later turns and the chat
    continues (#37, #130). A completed turn is saved in one SQLite transaction, so a failed
    request leaves no partial turn. A failed or interrupted chat request (including
    Ctrl+C) prints a message and returns to the prompt without saving or retrying;
    Ctrl+C at the prompt ends the chat (#45). With `AGENT_SAVE_FAILED_INPUT=1`, the
    original line of a failed or interrupted chat request is kept as one draft per
    session, outside history; `/draft show` and `/draft discard` read and clear it (#57).
    Without `OPENAI_API_KEY` or `OPENAI_MODEL` the program still starts and local
    commands work; an ordinary line reports the missing names (#61).
15. Configurable text conversation: a bundled baseline prompt with
    `AGENT_REPLY_LANGUAGE` (default `uk`) and an optional operator style file,
    `AGENT_STYLE_FILE`, used only for the main chat, not the summarizer.
    Status: done (#63, #65, #67).
16. Improvements found by live evaluation (`eval/run_eval.py`, `eval/scenarios.json`,
    13 scenarios, 25 chat lines against the real model).
    Status: fixed in PRs, one issue each: stem-aware recall (#69), the model knowing
    `/memory save` (#70), unknown slash commands and `/help` (#71), hidden pydantic-ai
    banner (#72), plain-text replies (#73), gender-neutral wording (#81). A second
    live run found: an unrequested translation that a prompt sentence did not stop
    (#80) and facts that match only one short keyword not being recalled (#82).

**Done when:** a terminal conversation survives restart, sessions remain separate,
explicit memories are available in later sessions for the same user, and each model
request stays within configured input, output and usage limits. No hardware is needed.

## 2. Multiple user IDs without a camera

- Add explicit profile creation/selection for development and testing.
- Keep the initial fixed profile and its existing history unchanged.
- Verify isolation using two users: listing/resuming sessions, summaries and all
  memory tools must only access the selected user's data.
- Changing the selected user ends or pauses the current session and selects or
  creates that user's session; it never reassigns the old session's owner.
- Keep one active conversation. Do not add accounts, passwords or a web service.

Status: done for local development (#51): `/user create <name>`, `/user list` and
`/user use <user_id>` run locally. A new profile gets a generated id; `/user use`
opens that user's own active session and history. The fixed `local-user` profile is
unchanged. A live check (`user_isolation` in `eval/scenarios.json`) showed that a
second profile saw none of the first profile's saved facts.

**Done when:** switching between two local profiles yields separate histories and
memories. Recognition can later select a profile without changing the storage model.

## 3. Raspberry Pi runtime and hardware feasibility

- [Boot the hands-free agent on Pi 5](docs/robot-agent-voice-pi5.md#pi-5-automatic-start)
  (#134). Validate cold boot without login, audio recovery, SQLite persistence
  and the optional USB mouth on the physical 4 GB board.
- [Test registered voice on Pi](docs/robot-agent-voice-pi5.md#check-the-camera-and-service)
  with Camera Module 3 via `rpicam-vid` and a USB camera via `opencv`.
  Verify a name-only enrollment, repeat wake, refusal with no visible face
  and a local-only wake. Check that brief background sounds do not wake
  the robot and that a short reply still works after a question.
- Add startup/restart handling, useful logs and basic health/error reporting.
- Check camera, microphone and speaker individually.
- [Prepare the two GC9A01 eyes](docs/esp32-eyes.md) (#157). Verify the
  display supply and the dedicated ESP32 USB connection separately, then
  check the wiring with power off. Functional display tests belong to stage 7.
- Verify the Hailo-8L runtime and run a compatible vision model on the Pi.
- Measure local speech/vision latency and resource use before choosing implementations.
  Hailo acceleration is optional per workload, not assumed for every model.

**Done when:** the text agent works on Pi with persistent data, and hardware/model
choices have been validated enough to begin integration.

## 4. Voice conversation

Hands-free capture, local Ukrainian whisper.cpp and Piper share the text
agent's session. Enter mode remains available for diagnosis. Test hands-free
operation with real speakers before selecting hardware defaults. The optional 32×16 mouth can be tested with Mac USB first,
then Pi 5 GPIO UART using the same sketch on an Uno or an ESP32-WROOM-32.
Hardware acceptance covers tile order, playback timing and link loss.
[Uno wiring and bench test](docs/led-mouth.md) · [ESP32 wiring](docs/esp32-mouth.md) ·
[Setup and first conversation](docs/robot-agent-voice-pi5.md)

- Keep Whisper and Piper available offline. In robot mode the chosen speech
  provider can handle face setup replies and conversation directly after
  a spoken notice each encounter. Strict mode requires a separate opt-in.
  Keep wake, strict approvals, voice samples and codes on the device.
  Measure recognition errors and latency separately from the sound of the voice.
  Revisit cloud synthesis only if the local voice needs improvement.
- Handle silence, unrecognized speech, audio failures and recording limits.
- Ignore speech while processing and playing audio. Reject the echo tail.
- Send audio to a cloud service only when the selected speech feature needs it; avoid
  continuous upload and account for the cost of each cloud speech path.
- Keep terminal input available for development and recovery.
- Treat text streaming as an optional latency improvement, not a prerequisite. First
  measure time to first audible response. For a separate STT -> agent -> TTS pipeline,
  stream text only if the chosen TTS accepts incremental input and it measurably starts
  speech sooner; buffer chunks into natural phrases and keep the final response/history
  complete. Text streaming to the terminal alone does not add voice or reduce token use.
- A full speech-to-speech realtime API is a separate architecture and cost decision;
  compare it with the turn-based pipeline before choosing it.

### Hands-free conversation and voice tools

[Voice integration (#126)](https://github.com/iuriifaevskii/robot-agent/issues/126)
is implemented in [PR #127](https://github.com/iuriifaevskii/robot-agent/pull/127).
Enter mode remains available. The Mac example and Pi launcher enable hands-free
mode. Test both setups with real speakers and the intended microphone. See the
[setup and acceptance checks](docs/robot-agent-voice-pi5.md#6-hands-free-mode).

1. Use the same local operations for spoken shortcuts and typed output tools
   (#121). Each new user command needs an example and a confirmation rule in
   the [voice tool policy](ARCHITECTURE.md#voice-tool-policy).
2. In hands-free mode, say «Robot» and wait for a cue or say «Robot, котра
   година?» in one breath (#104). Continue without Enter or another wake word.
3. Speak over a long reply (#175). It should finish without accepting the
   overlap as a request. Confirm a fresh follow-up works. Goodbye returns
   to standby. Quitting closes the microphone.
4. Request an explicit fact save (#105), then check corrections and deletion
   (#122), sessions, drafts and final summaries (#123). In robot mode expect
   one result per clear command and clarification for an ambiguous target.
   Repeat with `AGENT_VOICE_CONFIRMATIONS=1` to test approvals. Check trusted
   profile management (#124) separately in development voice.
5. Verify persistence across noise, lost access and Ctrl+C. Restart and
   check for missing completed turns, duplicates and rejected proposals in
   context. Test a new question in place of approval and overlong speech.
6. Measure missed onsets, false wake-ups, echo leakage, listening delay,
   CPU load and peak memory with real devices. Compare the three audio
   routes before changing defaults or adding a dedicated wake detector.

**Done when** one user can wake the robot, ask a follow-up, make a change,
replay a reply, return to standby, wake again and quit without a
keyboard. Check both wake patterns, false activations, self-triggering, offline
controls and microphone recovery on Mac, then on Pi 5 with the actual speaker.

## 5. Mac camera and registered conversations

The [standalone preview](docs/mac-camera.md) and [local matching tools](docs/local-faces.md)
run independently of voice. Try steps 4–9 in robot mode
and follow the [registered voice checklist](docs/registered-voice.md#manual-checks).
Review the [ownership rules](ARCHITECTURE.md#recognition-and-conversation-lifecycle)
when testing loss and recovery. Step 7 adds an optional voice check to the
same command. Real-person calibration and Pi measurements remain open.

| Order | Issue | Observable result |
| --- | --- | --- |
| 1 | [#138](https://github.com/iuriifaevskii/robot-agent/issues/138) | See local YuNet boxes, temporary track IDs, visual focus, count and FPS on Mac. No profile or session. |
| 2 | [#139](https://github.com/iuriifaevskii/robot-agent/issues/139) | Measure local matching and check model compatibility before storing face references. Keep untested Pi assumptions explicit. |
| 3 | [#109](https://github.com/iuriifaevskii/robot-agent/issues/109) | Enroll one consenting person, remove a reference and match returning users to stable IDs. |
| 4 | [#140](https://github.com/iuriifaevskii/robot-agent/issues/140) | After wake, resolve identity or explain profile creation and ask for a name. Decline or unresolved identity leads to one explanation and standby. |
| 5 | [#141](https://github.com/iuriifaevskii/robot-agent/issues/141) | Open only the verified owner's session. Pause personal actions on uncertainty and prevent a bystander from inheriting a turn. |
| 6 | [#142](https://github.com/iuriifaevskii/robot-agent/issues/142) | Greet by preferred name once per encounter after wake. Respect a request spoken in the same breath. |
| 7 | [#143](https://github.com/iuriifaevskii/robot-agent/issues/143) | Check each utterance against the face-selected owner's optional voice reference. Reject uncertain approvals and keep local stop available. |
| 8 | [#153](https://github.com/iuriifaevskii/robot-agent/issues/153) | Configure registered hands-free startup once. Wake and continue by voice without entering a mode or a command per turn. |
| 9 | [#159](https://github.com/iuriifaevskii/robot-agent/issues/159) | Enroll a voice on request with three local samples and a challenge. Verify the next utterance without restarting. |
| 10 | [#144](https://github.com/iuriifaevskii/robot-agent/issues/144) | Validate headless Camera Module 3 capture and CPU face matching on a physical Pi 5. Evaluate Hailo-8L separately. |
| 11 | [#145](https://github.com/iuriifaevskii/robot-agent/issues/145) | Verify isolation, latency, sustained memory use and audio under combined load on both platforms. |

For #143, [measure false accepts and rejects](docs/local-speaker.md#measure-accuracy-and-cost)
with two consenting participants. Record overlap, short wake and playback
results separately, plus latency, CPU time and peak RSS on Mac. Repeat on
Pi 5 and measure the combined voice and camera workload under #144 and #145.

Use #107 to measure mistaken registrations, name errors and false approvals
in the Ukrainian dialogue before wider use. Check both the default name-only
answer and strict read-back. A trusted operator can adjust the greeting
separately from the profile. Before verification, limit interaction to the
speech disclosure, setup and clarification. A stop can be spoken while listening.
There is no guest session or fallback to the development user.

**Done when** two enrolled people can return separately, resume their own
conversations and never see each other's facts, drafts, replay or approvals.
Declining face setup leaves no new profile or chat. Declining optional voice
enrollment preserves the face-only profile. Losing the speaker pauses
access immediately. Recovery requires the same verified person within a
short grace period or a new wake after the interaction ends.

## 6. Two-axis neck through ESP32 and PCA9685

[#168](https://github.com/iuriifaevskii/robot-agent/issues/168) implements
the [neck firmware, Pi link and commissioning guide](docs/esp32-neck.md).
The third ESP32 drives two positional MG995 servos (#181). Robot motion stays
locked until calibration. The [manual bench](docs/mac-neck-usb.md) saves
both axes on the board and supports USB and Pi UART with one sketch (#189).
One head-mounted Camera Module 3 supplies the
verified face for automatic tracking (#179). Keep local steps, center,
stop and resume. Hold on face loss. Selected-object tracking (#111) was
closed as not planned.

- Confirm each servo type, direction, pulse limits and supply polarity
  unloaded. Check the cutoff, UART loss and I²C fault response. Measure
  peak current, voltage sag, heating, cable clearance and stopping distance
  with the supported head before unattended operation.
- Check simple local directions from #108 with the chat provider offline.
  Model-proposed movement remains out of scope for this controller.
- Validate Camera Module 3 with voice and both displays under #144 and #145.
  Record timing, identity gaps and peak RAM. Verify that jitter stays
  inside the quiet zone and each axis settles without hunting.

**Done when** the assembled head stays within its calibrated limits and
stops reliably on command, lost identity, camera failure or link loss.

## 7. Physical eyes and visual feedback

[Eye firmware and wiring](docs/esp32-eyes.md) (#112) support two round
displays on a dedicated ESP32. Under #180, check that both pupils lead
the head, return toward center and briefly look at an identified object
without moving the neck. Verify face loss, stop, standby and independent
display operation with the neck disconnected. Test eyes and mouth on USB, then
the two GPIO UARTs on Pi 5. Verify the eye states and LED mouth together
during wake, a slow reply, replay, nearby speech, standby and device loss.
Check power and frame timing on the physical displays. Keep the microphone
and echo checks in #103 and #104 open until measured on both systems.

## 8. Integrated hands-free controls

Combine the verified session from stage 5 with the assembled devices.
Check volume, audio feedback and a spoken stop while listening. Test
loss of access during movement and the physical power cutoff. Verify
essential offline controls with the provider unavailable. Always require a deliberate wake for a new encounter.

## 9. Answer a question about a presented or held object

The [Mac trial](docs/local-objects.md) runs inside registered voice after
#141. It shares the [verified camera](ARCHITECTURE.md#on-demand-object-questions-110).
Keep [#110](https://github.com/iuriifaevskii/robot-agent/issues/110) open
for live evaluation, Hailo-8L parity and validation alongside #144 and #145
on the 4 GB Pi.

1. #150 «Що це?» Ask for one object in clear view. Name a consistent supported
   category using a short, local YOLO observation on request.
2. #151 «Що в мене в руці?» Match the verified person to a pose and wrist.
   Reject background objects and other people's hands. Ask for a clearer
   view or a small movement when contact is uncertain.
3. [#154](https://github.com/iuriifaevskii/robot-agent/issues/154) Let
   the agent choose a local check, another enabled tool or ordinary chat
   from speech. Try «Дивись, що я купив сьогодні» followed by a memory
   question. Only the first turn should run YOLO.
4. [#155](https://github.com/iuriifaevskii/robot-agent/issues/155) Discuss
   the previous item briefly. Within 15 seconds «Як ним користуватися?»
   can refer to its category and «А зараз?» always requests a fresh look.
   Verify that a correction alone saves nothing and that changing speakers
   clears the reference. Hold the neck during the three-frame observation.
   Only the eyes can use the last item position. No follow-up tracking runs.

**Done when** the robot can name supported objects or explain uncertainty
without losing the speaker or leaking camera data. Check a fresh spoken
stop as soon as listening resumes.

## 10. Integrated robot-head MVP

- Assemble the stationary head, eyes, mouth, camera, audio and neck into a usable unit.
- Validate the full scenario: wake -> verify -> talk with personal memory ->
  local command -> identify a presented object -> goodbye -> save -> next encounter.
- Check startup, restarts, network loss, API limits, audio feedback, identity ambiguity,
  movement limits, long-running resource use and responsiveness together.
- Keep idle animations and basic local behavior available without OpenAI.

**Done when:** the complete interaction works repeatedly with more than one registered
profile, one conversation at a time, without losing or mixing user data.

## Beyond the robot-head MVP

- Wheels, drive motors, navigation and obstacle avoidance.
- More servo axes and richer coordinated gestures.
- Multiple simultaneous speakers and reliable active-speaker identification.
- Revisit proactive greetings, a dedicated privacy mode and conversation
  handover separately. None is part of the current flow.
- Keep continuous cloud vision, emotion inference, automatic enrollment,
  continual retraining, separate vector storage and additional agents out of scope.
  Face recognition alone cannot authorize sensitive actions.
- Fully local conversational models, if later desired and supported by the hardware.

## Turning the roadmap into issues

Create implementation issues only as their stage is approached. Describe the user
outcome, prerequisites, scope, acceptance criteria and behavior test scenarios.
Do not bundle this whole roadmap into one implementation issue. Documentation work
records the plan; it does not implement the features it describes.

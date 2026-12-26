# Try registered voice on Mac

Use a private room and test data. The microphone stays open in standby.
Say «Робот» to open the camera and check one face locally. No profile is
selected before verification. Ordinary `--voice` and text mode use the
development profile. The Pi launcher defaults to ordinary voice.

**Limits.** A photo or video can fool the camera. With face checks alone,
someone outside the frame can speak or confirm a change while your face is
visible. [Optional local speaker verification](local-speaker.md) compares each
request with the visible person's voice reference. A recording can still
fool it. Keep sensitive actions behind separate authorization. Device
calibration and Pi 5 validation remain open.

## Set up

Start from a working Python 3.12 [hands-free setup](robot-agent-voice-pi5.md#6-hands-free-mode)
with Whisper, Piper and Silero. From the repository root, install camera
dependencies in the same environment that runs the voice agent.

```bash
source .venv/bin/activate
python -m pip install -r requirements-camera.txt
python -m eval.voice_smoke --duplex
bash scripts/setup-camera.sh
```

Skip the last command if you already installed both YuNet and SFace for
[local matching](local-faces.md). The script downloads the models into
`.vision-models` and tests them in a separate `.venv-camera`. Keep using
`.venv` for registered voice. Grant your terminal app microphone and
[camera access](mac-camera.md). Close any running preview or voice agent.

The agent, `face_cli`, `speaker_cli` and `greeting` share `AGENT_DB_PATH` from
your environment or project `.env`, defaulting to `robot-agent.sqlite3`. For an
isolated test without paid requests, run these exports in a new terminal
with the venv active. Use a fresh filename and keep this terminal for all
commands in the trial.

```bash
export AGENT_DB_PATH=./registered-trial.sqlite3
export OPENAI_API_KEY='' OPENAI_MODEL='' AGENT_STT_PROVIDER=local
```

## Choose the profile

**New person.** For optional voice enrollment, run
`bash scripts/setup-speaker.sh` once before [starting the agent](#start).
The spoken setup creates a new profile and face reference with consent.
Saying an existing name cannot restore or link an account. Voice enrollment
has its own consent prompt.

**Existing profile.** To keep history from the development account, use its
original database. In a trusted terminal, check the exact ID and enrollment
status. If `local-user` already has a reference, skip the enrollment command.

```bash
python -m robot_agent.face_cli profiles
python -m robot_agent.face_cli enroll --user-id local-user
python -m robot_agent.face_cli identify
python -m robot_agent.greeting --user-id local-user
```

For enrollment, verify the profile, type `YES`, then press **Space** in the
preview with only that person in view. Check the result of `identify`. The
last command optionally sets a greeting name. Enter one name as it should
sound, such as `Юро`, check the name and ID, then type `YES`. This leaves the
profile unchanged. Add `--clear` to remove the preference. A simple profile
name can serve as the default. The robot skips generic names like `Local user`.

**Optional voice check.** Install the speaker models once as described
above. Say «Робот, запам’ятай мій голос» and follow the
[spoken enrollment steps](local-speaker.md#enroll-during-a-conversation).
The robot checks requests and approvals immediately after enrollment.

**Optional object questions.** Install [YOLOv8s and pose](local-objects.md)
to ask «Робот, що це?» or «Що в мене в руці?» after verification. The
camera stays under the face worker's control. Local stop remains available.

## Start

Set the mode once in the project `.env`. The three feature flags below
default to `1` when omitted.

```dotenv
AGENT_MODE=robot
AGENT_FACE_RECOGNITION=1
AGENT_SPEAKER_VERIFICATION=1
AGENT_OBJECT_RECOGNITION=1
```

```bash
python -m robot_agent
```

Say «Робот, привіт, давай поговоримо». Once identified, speak normally
until goodbye or the idle timeout. A new person can give consent and a
name aloud. With both speaker models installed and verification enabled,
the robot then offers to enroll the voice. Linking a development account
or removing a voice still requires a trusted terminal.

The face check is required. Turning off speaker verification blocks people
who enrolled a voice. Turning off object recognition or omitting the detector
disables object checks. The conversation can continue without YOLO.
To override the mode for one run, use `--registered` or `--voice`.

Robot mode always runs hands-free and ignores `AGENT_HANDS_FREE` and
`AGENT_VOICE_PROFILES`. Profile listing, creation by command and switching by
voice are disabled. For another camera, set `AGENT_CAMERA_INDEX` in `.env`
to a nonnegative index (default `0`). For the standalone face tool, pass
the same index before the action, e.g. `python -m robot_agent.face_cli --camera 1 identify`.

## Optional cloud recognition

Use this to improve ordinary Ukrainian questions after identification. First
[check the speaker and microphone route](robot-agent-voice-pi5.md#hands-free-audio-routes).
An STT service receives a finished clip. It cannot fix an interruption that
happened before the clip was captured. Keep Whisper, Piper and Silero installed.

Add the following to the project `.env` for OpenAI and set your existing
`OPENAI_API_KEY` privately. For ElevenLabs change only the provider to
`elevenlabs` and supply `ELEVENLABS_API_KEY`. Leave the model empty to follow
the provider. Text chat has its own `OPENAI_MODEL` setting and needs its own
OpenAI credentials even with ElevenLabs transcription.

```dotenv
AGENT_MODE=robot
AGENT_STT_PROVIDER=openai
AGENT_STT_MODEL=
AGENT_STT_LANGUAGE=uk
AGENT_STT_FALLBACK=local
AGENT_STT_DAILY_SECONDS=1800
AGENT_STT_TIMEOUT_SECONDS=5
```

| Provider | Model | Audio sent |
| --- | --- | --- |
| `local` or unset | `AGENT_WHISPER_MODEL` | None |
| `openai` | [gpt-transcribe](https://developers.openai.com/api/docs/guides/speech-to-text) | One eligible WAV per request |
| `elevenlabs` | [scribe_v3](https://elevenlabs.io/docs/api-reference/speech-to-text/convert) | One eligible WAV per request |

1. Restart with `python -m robot_agent --registered` on Mac or restart the
   configured Pi service. Ordinary `--voice` stays local for speech.
2. Say «Робот» and complete the local checks. A request in the wake phrase
   stays local for transcription. The robot asks separately about sending
   audio to the selected service. Check the provider's retention settings and
   use a private room. A face check alone cannot identify off-camera voices.
3. After a short pause, say «Так, дозволяю хмарне розпізнавання» to opt in.
   A missing, late or unclear answer leaves recognition local. With a linked
   voice, the answer must also pass the local speaker check.
4. Ask a full question without repeating the wake word. Whisper checks the
   clip for controls first. For a verified ordinary question the selected
   service can replace a wrong transcript, even if Whisper returned words.
   This adds a network wait to the local recognition time. A missed onset or
   empty local transcript requires a fresh question. Local commands, enrollment,
   approvals, wake audio and clips flagged as echo are excluded. Keep private
   data out of ordinary questions. A recognizer can mishear an intended command.
5. Say «Тільки локально» to turn uploads off for this encounter. Goodbye or
   loss of identity also ends permission. Starting voice enrollment switches
   back to local recognition even when setup is declined or interrupted.
   Set `AGENT_STT_PROVIDER=local` and restart to disable the option on later wakes.

Missing credentials, a zero or exhausted budget, unavailable network,
a timeout or an invalid response keep the local transcript. Check the
foreground diagnostic for the route, attempted seconds, latency and estimated
cost. A late reply cannot start a second chat turn. A provider might charge
for an upload even if you interrupt it. The daily limit covers both services
in this database, counts attempted clips including pauses, and resets on
the next local date. Chat, synthesis and transcription have separate costs.
The fallback restores recognition. General chat still needs a connection.

## Compare recognizers

Use a private directory **outside Git** with 20 non-sensitive samples from
consenting speakers. Use the same room, microphone and volume for each run.
Include Ukrainian names, numbers, corrections, negations, technical terms and
fan noise. Never reuse biometric enrollment media. Put one expected sentence
per line in UTF-8 `references.txt` and matching mono 16 kHz PCM16 files
`sample-01.wav` through `sample-20.wav` (up to 15 seconds each).

```bash
python -m eval.stt_compare /private/approved-set
```

The command above always runs locally. A paid comparison requires explicit
permission from everyone recorded for that provider. Only then append
`--consented-upload openai` or `--consented-upload elevenlabs` to the command,
matching `AGENT_STT_PROVIDER`. This sends the 20 clips individually, subject to
the same budget. The comparison uses a separate file input without a live face
or voice check. It never sends the reference file.

Report normalized exact matches, failed and skipped clips, local fallbacks,
median and p95 transcription times, estimated cost, CPU and peak RSS. Review
meaning-changing errors privately. These timings cover each recognizer alone.
For the full robot, measure end-of-speech to response with the camera running.
Keep Mac and Pi results separate. Publish only aggregate measurements.

## If the robot misses «Так»

Keep `AGENT_VAD_MIN_SPEECH_MS=256` for normal listening. Try this from
the project root if you previously changed it to 96.

```bash
AGENT_VAD_MIN_SPEECH_MS=256 .venv/bin/python -m robot_agent --registered
```

After a face setup question, a choice prompt or the separate request for
voice consent, the first reply can start after three speech frames (96 ms
at the defaults). An answer that overlaps the enrollment prompt
or its echo cannot approve anything. During playback, a possible interruption
must meet the stricter [speech checks](robot-agent-voice-pi5.md#6-hands-free-mode).

Keep one face in view. After each question, wait about half a second or
watch for `Face setup: listening.` in the terminal. Say «Так, погоджуюся»,
give one name when asked, then repeat «Так, погоджуюся» only if the robot
reads it back correctly. «Так, я згоден», «Так, я згодна» and a clearly
recognized «Так» also work. A missed or unclear answer gets one more
attempt at that step. Say «Стоп, стоп, стоп» to decline if Whisper
struggles with a short «Ні».

| What you see or hear | What to try |
| --- | --- |
| `no speech detected` | Check microphone input and try the longer phrase. |
| `possible speaker echo` or `speech started before the prompt ended` | Wait for the listening cue and answer again. Lower speaker volume if this keeps happening. |
| `no words recognized` or `reply timed out` | Use a longer, clear confirmation as soon as listening starts. |
| `local transcription failed` | Check the local Whisper setup with `python -m eval.voice_smoke --duplex`. |
| The robot asks you to stay alone in frame | Face the camera in even light and say «Робот» again. The previous consent is discarded. |

These diagnostics omit the transcript, name and audio. The optional
speaker check after face enrollment has its own consent and sample rules.

For a microphone-free check, run `python -m eval.voice_smoke --duplex`.
It generates Ukrainian replies with Piper and shows how the default
Silero, Whisper and enrollment parser handled each. It prints transcripts
for these synthetic samples only. Check the count and individual results.
A successful exit allows missed phrases, but a synthetic refusal mistaken
for consent fails the check. This cannot measure your room, microphone
or pronunciation.

## Manual checks

The examples below assume face checks alone. With an enrolled voice,
«Робот» prompts for a longer phrase before personal access. Try «Робот,
привіт, давай поговоримо» for a greeting. To approve a change, repeat
«Підтверджую код» and the three requested digits. See the
[speaker test cases](local-speaker.md#talk-to-the-robot).

1. **Standby and refusal.** Look at the camera in silence. Expect no greeting.
   Say «Робот» with the camera covered or two faces in view. Expect one
   refusal and a return to standby. Repeat with a clearly unknown face and
   answer «Ні» or stay silent through both attempts. Check `face_cli profiles`
   afterwards. No new user or chat should appear.
2. **New enrollment.** Say «Робот, котра година?» with a single unknown face.
   Wait for each prompt to finish. Answer «Так», give one name, then confirm
   the spoken name with «Так». If it sounds wrong, say «Ні» and start over
   with a fresh wake. Stay in view for five new face samples. If offered
   voice enrollment, say «Ні» to continue this face-only trial. The
   original question is discarded. Ask it again without the wake word.
   On the next wake, expect no repeated offer.
3. **Return.** Say «До побачення», then wake the robot with «Робот» alone.
   Expect one local greeting or a short «Слухаю.» on a quick return.
   The first wake with the preference above gives «Привіт, Юро!». The time
   since the last verified wake survives restart. After another goodbye,
   try «Робот, котра година?» as a known user. Expect the time once, with
   no greeting. Try «Повтори відповідь» while still verified.
4. **Loss.** Start «Запам’ятай, що я люблю каву». Leave the frame during
   confirmation or have another consenting person enter. Playback should
   stop. The same known user can resume by re-verifying within three seconds.
   A late «Так» must have no effect. Check that replay is empty. Repeat with
   a longer absence or a different known person. Expect standby and a new
   wake. Silence for `AGENT_IDLE_SECONDS` also ends the encounter.
5. **Isolation.** Save a harmless fact and confirm it while alone. After
   goodbye, let a second consenting user wake the robot and ask «Що ти
   пам’ятаєш?». They should hear only their own facts. Return as the first
   user and check again. Neither user should inherit pending approvals,
   replay or drafts from the other.
6. **Optional paid check.** With a configured provider and test data, step
   away while waiting for a chat answer and again during playback. Expect
   no late reply or automatic retry. A completed turn can already be in
   history. Cancellation cannot undo a request sent to the provider.

Press **Ctrl+C** to quit. To remove a reference from the selected database,
use `python -m robot_agent.face_cli forget --user-id local-user` with the exact
ID from `profiles`. This removes both face and voice references. The profile
and conversation history remain. To keep the face and remove only the voice,
use [speaker_cli forget](local-speaker.md#remove-or-replace-a-reference).

## Data and summaries

Face frames stay in memory. Local speech processing cleans up temporary audio
files. The device stores an encrypted face reference, a profile, the latest
verified wake time and an optional greeting name. A separately enrolled
voice reference is encrypted too. See [key storage and
removal](local-faces.md#what-stays-on-the-device). Chats, facts and greeting
preferences in SQLite do not share the template encryption.

Wake, enrollment, refusal and greetings run locally. With explicit opt-in,
the speech service can receive conversational audio and retain it under
its own policies. SQLite stores daily STT counters by provider. Chat can send
transcribed text and selected context to OpenAI. For a related follow-up,
this can include the [recent object category](local-objects.md#what-runs)
during a 15-second window. Registered voice skips
background summaries. Existing summaries and an explicitly confirmed final
summary remain available when enabled.

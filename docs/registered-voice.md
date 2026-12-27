# Registered voice on Mac and Raspberry Pi 5

Use a private room and test data. The microphone stays open in standby.
Say «Робот» to open the camera and check one face locally. No profile is
selected before verification. Ordinary `--voice` and text mode use the
development profile. The Pi launcher defaults to ordinary voice.

**Use the default on a private device with informed participants.** The
robot can create a profile from a spoken name and delete data on a clear
request without asking for a second answer. With cloud recognition enabled,
audio can leave the device after a spoken notice. A misheard command can
change data. A photo or video can fool the camera. With face checks alone,
someone outside the frame can give commands while your face is visible.
[Optional local speaker verification](local-speaker.md) compares each
request with the visible person's voice reference. A recording can still
fool it. Keep sensitive actions behind separate authorization. Device
calibration and Pi 5 validation remain open.

## Set up

**Pi 5.** Set `AGENT_MODE=robot` in `.env` before running
`./scripts/pi.sh setup`. Follow the [Pi setup and device checks](robot-agent-voice-pi5.md#pi-5-automatic-start)
for Camera Module 3 or a USB camera. Setup installs the headless face
dependencies and models and starts the service. Skip the Mac steps below.

**Mac.** Start from a working Python 3.12 [hands-free setup](robot-agent-voice-pi5.md#6-hands-free-mode)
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

**New person.** For optional voice enrollment, stop any running agent,
activate the voice environment with `source .venv/bin/activate` and run
`bash scripts/setup-speaker.sh` once before [starting the agent](#start).
The robot explains that it will store your name and an encrypted face
template locally. Give one name to create a new profile. Saying an existing
name cannot restore or link an account. Voice enrollment is a separate step.

**Existing profile on Mac.** To keep history from the development account,
use its original database. In a trusted terminal check the ID and enrollment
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
The robot checks the speaker on the next request after enrollment.

**Optional object questions.** Install [YOLOv8s and pose](local-objects.md)
to ask «Робот, що це?» or «Що в мене в руці?» after verification. The
camera stays under the face worker's control.

**Optional neck.** Follow the [wiring and setup guide](esp32-neck.md).
Leave `AGENT_NECK_PORT` empty until both axes are calibrated. Once enabled,
the neck tracks the verified face using the same camera as the conversation.
While listening, «Стоп» holds position and «Подивись на мене» resumes tracking.
The robot ignores voice commands while processing or speaking. Keep the
physical servo power cutoff within reach.

## Start

Set the mode once in the project `.env`. The remaining entries show the
robot mode defaults.

```dotenv
AGENT_MODE=robot
AGENT_VOICE_CONFIRMATIONS=0
AGENT_FACE_RECOGNITION=1
AGENT_SPEAKER_VERIFICATION=1
AGENT_OBJECT_RECOGNITION=1
```

On Mac, run this from the project root.

```bash
.venv/bin/python -m robot_agent
```

On Pi the boot service starts the robot automatically. For a foreground
trial, [stop the service first](robot-agent-voice-pi5.md#check-the-camera-and-service)
and run `./scripts/pi.sh run`. Both use the same `.env`.

Wait for the robot to finish speaking before each reply. Allow about half
a second for the echo guard or watch for listening eyes. Audio during
processing and playback is ignored, including «Стоп». If you start too
early, pause and repeat the full phrase when the robot is listening.

Say «Робот». For a new face, wait for the explanation and name prompt.
Say «Юра» once and stay in view. No «Так» or name confirmation is needed.
Say «Стоп» to cancel. Without a clear name and one stable face the robot
cannot create a profile. Once identified, speak normally until goodbye or
the idle timeout. To enroll a voice, ask «Запам’ятай мій голос». Linking a
development account or removing a voice still requires a trusted terminal.

The face check is required. Turning off speaker verification blocks people
who enrolled a voice. Turning off object recognition or omitting the detector
disables object checks. The conversation can continue without YOLO.
The optional `--registered` flag overrides another configured mode for one
run. With `AGENT_MODE=robot` you can omit it. Use `--voice` for a one-off
development session.

Robot mode always runs hands-free and ignores `AGENT_HANDS_FREE` and
`AGENT_VOICE_PROFILES`. Profile listing, creation by command and switching by
voice are disabled.

In robot mode, `AGENT_CAMERA_BACKEND=auto` uses `rpicam-vid` on Raspberry
Pi and OpenCV on Mac and ordinary Linux. Set `opencv` for a USB camera
on Pi or `rpicam` to select the native camera explicitly. Set
`AGENT_CAMERA_INDEX` to a nonnegative index on that backend (default `0`).
The standalone Mac face tool takes its own camera index before the action,
for example `python -m robot_agent.face_cli --camera 1 identify`.

## When the robot asks again

With `AGENT_VOICE_CONFIRMATIONS=0`, a clear request runs once and the robot
reports the result. This includes saving, editing and deleting memories,
starting or resuming a conversation, discarding a draft and requesting a
final summary. A final summary can cost a chat request. When several facts
match, specify which one you mean. A model suggestion alone cannot authorize
a deletion or start the camera check for an object.

Set `AGENT_VOICE_CONFIRMATIONS=1` and restart for separate spoken permission
to upload audio, create a profile and confirm the name. This also restores
the optional voice enrollment offer after face setup and approval prompts
before changes. An enrolled speaker confirms changes with a fresh code.
Text chat and ordinary `--voice` keep their existing behavior.

## Optional cloud recognition

Choose a primary recognizer for Ukrainian face setup and conversation. First
[check the speaker and microphone route](robot-agent-voice-pi5.md#hands-free-audio-routes).
An STT service receives a finished clip from a listening window.
Keep Whisper, Piper and Silero installed.

If you exported the offline trial settings above, open a fresh terminal in
the project root. Exported variables take precedence over `.env`.

For OpenAI, update these entries in `.env` and set `OPENAI_API_KEY` privately.
For ElevenLabs change the provider to `elevenlabs` and supply
`ELEVENLABS_API_KEY`. Leave the model empty to use the default for that
provider. Text chat still needs `OPENAI_MODEL` and `OPENAI_API_KEY`.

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

### Local recognition on both platforms

Whisper runs locally for wake phrases, strict permission to use cloud STT,
protected approvals, voice samples and spoken codes. Both hands-free modes
use `AGENT_WHISPER_MODEL` and `AGENT_STT_LANGUAGE`. If Whisper is already
installed, restart the agent after updating. No additional wake model or
setup command is needed.

Standby uses the same minimum speech duration as conversation. If a quick
«Робот» is missed, say «Робот, котра година?» in one breath. For a private
encounter, use «Робот, тільки локально» and wait for the local cue.

### What the provider hears

1. On Mac run `.venv/bin/python -m robot_agent`. On Pi restart the configured
   service. Say «Робот» and wait. The wake phrase, including any question in
   the same breath, is transcribed locally. To keep this encounter local
   from the start, say «Робот, тільки локально» in one breath and listen
   for the local recognition cue. You can also say «Робот, вимкни хмару».
   The agent can recognize a two-word opt-out if Whisper moves the space
   between the words or misses the qualifier before «локально». This
   recovery applies only to opting out. The wake word is still required.
   If you hear a provider notice instead, wait for standby or switch the
   configured provider to `local` before saying anything private.
2. Before uploading audio, the robot names the service, warns it may keep
   recordings and explains how to turn it off. For a new face the notice
   comes **before the name prompt**. On a returning face, the robot can
   include it in the greeting. If a linked voice needs a longer sample,
   it announces the provider before asking for the first full request.
   That same recording can go directly to the provider after the local
   speaker match. A failed check blocks the upload and personal greeting.
   By default no «Так» is needed. With `AGENT_VOICE_CONFIRMATIONS=1`, the
   robot instead asks for permission locally. Say «Так, я згоден» or
   «Так, я згодна» to allow uploads. A missing or unclear answer keeps STT
   local. An enrolled voice must also match.
3. Eligible recordings go straight to the provider. **Whisper does not run
   first.** This includes your spoken name, other face setup answers and
   ordinary requests. Camera frames, face and voice templates, voice
   enrollment samples, spoken codes and protected action approvals stay
   on the device. The first turn after voice capture also stays local to
   catch late samples. A voice enrollment timeout keeps STT local.
4. Say «Тільки локально» to stop subsequent uploads. At the first name
   prompt in default mode, this lets you give your name locally when the
   robot asks again. During strict face setup it cancels enrollment.
   A fresh command, including «Стоп» or the opt-out itself, can reach the
   provider before the robot knows its meaning. If a short stop is missed
   while listening, try «Стоп, стоп, стоп».
   A fresh wake can enable uploads again. Set
   `AGENT_STT_PROVIDER=local` and restart to keep all recognition local.

Only robot mode uses cloud STT. Check the service's retention policy and
tell everyone in the room before enabling it. Nearby voices can enter a
clip even when only one face is visible. Cancelling profile creation or
ending the conversation cannot recall an upload already sent.

### Fallback and cost

With `AGENT_STT_FALLBACK=local`, Whisper handles an eligible turn if
credentials are missing, the budget is exhausted or the provider fails
or times out. Set `AGENT_STT_DAILY_SECONDS=0` to disable uploads. A
recognized but ambiguous answer needs a fresh reply. The agent never
asks another recognizer to reinterpret a refusal as consent.
Loss of verified access discards the result, including any late response.

Check the foreground diagnostic for route, duration, latency and estimated
cost. The daily limit is shared across providers and profiles in the same
database. It counts attempted audio including pauses and resets on the next
local date. Timeouts and interruptions can still incur charges. Even a
command handled locally can cost one transcription. General chat uses a
separate budget and still requires a connection.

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

Keep `AGENT_VAD_MIN_SPEECH_MS=256` in `.env` for normal listening. If you
previously changed it to 96, restart the Pi service after restoring 256.
On Mac you can test the setting for a single run.

```bash
AGENT_VAD_MIN_SPEECH_MS=256 .venv/bin/python -m robot_agent
```

In the default robot setup **say your name** when asked. A bare «Так» is
not a name. Keep one face in view. Wait about half a second after the
question or watch for `Face setup: listening.` in the terminal. If the
answer is unclear, repeat the name when prompted. Say «Стоп» to cancel.

With `AGENT_VOICE_CONFIRMATIONS=1`, try «Так, я погоджуюся» for profile
creation, give one name and agree to the read-back only if correct.
«Так, я згоден», «Так, я згодна» and a clearly recognized «Так» also work.
A missed or unclear setup answer gets one more attempt at that step.

After a face setup question, choice prompt or strict consent prompt, the
first reply can start after three speech frames (96 ms at the defaults).
An answer that overlaps the prompt or its echo cannot count. Wait for
the [listening cue](robot-agent-voice-pi5.md#6-hands-free-mode).

| What you see or hear | What to try |
| --- | --- |
| `no speech detected` | Check microphone input and try the longer phrase. |
| `possible speaker echo` or `speech started before the prompt ended` | Wait for the listening cue and answer again. Lower speaker volume if this keeps happening. |
| `no words recognized` or `reply timed out` | Answer the current question as soon as listening starts. For a name try «Мене звати Юра». |
| `local transcription failed` | Check the local Whisper setup with `python -m eval.voice_smoke --duplex`. |
| The robot asks you to stay alone in frame | Face the camera in even light and say «Робот» again. Setup starts over. |

These diagnostics omit the transcript, name and audio. The optional
speaker check after face enrollment has its own sample and code checks.

For a microphone-free check, run `python -m eval.voice_smoke --duplex`.
It uses the speech detection settings in `.env.example` and generates
Ukrainian wake phrases and replies with Piper. Check whether Whisper
recognized the address and whether «Робот, тільки локально»
selected local recognition. Review the individual answers and total
classified correctly. Only generated samples appear in this report.
A successful exit allows missed phrases, but a synthetic refusal mistaken
for consent fails the check. This cannot measure your room, microphone
or pronunciation.

## Manual checks

For the first five checks use `AGENT_STT_PROVIDER=local`,
`AGENT_VOICE_CONFIRMATIONS=0` and face checks alone. With an enrolled voice,
«Робот» prompts for a longer phrase before personal access. Try «Робот,
привіт, давай поговоримо» for a greeting. See the
[speaker test cases](local-speaker.md#talk-to-the-robot).

1. **Standby and refusal.** Look at the camera in silence. Expect no greeting.
   Say «Робот» with the camera covered or two faces in view. Expect one
   refusal and a return to standby. Repeat with a clearly unknown face and
   answer «Ні» or stay silent through both attempts. Check `face_cli profiles`
   afterwards. No new user or chat should appear.
2. **New enrollment.** Say «Робот, котра година?» with a single unknown face.
   After the notice, give one name and stay in view for five new face
   samples. Expect no read-back question or voice enrollment offer.
   The original question is discarded. Ask it again without the wake word.
3. **Return.** Say «До побачення», then wake the robot with «Робот» alone.
   Expect one local greeting or a short «Слухаю.» on a quick return.
   The first wake with the preference above gives «Привіт, Юро!». The time
   since the last verified wake survives restart. After another goodbye,
   try «Робот, котра година?» as a known user. Expect the time once, with
   no greeting. Try «Повтори відповідь» while still verified.
4. **Loss.** Ask «Що ти вмієш?». Leave the frame during the reply or
   have another consenting person enter. Playback should stop. The same
   known user can resume by re-verifying within three seconds. Check that
   replay is empty. Repeat with a longer absence or a different known person.
   Expect standby and a new
   wake. Silence for `AGENT_IDLE_SECONDS` also ends the encounter.
5. **Isolation.** Save a harmless fact and listen for the result. After
   goodbye, let a second consenting user wake the robot and ask «Що ти
   пам’ятаєш?». They should hear only their own facts. Return as the first
   user and check again. Neither user should inherit pending approvals,
   replay or drafts from the other.
6. **Optional paid check.** With a configured provider and test data, step
   away while waiting for a chat answer and again during playback. Expect
   no late reply or automatic retry. A completed turn can already be in
   history. Cancellation cannot undo a request sent to the provider.
7. **Optional cloud setup check.** With a consenting speaker and the
   selected provider, expect one disclosure before the name prompt.
   Check the provider diagnostic for the name. Say «Тільки локально» and
   verify the next question stays local for STT.
8. **Strict mode.** Set `AGENT_VOICE_CONFIRMATIONS=1` and restart. Decline
   cloud recognition, then complete profile setup locally. Verify the
   name is read back before saving. Decline a proposed memory change and
   check that nothing was saved.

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

Wake, strict cloud permission, biometric matching and greetings run locally.
When enabled, the speech service can receive face setup replies and
conversational audio and retain them under its own policies. SQLite stores
daily STT counters by provider. Chat can send
transcribed text and selected context to OpenAI. For a related follow-up,
this can include the [recent object category](local-objects.md#what-runs)
during a 15-second window.

### Keeping a conversation across wakes

With the example settings, after 17 saved exchanges the robot sends the
oldest five for a paid summary while you continue talking. The most recent
12 stay available in full when the input allows. A loss of verification
cancels pending work. The next verified conversation can pick up from the
last saved summary. Raw exchanges remain in the same SQLite session.

Set `AGENT_SUMMARY_ON_STANDBY=1` in an existing `.env` to also summarize
on «До побачення» or inactivity. This can take up to eight seconds before
the next wake, plus cancellation cleanup. It allows one additional paid
request if you had new dialogue and at least `AGENT_SUMMARY_AFTER_TURNS`
exchanges remain uncovered. Set it to `0` to keep just rolling and explicit
summaries. Set `AGENT_SUMMARY_AFTER_TURNS=0` to disable all three and
ignore any saved summary. Restart the process after changing settings.

«Підсумуй і вийди» asks for a final summary, speaks the result and quits.
The terminal reports `Summary saved`, `Summary partial`, `Summary skipped`
or `Summary failed` without printing private text. A partial result means
more exchanges remain for a later batch. To inspect recent coverage without
printing any conversations, run this from the checkout with the default path.

```bash
sqlite3 -readonly -header -column robot-agent.sqlite3 \
  'SELECT covered_through, length(text) AS chars, updated_at
   FROM summaries ORDER BY updated_at DESC LIMIT 10;'
```

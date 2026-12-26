# Talk to robot-agent on a MacBook or Raspberry Pi 5

## Pi 5 automatic start

Use 64-bit Raspberry Pi OS on a Pi 5 (4 GB), a normal account with sudo
access and an internet connection for installation. Connect a microphone
and speaker or an echo-cancelling USB speakerphone. For robot mode connect
Camera Module 3 or a USB camera. See [audio connections](pi-audio-connections.md).

### Prepare the Pi

Sign in directly as the account that will run the service. SSH is fine.
Check that the first command reports `arm64` and the second reaches the
user service manager.

```bash
dpkg --print-architecture
systemctl --user show -p Version
```

If you already have this version, start at `cp -n` in the project root.

```bash
sudo apt-get update
sudo apt-get install -y git
git clone https://github.com/iuriifaevskii/robot-agent.git
cd robot-agent
cp -n .env.example .env
nano .env
```

### Configure before installing

The copied example selects robot mode and OpenAI for speech and chat.
Set `OPENAI_API_KEY` once. These settings work with Camera Module 3.
For a **USB camera on the Pi** change `AGENT_CAMERA_BACKEND` to
`opencv`. The index selects a device on the chosen backend.

```dotenv
AGENT_MODE=robot
AGENT_CAMERA_BACKEND=auto
AGENT_CAMERA_INDEX=0
AGENT_STT_PROVIDER=openai
AGENT_STT_LANGUAGE=uk
AGENT_LOCAL_CONTROLS=1
```

For [cloud recognition](registered-voice.md#optional-cloud-recognition),
choose `openai` or `elevenlabs` and set its key before setup. Speech and
chat settings are the same on Pi and Mac. General chat needs `OPENAI_API_KEY`
and `OPENAI_MODEL`. Leave both empty and use `local` for an offline trial.

Use robot mode on a private device with informed participants. By default,
a spoken name can create a profile, a clear request can change stored data
and an enabled speech provider can receive audio after a notice. Set
`AGENT_VOICE_CONFIRMATIONS=1` to require spoken approvals. Leave
`AGENT_MODE` unset or use `voice` for audio only with the development
profile. The Pi service rejects `text` mode.

### Install and reboot

Run setup as the normal Pi user. It starts the service immediately and
enables it at boot. Reboot once to apply device group memberships.

```bash
./scripts/pi.sh setup
sudo reboot
```

Setup installs Python 3.12 in `.venv`, Whisper, Piper, Silero, PipeWire
ALSA support and serial dependencies. It runs a local speech test, grants
audio and dialout access and enables [user lingering](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html).

Robot mode adds headless OpenCV, cryptography, YuNet, SFace and membership
in the `video` group. For `auto` or `rpicam`, setup installs the camera
tools (`rpicam-apps-lite`) if `rpicam-vid` is missing. With the Ukrainian
settings above, setup tries to install Vosk and its default model for both
local and cloud STT. If you set a custom `AGENT_CONTROLS_MODEL` path,
supply the model yourself.

[Speaker verification](local-speaker.md) and [object detection](local-objects.md)
need separate optional models. Stop the Pi service before adding them in the
voice environment. Face checks use the CPU. Hailo-8L integration and physical
Pi validation remain open.

Keep the checkout available at boot. Use Linux paths in `.env`. Setup
preserves settings and sessions. Rerun it after switching to robot mode,
changing installation requirements or a failed download. If a cached model
is corrupt, move that file aside first.

**Optional Arduino Uno.** Upload the [mouth sketch](led-mouth.md#2-flash-the-uno-and-test-tile-order-on-the-mac)
once, connect the Uno to the Pi with a USB data cable and run
`ls -l /dev/serial/by-id/`. Put the full path of the board in
`AGENT_MOUTH_PORT`. Leave it empty for audio only. A late board can join on
the next reply. Opening USB can reset the Uno, so allow two seconds.
For GPIO UART, follow the [separate wiring and port instructions](led-mouth.md).

With two ESP32 boards, see [eyes and mouth on Pi 5](esp32-eyes.md#7-connect-two-esp32-boards-to-pi-5).
Use `AGENT_MOUTH_PORT=/dev/ttyAMA0` and `AGENT_EYES_PORT=/dev/ttyAMA2` after
enabling both overlays. Setup already installs the serial dependencies.
For a third ESP32 on UART4, follow the [two-axis neck guide](esp32-neck.md).
Leave `AGENT_NECK_PORT` empty until you have tested the camera and calibrated
both axes.
`./scripts/pi.sh check` reports access to UART0, UART2 and UART4 without opening them.
The boot service uses the same settings as the foreground run.

### Check the camera and service

After reboot, return to the checkout as the same user. Check service
and audio status. Stop the service before a foreground trial so only one
process uses the microphone and camera.

```bash
./scripts/pi.sh check
systemctl --user stop robot-agent.service
rpicam-vid --list-cameras  # Camera Module 3 only
./scripts/pi.sh run
```

For Camera Module 3 check that the [camera list](https://www.raspberrypi.com/documentation/accessories/camera-software.html#list-cameras)
includes the selected index. If absent, check the camera connection before
testing recognition. With multiple cameras, set `AGENT_CAMERA_INDEX` to the
desired camera number. Use `AGENT_CAMERA_BACKEND=rpicam` to select the native
path explicitly.

1. In robot mode, say «Робот» and look at the camera alone. For a new face,
   listen to the notice, say one name and stay in view. In strict mode
   follow the additional prompts. Try «Котра година?» and «Повтори».
2. Say «До побачення», wake again and check that the same profile returns.
   After another goodbye, cover the camera and wake again. Expect a refusal
   and standby. With cloud STT, try «Робот, тільки локально» in one breath.
   Listen for the local cue. See [manual checks](registered-voice.md#manual-checks).
3. Press **Ctrl+C**, then run `systemctl --user start robot-agent.service`.
   Reboot and leave SSH and the desktop logged out. Say «Робот, котра година?»
   as a known user or in ordinary voice. Check playback and interruption.
   Repeat with the microphone unplugged at boot, then reconnect it.

The Pi launcher forces hands-free mode. Both the foreground run and the
boot service use the same `.env` with no additional mode flags. The service
retries missing audio and process failures every 15 seconds. The microphone
stays open in standby. A voice exit stops listening until the next start or boot.

```bash
systemctl --user restart robot-agent.service  # apply runtime .env changes
systemctl --user stop robot-agent.service     # stop until next boot
systemctl --user disable --now robot-agent.service  # turn off autostart
systemctl --user enable --now robot-agent.service   # restore it
```

If audio goes to HDMI, use `wpctl status` and then `wpctl set-default ID`
for the desired sink and source. Restart the service. Foreground mode
shows transcripts. The service keeps CLI output out of the journal. Check
service events with `journalctl --user -u robot-agent.service -b`.
The smoke test uses generated
audio. Verify physical input and output with the spoken test above.

## Manual setup

Start on a MacBook with its built-in microphone and speakers. After setup, press
Enter, speak Ukrainian, and pause. The terminal shows the recognized text and
the agent's reply. For wake-up and interruption see [hands-free mode](#6-hands-free-mode). The same
command works on 64-bit Raspberry Pi OS. For the optional LED mouth, see
[Uno wiring, Mac USB and Pi 5 UART](led-mouth.md) or [ESP32 wiring](esp32-mouth.md).

## 1. Install the native programs

**MacBook.** In Terminal, run `uname -m` to check your architecture. On a
supported Apple Silicon Mac with Homebrew, use:

```bash
brew install python@3.12 sox whisper.cpp
command -v rec play whisper-cli
```

In **System Settings → Sound**, select the MacBook microphone and speakers.
Allow microphone access for the app hosting the terminal under **Privacy &
Security → Microphone**. If using Cursor's integrated terminal, grant access
to Cursor, or run the first test in Terminal. Reopen the app after changing
permission if recording still fails.

**Intel Mac.** Piper 1.9.0 publishes both x86-64 and arm64 macOS wheels. Use
native Python 3.12, and let pip select a compatible ONNX Runtime wheel. Python,
Homebrew, and native dependencies must support your macOS release. Homebrew
lists Apple Silicon bottles for whisper.cpp. If the formula is unavailable for
your Intel Mac, install the prerequisites with `brew install python@3.12 sox cmake`
and use the CPU build below. A recent OS
with Xcode Command Line Tools is the practical starting point. An Apple Silicon
terminal running under Rosetta can report x86_64; use a native terminal and
interpreter where possible. Check the interpreter with
`python3.12 -c 'import platform; print(platform.machine())'`.

**Raspberry Pi 5.** Use 64-bit Raspberry Pi OS and the project's Python 3.12
interpreter. If the OS provides a different Python, see the venv option
in section 2. Install the native tools and follow the CPU build. The M.2 HAT+
can stay installed. [Pi audio connections](pi-audio-connections.md)

```bash
sudo apt update
sudo apt install build-essential cmake git curl sox libsox-fmt-alsa
```

**CPU build for Pi or an Intel Mac without a Whisper bottle.** Run once, then
keep the build directory and add its bin directory to PATH in any terminal
that starts the agent. This builds only the CLI and the libraries it needs.

```bash
mkdir -p "$HOME/.local/src"
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp.git "$HOME/.local/src/whisper.cpp"
cmake -S "$HOME/.local/src/whisper.cpp" -B "$HOME/.local/src/whisper.cpp/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build "$HOME/.local/src/whisper.cpp/build" --config Release --target whisper-cli -j 2
export PATH="$HOME/.local/src/whisper.cpp/build/bin:$PATH"
whisper-cli --help
```

[whisper.cpp](https://github.com/ggml-org/whisper.cpp) · [Homebrew formula](https://formulae.brew.sh/formula/whisper.cpp) · [SoX](https://formulae.brew.sh/formula/sox) · [Piper wheels](https://pypi.org/project/piper-tts/1.9.0/#files)

## 2. Install Python packages and download the two models

Run from the repository root. Use your existing project venv if you have one.
The voice requirements add Piper. The text CLI only needs `requirements.txt`.

On a fresh Pi where `python3.12` is missing, one option is to install `pipx`
with `sudo apt install pipx`, then run
`pipx run --spec uv uv venv --python 3.12 --seed .venv` from the repo root.
This creates a venv with Python 3.12 and pip. Continue with the activation line
of the block below. [Python versions in uv](https://docs.astral.sh/uv/concepts/python-versions/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-voice.txt
mkdir -p .voice-models
curl --fail --location --retry 3 --output .voice-models/ggml-base.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
python -m piper_tts.download_voices --data-dir .voice-models uk_UA-ukrainian_tts-medium
```

Whisper `base` is multilingual. English-only models ending in `.en.bin` cannot
transcribe Ukrainian. Piper needs both `uk_UA-ukrainian_tts-medium.onnx` and
`uk_UA-ukrainian_tts-medium.onnx.json` in the same directory. Download the models
once per machine. For the first offline test, the defaults below work without
editing any configuration files.

| Setting | Default | Purpose |
| --- | --- | --- |
| `AGENT_WHISPER_MODEL` | `.voice-models/ggml-base.bin` | Local whisper.cpp model path |
| `AGENT_STT_LANGUAGE` | `uk` | Language for the selected speech recognizer |
| `AGENT_PIPER_MODEL` | `.voice-models/uk_UA-ukrainian_tts-medium.onnx` | Local TTS voice path |
| `AGENT_REPLY_LANGUAGE` | `uk` | Existing language setting for the chat model |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | Operator configuration | Required for ordinary conversational answers |

Use a matching STT language, chat language and Piper voice when changing
languages. The recommended Ukrainian Piper model includes Lada, Mykyta and
Tetiana. The agent uses its default speaker, Lada. The model's alphabet
contains lowercase Ukrainian letters. The adapter prepares a spoken copy of
capitalized words and reads digit strings one digit at a time, preserving leading
zeros. SQLite keeps the original text. The spoken clock uses full number words.
Latin abbreviations can sound incomplete with this voice. [Whisper model files](https://huggingface.co/ggerganov/whisper.cpp/tree/main) · [Ukrainian voice files](https://huggingface.co/rhasspy/piper-voices/tree/main/uk/uk_UA/ukrainian_tts/medium) · [Listen to voice samples](https://huggingface.co/rhasspy/piper-voices/tree/main/uk/uk_UA/ukrainian_tts/medium/samples)

## 3. Run the first conversation

1. **Check the engines for free.** From the repository root run
   `python -m eval.voice_smoke`. It uses the default model paths, synthesizes
   a known Ukrainian phrase, converts it to mono 16 kHz audio, and transcribes
   it back. It uses temporary files, without a microphone, speakers or OpenAI.
2. **Check your real microphone and speakers for free.** Run
   `python -m robot_agent --voice`. Press Enter, say **«Котра година?»** and
   pause. The recognized phrase is displayed. This exact Ukrainian question
   gets a spoken local-clock answer and creates no paid request or saved turn.
   You can leave OpenAI unconfigured for this test. If the transcription is
   different, read the line printed after `You:` and try again.
3. **Try your existing agent.** Set `OPENAI_API_KEY` and `OPENAI_MODEL` in your
   environment or project `.env` and restart. You can copy `.env.example` to
   `.env` if one does not exist. Say **«У п'ятницю їду до Львова»**, then start
   the next turn and ask **«До якого міста я їду?»**. Both turns use the same
   selected session and configured usage limits. To isolate the trial, set
   `AGENT_DB_PATH` to a separate local SQLite path before starting.
4. Type `/replay` to speak the most recent answer again in this voice process.
   Replay can recover from a disconnected speaker or interrupted playback. It
   does not call the chat model or append another turn. Type `/exit` to quit.
   You can also speak requests directly. See the [voice tool list](../ARCHITECTURE.md#voice-tool-policy).

## 4. What happens during one Enter-mode turn

| Stage | Operation |
| --- | --- |
| Capture | Enter starts SoX on the default input. It stops after about 1.2 seconds of quiet following speech or after 15 seconds of input. Ctrl+C cancels capture. |
| Transcribe | whisper.cpp reads a local mono PCM16 WAV at 16 kHz. Silence, an empty transcript, and standalone non-speech markers give the microphone back to the user. |
| Answer | The explicit time question reads the local clock. Ordinary transcribed text goes through the same chat operation used by the terminal. The application supplies user and session identity. A spoken slash command does not execute. |
| Save | SQLite stores each completed chat turn once. A model-selected voice action retains the paired call and proposal status with private text removed. The terminal prints the reply before synthesis. Drafts, summaries and budgets follow existing chat configuration. |
| Speak | Piper synthesizes the reply locally. SoX plays the WAV by default. With the optional serial mouth, the playback device clock also drives the LEDs. Playback finishes before the next recording starts. Failed output leaves the text available. Temporary audio and STT output are cleaned up on normal completion, cancellation and handled failures. |

Enter mode keeps raw audio on the machine and uses free local speech
recognition and synthesis. Only [robot mode](registered-voice.md#optional-cloud-recognition)
supports paid transcription during face setup and conversation. General
conversation still uses the paid text provider, which receives the transcript
and relevant text context. In Enter mode each utterance starts the speech
models afresh. Measure this startup cost on
the Pi before keeping them in memory. The optional mouth follows only reply playback. Hailo, a wake word and continuously listening
to the room are independent of the push-to-talk prototype.

## 5. Troubleshooting and measuring readiness

- **Recording failed or stayed silent.** Check microphone permission, the
  selected default input, mute and input level. Speak near the mic and away
  from the Pi fan. The silence detector uses a 1% amplitude threshold.
  On the Pi, `arecord -l` and `aplay -l` list capture and playback devices
  when `alsa-utils` is installed. Select the USB device as the OS default.
- **Isolate a bad input or output.** In a temporary directory, run
  `rec -q -c 1 -r 16000 -b 16 mic-test.wav trim 0 5` and then
  `play mic-test.wav`. You should hear your own voice. You can transcribe the
  same file with `whisper-cli -m /absolute/path/to/ggml-base.bin -l uk -f mic-test.wav`.
  Delete this manually made diagnostic file when finished.
- **Piper setup failed.** Activate the venv, check `python -m pip show piper-tts`
  and confirm both voice files exist. Use `python -m piper_tts -m /absolute/path/to/voice.onnx -f reply.wav -- 'привіт!'`
  and `play reply.wav` to check synthesis separately from playback. A successful
  file-only smoke test verifies the engines; physical audio still depends on the
  selected device.
- **Measure on each machine.** Try ten short phrases including a name, a
  number and a city, then silence and fan noise. Record transcription errors,
  mic distance, end-of-speech to first audible reply, and the time spent in STT,
  the chat provider and TTS. Use the same recordings to compare multilingual
  `tiny` and `base`. The first practical milestone is two related spoken turns
  with context, understandable Ukrainian output, and no recording of the robot's
  own reply.

## 6. Hands-free mode

First check the ordinary Enter mode in section 3. The following mode keeps the
microphone open, including during model generation, synthesis and playback.
It requires simultaneous mono PCM16 input and output at 16 kHz. Start at a
moderate volume on Mac. On Raspberry Pi OS install `libportaudio2` and use a
full-duplex device or compatible default input and output.

From the project root with the existing venv active, install the optional
packages and the pinned [Silero VAD](https://github.com/snakers4/silero-vad)
ONNX model once. The Python wrapper runs on CPU without Torch.

```bash
python -m pip install -r requirements-duplex.txt
mkdir -p .voice-models
curl -fL --retry 3 -o .voice-models/silero_vad.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4/src/silero_vad/data/silero_vad.onnx
python -m eval.voice_smoke --duplex
```

For Ukrainian [local controls](registered-voice.md#use-a-small-ukrainian-recognizer-for-local-controls)
on Mac or a manual Pi install, run `bash scripts/setup-controls.sh` once
from the project root. Then launch ordinary hands-free voice.

```bash
AGENT_HANDS_FREE=1 python -m robot_agent --voice
```

The serial mouth still needs `requirements-mouth.txt` and `AGENT_MOUTH_PORT`.
For a private, offline trial, leave both provider variables empty and point
`AGENT_DB_PATH` to a spare local database. Use Ctrl+C to release the microphone.
Restart with `AGENT_HANDS_FREE=0` to recover Enter mode.

| Setting | Default | Effect |
| --- | --- | --- |
| `AGENT_HANDS_FREE` | `0` | Set to `1` for wake-up, follow-ups and natural interruption. |
| `AGENT_LOCAL_CONTROLS` | `1` | Use installed Ukrainian controls for wake and playback in both hands-free modes. Set to `0` to disable. |
| `AGENT_WAKE_WORDS` | `Robot,Робот,Робут,Роботе` | Comma-separated addresses matched only at the start of the transcript. Your list replaces the defaults. |
| `AGENT_IDLE_SECONDS` | `30` | Active listening timeout in seconds, from 3 to 600. |
| `AGENT_VAD_MODEL` | `.voice-models/silero_vad.onnx` | Local 16 kHz Silero model. |
| `AGENT_VAD_THRESHOLD` | `0.5` | Speech probability threshold, strictly between 0 and 1. |
| `AGENT_VAD_MIN_SPEECH_MS` | `256` | Continuous speech to start a normal turn, from 32 to 1000 ms. Lower values make short background sounds more likely to cancel ongoing work. |
| `AGENT_VAD_PRE_ROLL_MS` | `256` | Audio kept before onset, from 0 to 1000 ms. |
| `AGENT_VAD_SILENCE_MS` | `600` | Silence to finish one phrase, from 100 to 3000 ms. |
| `AGENT_VOICE_PROFILES` | `0` | Set to `1` only for trusted local development. Enables profile listing, creation and switching. |

The table lists defaults for missing settings. The speaker profile in
`.env.example` uses a 0.60 threshold, 550 ms silence and 320 ms each for
onset and pre-roll. With local controls loaded,
four strong 32 ms frames (128 ms) in standby can qualify
for a wake check. During playback an isolated burst can be checked locally
for «Стоп» while the reply continues. Missing or disabled controls leave
full local clips to Whisper and disable these short checks.
After updating an existing installation, run `bash scripts/setup-controls.sh`
once and restart the agent. Setup uses the default Ukrainian Piper model
to [build stop references](registered-voice.md#use-a-small-ukrainian-recognizer-for-local-controls)
on either platform. This checks individual words during playback only.

A normal interruption still needs at least eight consecutive frames with a
Silero score of at least 0.75 to pause playback. Higher configured values
still apply. A sustained noise that resembles speech can trigger a pause.
A completed prompt for a choice, face setup or voice consent opens a
[short reply window](registered-voice.md#if-the-robot-misses-так).

Durations round up to whole 32 ms frames. Each clip is capped at about 15
seconds including pre-roll and the closing pause. If the buffer fills before
the pause, the robot discards the whole clip, waits for silence and asks for a
shorter request. The local wake check uses CPU even for unrelated speech.
The application drops non-addressed standby text without logging or
submitting it. It shows a hint without the transcript. After wake-up, others
within earshot can issue commands or cause paid text requests. Wake-up and confirmation do not verify identity.

### Try it

These checks use ordinary `--voice`. In [robot mode](registered-voice.md#when-the-robot-asks-again)
a clear request saves or deletes a fact immediately by default. Use
`AGENT_VOICE_CONFIRMATIONS=1` to test approval prompts in robot mode.

1. Say «Робот» and wait for «Слухаю», then «Котра година?». Try «Робот, котра
   година?» without a pause. Follow up with «Повтори» without pressing Enter.
2. Say «Що ти вмієш?» and interrupt the reply with «Котра година?». The first
   reply and mouth should stop before transcription finishes. Say «Повтори»
   and interrupt again with a single «Стоп». Expect silence and continued
   listening. If missed, try «Робот, стоп» or «Стоп, стоп, стоп».
3. Say «Запам’ятай, що я люблю чай». Let the robot read it back, then say «Так».
   «Так, збережи» also works, and «Ні, чорний чай» corrects the fact. Say «Що ти
   пам'ятаєш?», then «Забудь про чай». Try «Ні» first. For changes
   wait until the whole prompt finishes. Approval expires after ten seconds.
   Lists number up to five choices for one minute. A selection needs a separate
   confirmation. See [all commands](../ARCHITECTURE.md#voice-tool-policy).
4. Say «До побачення». The robot says once that you need to call it again.
   Unaddressed speech should now be ignored. Wake again,
   then say «Заверши програму». This closes the process. Plain exit and standby
   do not request a summary.
5. With a configured model, try a paraphrase such as «Можеш занотувати, що я
   люблю чай?». Direct shortcuts work offline. Other phrasing uses the ordinary
   budgeted agent request with extra tool definitions. Local control prompts
   are Ukrainian. A completed model exchange stays saved if playback is cut
   short. A cancelled generation may still be billed.

6. Disconnect the network with `AGENT_SAVE_FAILED_INPUT=1` and ask a question.
   The robot should say that it kept your words. Try «Прочитай чернетку», then
   reconnect and say «Спробуй ще раз».
7. Ask for something slow. After 4 seconds expect one «Дай мені секунду».
   Speak over it to replace the request.

### Hands-free audio routes

Start with `AGENT_AUDIO_AEC=local` on Mac and Pi. The built-in filter
aligns the microphone with recent speaker output and adapts to early room
reflections. Leave both audio device names empty for the system defaults.
Test at normal volume.
Move the mic away from the speaker and isolate it from enclosure vibrations.
For a Pi with separate speakers, follow the [PipeWire AEC setup](pi-audio-connections.md).

To compare a USB speakerphone with its own echo canceller, list devices
with `python -m sounddevice`. Use the full input and output names without
the index, arrows, host API or channel counts. Both directions must support
mono 16 kHz. Example names below must match your device.

```dotenv
AGENT_AUDIO_AEC=device
AGENT_AUDIO_INPUT_DEVICE=USB Speakerphone
AGENT_AUDIO_OUTPUT_DEVICE=USB Speakerphone
```

With `AGENT_MODE=robot`, restart with `.venv/bin/python -m robot_agent` or use hands-free
`--voice` without a camera. Use one echo canceller. Selecting `device` on
an ordinary microphone bypasses the local filter even if the device does
no processing. To revert, select `local` and clear both names. The named
routes apply only to hands-free modes. Enter mode uses the SoX defaults.

### Device acceptance

On Mac first, then on the 4 GB Pi with its fan, microphone and speaker, run
20 speaker-only replies including prompts. Repeat with a fan and clicks.
Expect zero pauses or wake-ups from playback alone. Interrupt another ten
replies with «Стоп» and ten with a new question at the same volume and
distance. In robot mode, overlapping audio can stop playback but cannot
authorize an action. Wait for the listening cue and repeat the question
if necessary. Check the first word and one action per request. On exit compare
`AudioStats` counts across routes. A suspected echo can include a person
speaking during playback. A false pause is audible even when playback resumes.
Record median and worst time to silence for intentional interruptions. Include interruptions during generation,
synthesis and replay. In ordinary voice and strict robot mode, start a yes
just before a confirmation prompt ends, then try an unrelated question in
place of yes. Neither should save the fact.
After an interrupted reply, restart and check that completed turns appear
once and that rejected facts stay out of context. During generation press
Ctrl+C and verify microphone release. Record false wakes, self-triggered turns,
missed first words, latency from speech onset to silence, peak RAM and CPU.
Check mouth stop, device loss and Ctrl+C. Compare headphones against speakers.
Reverberation, clipping and high-latency Bluetooth devices may still cause
short pauses in a reply. After three false pauses the robot reports too much
echo and suppresses further pauses for that reply. The local short stop
check stays available when enabled. Lower the speaker
volume or move the mic before retesting. Keep Enter mode for
devices that fail this check. Automated simulations do not validate acoustics.

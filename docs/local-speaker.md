# Verify a speaker locally on Mac

A face selects one profile. If that profile has a voice reference,
robot mode checks the speaker before opening a chat and on each new
request or confirmation. There is no search through other people's voices.
A profile without a voice reference keeps the existing face checks.

**Enroll alone in a quiet room.** Before the first voice check, someone
outside the frame could speak while your face is visible. A single camera
and microphone cannot prove who is speaking. Recordings can pass the
check. Keep sensitive actions behind separate authorization.

## Set up and enroll

Complete the [registered voice setup](registered-voice.md#set-up) in Python
3.12. Set `AGENT_MODE=robot` in `.env` and keep
`AGENT_SPEAKER_VERIFICATION=1` (the default). From the repository root,
install the speaker models once in the same environment as the voice agent.
Skip the setup script if the models are already installed.

```bash
source .venv/bin/activate
bash scripts/setup-speaker.sh
python -m robot_agent
```

Setup installs sherpa-onnx, downloads two ONNX models to `.voice-models`
and checks their SHA-256 digests. It opens the models without recording
audio. A missing model leaves face-only profiles usable. Disabling speaker
verification blocks profiles that already require a voice match.

### Enroll during a conversation

Complete [face setup](registered-voice.md#manual-checks) first. The default
robot setup waits for your request. Say «Робот, запам’ятай мій голос» at
wake or «Зареєструй мій голос» during a conversation. The verified face
selects the profile. You never have to say an ID.

1. Listen to the notice about storing an encrypted voice template on this
   device. By default, the robot goes directly to the sample prompts.
   With `AGENT_VOICE_CONFIRMATIONS=1`, it also offers enrollment once after
   creating a face profile and asks for separate permission. Say «Так,
   погоджуюся» to proceed or «Ні» to keep face checks alone.
2. Repeat each of the three Ukrainian sentences aloud. Wait for the
   robot to finish each prompt, then pause half a second before speaking
   to avoid the echo window. Keep your face in view.
3. Repeat «Підтверджую код» and the three fresh digits you hear. The
   voice must match the samples. After success, the very next request
   in this conversation requires a voice match.

Try «Стоп» partway through setup, let a prompt time out or give a wrong
code. No voice reference should be saved. Losing the face match or
capturing inconsistent samples also cancels enrollment. After a successful
attempt, try the [checks below](#talk-to-the-robot) in the same session
and again after a fresh wake.

With [cloud recognition](registered-voice.md#optional-cloud-recognition)
enabled, a request to start enrollment during conversation can reach the
speech provider after notice. Voice setup answers, samples and code stay
local. The first turn after voice capture stays local to catch late samples.
If enrollment times out, recognition stays local for the encounter.
Whisper uses temporary files.
The agent keeps no audio recordings or enrollment transcripts in history,
drafts, memory or replay. SQLite stores one encrypted reference using the
[existing local key](local-faces.md#what-stays-on-the-device). Ordinary
conversation never retrains or replaces it.

### Optional terminal enrollment

An operator can still enroll a consenting person with the agent and camera
preview stopped. Use the same `AGENT_DB_PATH`. Replace `local-user` with
the exact profile ID from the first command.

```bash
python -m robot_agent.face_cli profiles
python -m robot_agent.speaker_cli enroll --user-id local-user
```

1. Ask for separate permission to store a voice template. Type `YES` only
   with the speaker's agreement. Any other answer cancels before sampling.
2. Stay alone in view of the camera. The face must match the requested ID.
   For a different camera use `AGENT_CAMERA_INDEX` or put `--camera 1`
   before `enroll`.
3. Read each of the three Ukrainian sentences after it appears. Speak
   naturally and pause between prompts. A timeout, inconsistent samples or
   loss of the verified face cancels enrollment. Retry in a quiet room.

The terminal tool opens no chat session.

## Talk to the robot

Continue in the same conversation or start robot mode with
`.venv/bin/python -m robot_agent`. For a local trial without paid calls, run
`export AGENT_STT_PROVIDER=local OPENAI_API_KEY='' OPENAI_MODEL=''` first.
[Optional cloud transcription](registered-voice.md#optional-cloud-recognition)
starts after a notice by default. Say the wake word, wait for the notice,
then ask a full question. The same clip supplies speaker evidence locally
before the selected provider transcribes it. With strict confirmations
the first request stays local until the separate permission step.

| Try | Expected behavior for an enrolled voice |
| --- | --- |
| Say «Робот» alone. | A neutral prompt asks for a longer phrase. No personal greeting or chat yet. |
| Say «Робот, привіт, давай поговоримо» in one breath. | A successful face and voice check allows the local greeting. |
| Ask «Робот, скажи, яка зараз година, будь ласка?» | A clear match lets the agent answer the request once. |
| Say «Запам’ятай, що я люблю чай». | After speaker verification the robot saves the fact and reports the result by default. |
| With `AGENT_VOICE_CONFIRMATIONS=1`, request a harmless memory change. Repeat «Підтверджую код» followed by the three digits you just heard. | The voice must match and the digits must be correct. A fixed «Так» or a different code cancels the proposal. |
| Have another consenting person speak outside the frame, then try speaking together. | Expect no command, approval or saved turn from an uncertain clip. Record any false acceptance. |
| Say «Стоп» while the robot is listening. | A stop can be accepted without speaker verification. During playback the robot ignores speech. |

For example, if the robot says 372, answer «Підтверджую код три сім два».
Say the digits separately. In strict mode each change gets a new random prompt.
This makes an old approval harder to reuse. An external recording can still
match a regular request or a repeated code.

Aim for a few seconds of clear speech. The trial requires at least 1.2 seconds
of confident speech from one speaker in a clip of at most 10 seconds.
Wait half a second after playback before answering to avoid the echo window.
After a failed speaker check, start again with a fresh wake. A missing model,
unreadable template or incompatible version blocks access for an enrolled
profile. Check the model installation and the local key before trying again.

## Remove or replace a reference

Removal requires a trusted terminal. Stop the agent and confirm the exact
profile ID with `python -m robot_agent.face_cli profiles` first.

```bash
python -m robot_agent.speaker_cli forget --user-id local-user
```

Check the ID and confirm with `YES`. Restart and check that the same face can
still open its profile without the additional voice check. To replace the
reference, enroll again with fresh consent. **Removing a face with
`face_cli forget` removes both references.** Profile history and facts remain.
Old backups can still contain previous encrypted references.

## Measure accuracy and cost

Run either check separately from the agent. Both use the local speech models.
Neither needs a chat database or an OpenAI key.

```bash
python -m eval.speaker_eval --synthetic
```

This uses two Piper voices without opening the microphone. It exercises the
models on synthetic speech, overlap, a wake word and a replay of the anchor.
Use this to check installation. Its counts cannot estimate household accuracy.

For a live check, obtain permission from **both** participants, including
permission to test playback of an owner recording from another device.
Keep that recording private. Run the following only with their agreement.

```bash
python -m eval.speaker_eval --consent --rounds 3
```

The live check uses the default microphone and Silero VAD. Read three distinct
enrollment sentences, then follow each prompt. The reference exists only for
this run. The JSON report gives the fraction of bystander trials accepted
(`far`) and owner trials rejected (`frr`). Inspect overlap, short wake and
playback acceptances separately. Three rounds give a quick check. Repeat with
more trials, new sentences and different distances before judging reliability.

Report the device, room conditions, number of trials, pipeline, elapsed and
CPU time per check and peak process RSS. Timing excludes capture, synthesis
and enrollment. Peak RSS covers the evaluation process. Measure the complete
voice and camera workload separately on Mac and Raspberry Pi 5 (4 GB).
The speaker models use CPU inference with one thread per model. This trial
does not measure Hailo-8L performance.

## Models and attribution

- [WeSpeaker VoxCeleb ResNet34 LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM),
  trained by the WeSpeaker project on VoxCeleb2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The [k2-fsa ONNX export](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)
  includes metadata for the sherpa-onnx feature extractor.
- [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0),
  [ONNX Community export](https://huggingface.co/onnx-community/pyannote-segmentation-3.0),
  MIT. It checks for speaker changes and possible overlap within a clip.

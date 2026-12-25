# Verify a speaker locally on Mac

A face selects one profile. If that profile has a voice reference,
`--registered` checks the speaker before opening a chat and on each new
request or confirmation. There is no search through other people's voices.
A profile without a voice reference keeps the existing face checks.

**Use test data in a private room.** The checks can reject the owner or
accept someone else. A recording of the owner can pass. Local echo detection
helps with the robot's own output. It cannot establish liveness or reliably
detect external playback. Keep sensitive actions behind separate authorization.

## Set up and enroll

Complete the [registered voice setup](registered-voice.md#set-up) in Python
3.12 and [link a face](registered-voice.md#choose-the-profile) first. Stop the
agent and camera preview. From the repository root, use the same environment
and `AGENT_DB_PATH` as the agent.

```bash
source .venv/bin/activate
bash scripts/setup-speaker.sh
python -m robot_agent.face_cli profiles
```

Setup installs the pinned sherpa-onnx package and downloads two ONNX models
into `.voice-models`. It checks their SHA-256 digests and opens the models
without recording audio. Subsequent verification runs locally.

In a trusted terminal, replace `local-user` below with the exact ID from
`profiles`. Use `local-user` only for an explicitly linked development account.

```bash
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

The three samples stay in memory. SQLite stores one encrypted, versioned
reference using the [existing local key](local-faces.md#what-stays-on-the-device).
The agent never updates it from conversations. Enrollment opens no session.
Voice references and match scores stay out of prompts and transcripts.

## Talk to the robot

```bash
python -m robot_agent --registered
```

No extra flag is needed. For a local trial without paid chat, export
`OPENAI_API_KEY=''` and `OPENAI_MODEL=''` in the same shell before starting.

| Try | Expected behavior for an enrolled voice |
| --- | --- |
| Say «Робот» alone. | A neutral prompt asks for a longer phrase. No personal greeting or chat yet. |
| Say «Робот, привіт, давай поговоримо» in one breath. | A successful face and voice check allows the local greeting. |
| Ask «Робот, скажи, яка зараз година, будь ласка?» | A clear match lets the agent answer the request once. |
| Request a harmless memory change. Wait for the prompt, then repeat «Підтверджую код» followed by the three digits you just heard. | The voice must match and the digits must be correct. A fixed «Так» or a different code cancels the proposal. |
| Have another consenting person speak outside the frame, then try speaking together. | Expect no command, approval or saved turn from an uncertain clip. Record any false acceptance. |
| Say «Стоп» during playback. | Local stop remains available without speaker verification. |

For example, if the robot says 372, answer «Підтверджую код три сім два».
Say the digits separately. Each proposed change gets a new random prompt.
This makes an old approval harder to reuse. An external recording can still
match a regular request or a repeated code.

Aim for a few seconds of clear speech. The trial requires at least 1.2 seconds
of confident speech from one speaker in a clip of at most 10 seconds.
Wait half a second after playback before answering to avoid the echo window.
After a failed speaker check, start again with a fresh wake. A missing model,
unreadable template or incompatible version blocks access for an enrolled
profile. Check the model installation and the local key before trying again.

## Remove or replace a reference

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

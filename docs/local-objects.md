# Ask about one object on Mac

Start with [working registered voice](registered-voice.md). Use an enrolled
profile, good light and a single visible face. Close the preview. From the
repository root, use the same Python environment as the voice agent.

```bash
source .venv/bin/activate
bash scripts/setup-objects.sh
python -m robot_agent --registered
```

The setup command needs internet access once for the two ONNX files. It
checks their SHA-256 digests and runs a blank image through the actual
CPU models without opening a camera. Check both sets of timings. If a
frame takes 750 ms or more, close other CPU-heavy applications and run
setup again. A warning for pose alone still allows testing «Що це?».
The measurement excludes camera, audio and face checks. Registered voice already supplies
OpenCV, NumPy and ONNX Runtime. Weights stay in the ignored
`.vision-models` directory. To test without any paid chat requests, start
the last command with `OPENAI_API_KEY='' OPENAI_MODEL=''` in the same shell.

## Try it

| Say | What to do | Expected result |
| --- | --- | --- |
| «Робот, скажи, будь ласка, що це?» | Hold one item still below your face, near the center. Keep the whole item in view. | A tentative category such as «Схоже, це чашка.» or a request for a clearer view. |
| «Скажи, будь ласка, що в мене в руці?» | Keep your face, elbow, wrist and a single item visible. As the movement cue finishes, move your hand and the item together slowly sideways by about one tenth of the frame. Keep your face still. | The item must move with the wrist of the verified person. A stationary object on a table is insufficient. |
| «А зараз, подивись ще раз, будь ласка» | Within 15 seconds, show another item in the same way. For a hand question, follow the new cue. | A new observation using the previous question type. |
| «Стоп» | Interrupt the cue, processing or answer. | Pending speech and the old result are dropped. Ask again explicitly. |

With only face checks, shorter phrases include «Робот, що це?», «Що я
тримаю?» and «А зараз?». With [voice enrollment](local-speaker.md), use the
longer versions so each utterance includes enough clear speech. A short or
uncertain clip can end the encounter. This is intentional. If your face is
too small for verification, move closer and hold the item below your chin.
A second face pauses the whole interaction. If a short sound could be
«Стоп» or speaker echo right after the cue, the robot drops the observation
and listens. Ask again after the room is quiet.

**Supported categories** include an umbrella, handbag, sports ball, bottle,
wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange,
carrot, mouse, remote, keyboard, phone, book, scissors, teddy bear and
toothbrush. See the [COCO label map](../robot_agent/yolo.py). The output is
a category guess. An unsupported item may be missed or misclassified. The
robot cannot prove a grasp or tell a brand, model or owner from these boxes.

## What runs

- The examples in the table run locally. Nothing runs in standby. The first
  question loads the detector into memory. Only a hand question loads the
  pose model. The same models can be reused while the process runs.
- A supported paraphrase such as «Можеш визначити, що я тримаю?» can use
  an ordinary paid text request with conversation context when configured.
  The provider may propose a single check or ask for clarification. The app
  chooses the question type from the original speech. With no provider
  configuration this phrase is handled locally. Unrecognized phrases still
  follow normal chat routing.
- Each observation uses three fresh, unmirrored frames from the existing
  face camera. Each frame must finish processing within 750 ms. A single
  worker gets 3.5 seconds, with a fresh window after the spoken motion cue.
  Slow work can cause a refusal. No second camera, frame backlog, automatic
  retry or movement command is involved.
- Only the previous question type survives briefly. Another turn, loss of
  identity, interruption or a new session clears it. «Повтори» cannot replay
  a visual answer. A second question always needs new images. Images,
  coordinates and the local answer stay out of prompts, logs, chat history
  and saved facts. A successful text tool proposal can appear in history.

## Validation

Try an empty wrist beside a stationary cup, a partly hidden object, two
items and a laptop in the background. Expect a clarification when evidence
conflicts. During a request, cover the camera or have a second consenting
person join. Check that no late label plays after recovery. Try a normal
voice command with either model missing. Registered conversation should
still work.

CI runs synthetic decisions and real CPU inference on a blank input.
This checks wiring and decoding. For #110, compare the same consented
scenes on Mac and the physical Pi against registered voice alone. Report
correct answers, abstentions, wrong-person selections, p50/p95 latency,
peak memory, CPU, dropped audio, stop latency and gaps between face checks.
Publish only aggregate measurements.

The sources are the [YOLOv8s detector][detector] and [YOLOv8s Pose][pose]
from Hailo Model Zoo v2.20.0. Both upstream entries list AGPL-3.0. Weights
are downloaded separately. The [Pi plan](../ARCHITECTURE.md#on-demand-object-questions-110)
uses the corresponding Hailo-8L HEFs. This installer covers ONNX CPU only.
No Hailo acceleration, physical Pi results or live accuracy claims are
included.

[detector]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/yolov8s.yaml
[pose]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/yolov8s_pose.yaml

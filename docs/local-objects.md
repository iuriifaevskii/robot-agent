# Ask about one object on Mac

Start with [working registered voice](registered-voice.md). Use an enrolled
profile, good light and a single visible face. Close the preview. From the
repository root, use the same Python environment as the voice agent.
Set `AGENT_MODE=robot` in `.env` and leave `AGENT_OBJECT_RECOGNITION=1`.

```bash
source .venv/bin/activate
bash scripts/setup-objects.sh
python -m robot_agent
```

The setup command needs internet access once for the two ONNX files. It
checks their SHA-256 digests and runs a blank image through the actual
CPU models without opening a camera. Check both sets of timings. If a
frame takes 750 ms or more, close other CPU-heavy applications and run
setup again. A warning for pose alone still allows testing «Що це?».
The measurement excludes camera, audio and face checks. Registered voice already supplies
OpenCV, NumPy and ONNX Runtime. Weights stay in the ignored
`.vision-models` directory. For a fully local speech and object trial, run
`AGENT_STT_PROVIDER=local OPENAI_API_KEY='' OPENAI_MODEL='' python -m robot_agent`.

## Try it

| Say | What to do | Expected result |
| --- | --- | --- |
| «Робот, скажи, будь ласка, що це?» | Hold one item still below your face, near the center. Keep the whole item in view. | A tentative category such as «Схоже, це чашка.» or a request for a clearer view. |
| «Скажи, будь ласка, що в мене в руці?» | Keep your face, elbow, wrist and a single item visible. As the movement cue finishes, move your hand and the item together slowly sideways by about one tenth of the frame. Keep your face still. | The item must move with the wrist of the verified person. A stationary object on a table is insufficient. |
| «А зараз, подивись ще раз, будь ласка» | Within 15 seconds, show another item in the same way. For a hand question, follow the new cue. | A new observation using the previous question type. |
| «Стоп» | Wait until the robot is listening. | Clear the old result and hold the optional neck. |

With only face checks, shorter phrases include «Робот, що це?», «Що я
тримаю?» and «А зараз?». With [voice enrollment](local-speaker.md), use the
longer versions so each utterance includes enough clear speech. A short or
uncertain clip can end the encounter. This is intentional. If your face is
too small for verification, move closer and hold the item below your chin.
A second face pauses the whole interaction. Speech during the movement
cue, processing or answer does not cancel the observation. Wait for the
listening cue before asking another question.

**Supported categories** include an umbrella, handbag, sports ball, bottle,
wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange,
carrot, mouse, remote, keyboard, phone, book, scissors, teddy bear and
toothbrush. See the [COCO label map](../robot_agent/yolo.py). The output is
a category guess. An unsupported item may be missed or misclassified. The
robot cannot prove a grasp or tell a brand, model or owner from these boxes.

## Try a conversation

With the chat provider configured, wake once and try these turns. They
exercise tool choice, a follow-up and an explicit request to save a fact.

1. Say «Робот, дивись, що я купив сьогодні» while showing a phone in the
   center. Wait for the tentative category or a request for a clearer view.
2. Ask «А як ним користуватися?» within 15 seconds. The agent can use the
   tentative category without running the detector again.
3. Say «Запам’ятай, що я купив iPhone». Listen for the result. With
   `AGENT_VOICE_CONFIRMATIONS=1`, the robot asks before saving and requests
   a fresh spoken code for an enrolled voice. Declining leaves memory unchanged.

«Розкажи про те, що я тримаю» starts one fresh hand check. On success
the usual chat model can discuss the tentative label in the same turn.
Without chat configuration, the local observation is the answer. An
ambiguous hand check ends locally without sending a guess.

Also try «Вгадай, що я тобі приніс» with one item, then «А зараз?» with a
different one. Ordinary news like «Я сьогодні купив телефон» should not
start a check. Quoting an example or saying «Не дивись» should not start
one either. A model suggestion alone cannot start an observation. Make
the request explicit. In strict mode the robot can ask «Подивитися на
предмет зараз?» and wait for approval.

## What runs

- Object detection runs locally. With [cloud recognition](registered-voice.md#optional-cloud-recognition)
  enabled, the speech provider can receive the spoken question after notice.
  No object check runs in standby. The first question loads the detector
  into memory. Only a hand question loads the pose model. The same models
  can be reused while the process runs.
- The usual budgeted text request can select vision alongside other
  enabled voice tools. Some clear requests work offline. A supported
  paraphrase like «Можеш визначити, що я тримаю?» can only propose a
  check or clarification. The application chooses the observation type
  from the original speech. A generated description cannot supply a local
  detection.
- Each observation uses three fresh, unmirrored frames from the existing
  face camera. Each frame must finish processing within 750 ms. A single
  worker gets 3.5 seconds, with a fresh window after the spoken motion cue.
  Slow work can cause a refusal. There is no second camera or automatic retry.
  The [neck](esp32-neck.md) holds still for all three frames and then
  resumes following only a freshly verified face when tracking is enabled.
  With the [eye firmware](esp32-eyes.md), either kind of successful check
  can briefly direct both pupils toward the item. The direction expires
  750 ms after the last frame was captured, or earlier on loss of access.
  A label alone cannot direct the eyes. The robot takes no extra frames
  for this effect. If the item is outside the frame, bring it into view.
- For 15 seconds, the question type and one tentative category can stay
  in RAM for the same speaker and session. A related question may send
  the category as text to OpenAI with the usual conversation context.
  Text replies using this temporary context stay out of history, summaries
  and replay. The original detector reply, frames and positions stay local.
  Another observation replaces the earlier category. Uncertainty, a stop
  command, an unrelated turn or a change of owner clears it.
  No detection saves a fact. Explicit requests follow the current
  [memory rules](registered-voice.md#when-the-robot-asks-again).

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
peak memory, CPU, dropped audio, return to listening and gaps between face checks.
Publish only aggregate measurements.

The sources are the [YOLOv8s detector][detector] and [YOLOv8s Pose][pose]
from Hailo Model Zoo v2.20.0. Both upstream entries list AGPL-3.0. Weights
are downloaded separately. The [Pi plan](../ARCHITECTURE.md#on-demand-object-questions-110)
uses the corresponding Hailo-8L HEFs. This installer covers ONNX CPU only.
No Hailo acceleration, physical Pi results or live accuracy claims are
included.

[detector]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/yolov8s.yaml
[pose]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/hailo_model_zoo/cfg/networks/yolov8s_pose.yaml

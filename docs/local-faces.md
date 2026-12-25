# Test local face matching on a Mac

Use this diagnostic from a trusted terminal, with the person's permission.
It reports one match without opening a chat session, listening for speech or
selecting a profile for the voice agent. It does not prevent another person
from using the existing development CLI. A photo or replay may fool the
camera. Keep sensitive actions behind independent authorization.

## Try your current profile

Close the camera preview first. From the repository root with Python 3.12,
run setup again even if you already installed the first preview.

```bash
bash scripts/setup-camera.sh
.venv-camera/bin/python -m robot_agent.face_cli profiles
.venv-camera/bin/python -m robot_agent.face_cli enroll --user-id local-user
.venv-camera/bin/python -m robot_agent.face_cli identify
```

1. Check the ID in `profiles`. Use `local-user` only if that is the profile
   you intend to link. An existing display name such as `Local user` stays
   unchanged. If you have no profile yet, use `enroll --new` below.
2. Confirm the specific person and profile with `YES` in the terminal.
   Keep everyone else out of view. In good light, face the camera until
   the box appears, focus the window and press **Space** to start enrollment.
   Hold still for five samples. **Q**, **Esc**, closing the window or Ctrl+C
   cancels the capture. See [camera permissions](mac-camera.md).
3. Run `identify` again in a new process. Look at the camera. A consistent
   match shows the stored name and ID once. Unknown or uncertain results
   return a local error. There is no anonymous conversation.
4. Try a second consenting person. Before enrolling them, check that they
   do not match you. After enrollment, test each person separately, then
   both in view together. Expect the two-person capture to stop without
   choosing anyone. Try a changed light source and a brief occlusion.

Use an exact ID from the profile list to remove a reference. The example
below removes the link to the original profile only after confirmation.

```bash
.venv-camera/bin/python -m robot_agent.face_cli enroll --new
.venv-camera/bin/python -m robot_agent.face_cli forget --user-id local-user
```

A name typed for a new user never links an existing account. There is no
automatic replacement or background learning. To change an existing link,
remove it and deliberately enroll again.

**Database selection.** Global flags come before the command. For example,
use `--camera 1 identify` for an external camera. The database order is
`--db`, exported `AGENT_DB_PATH`, the project `.env`, then `robot-agent.sqlite3`.
Only `enroll --new` can start a missing database. For a separate experiment,
put `--db ./trial.sqlite3` before every command, starting with `enroll --new`.

## What stays on the device

The one-time installer downloads OpenCV, Python dependencies and model files.
The checks use local CPU inference. The camera stores no images or recordings.
It retains one encrypted, versioned reference per enrolled profile in SQLite
until removal. Enrollment creates the profile and link in a single transaction.
Removing a face also removes its optional [voice reference](local-speaker.md).
The profile, chats and memories stay intact. Older database backups
may still contain the previous encrypted records.

The local account owns `~/.robot-agent/faces.key` (file mode 600, directory
mode 700). Keep it private and separate from the database. Never commit or
upload either one. Encryption covers both biometric templates, with distinct associated data.
Anyone able to
run commands as this OS user can access both the key and the database.
Losing the key, changing the model pipeline or moving the database to a new
machine without the key prevents matching. From a trusted terminal, remove
incompatible links with `forget` before enrolling again. Do not delete a key
used by another database.

## Measure before enabling personal access

For an optional offline comparison, provide local JPEG or PNG files outside
the checkout. Use one direct subdirectory per consenting person and at least
two people with several distinct pictures each. Include different days,
distances and lighting conditions. Include only one person per picture.
Use at most 64 images, each at most 10 MiB and 12 megapixels.

```bash
.venv-camera/bin/python -m eval.face_eval /absolute/private/test-set --consent
```

This reads existing files in memory. It writes no images, templates, names
or file paths. The terminal report includes usable and rejected image counts,
same-person and different-person cosine distributions, pairwise false accepts
and rejects, inference latency and process peak RSS. Missing comparison groups
produce null rates and a nonzero exit code. Excluded inputs matter when
interpreting the result. This measures individual pairs. The live five-frame
rule and the separation between candidate profiles need separate live tests.
Do not publish private samples or use the same examples to tune and validate.

## Which models can share references?

| Component | Mac CPU baseline | Candidate for Pi 5 and Hailo-8L |
| --- | --- | --- |
| Detection | [YuNet 2023mar][yunet], MIT | [SCRFD 2.5g][scrfd], 640×640 |
| Representation | [SFace 2021dec][sface], Apache-2.0, 128 components | [ArcFace MobileFaceNet][arc], 512 components |
| Input | Unmirrored BGR, longest edge up to 640, five YuNet landmarks, OpenCV 112×112 alignment | Separate alignment and preprocessing contract to validate on Pi |
| Matching | L2-normalized vectors and cosine similarity | Independent calibration and fresh enrollment required |

Setup checks both SHA-256 digests against the pinned OpenCV Zoo release.
The Mac detector runs at 0.8. For a sample, require detection score ≥0.9,
a fully visible face of at least 80×80 pixels, aligned mean grayscale
35–225 and Laplacian variance ≥40. Capture five samples at least 200 ms
apart within a 30-second window. Require all pairwise scores ≥0.55 and store
the normalized mean. Reject a potential duplicate when any sample or its
mean scores ≥0.50 against an existing reference. For identification, each
sample must choose the same owner at ≥0.50 with a lead of ≥0.08 over the
next profile. These are **experimental** gates. The [OpenCV example][opencv]
uses 0.363 on LFW. Neither that value nor these starting values establish a
safe threshold for this room.

The [Hailo-8L catalog][arc] confirms available compiled artifacts, not the
accuracy or runtime cost of this workload. Check runtime versions and the
[pretrained weight terms][terms] before deploying. Keep Mac and Pi references
separate unless the exact same validated pipeline runs on both. An alternative
to measure is the same CPU baseline on the Pi. No automatic model fallback,
cloud inference or Pi driver is part of this diagnostic.

Record hardware, runtime versions, sample and rejection counts, aggregate
errors, latency and peak memory on each device. Compare identical examples
and measure again alongside voice on the 4 GB Pi. CI checks actual model
loading and CPU inference on synthetic inputs. Real-person accuracy and Pi
measurements are still open.

[yunet]: https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet
[sface]: https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface
[opencv]: https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html
[scrfd]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/docs/public_models/HAILO8L/HAILO8L_face_detection.rst
[arc]: https://github.com/hailo-ai/hailo_model_zoo/blob/v2.20.0/docs/public_models/HAILO8L/HAILO8L_face_recognition.rst
[terms]: https://github.com/deepinsight/insightface#license

# Local camera preview on macOS

For opt-in enrollment and identification, see [local faces](local-faces.md).

Try face detection and tracking without starting the agent. You need Python 3.12
(`brew install python@3.12` if missing), a Mac desktop and a camera.
Run these commands from the repository root.

```bash
bash scripts/setup-camera.sh
.venv-camera/bin/python -m robot_agent.camera
```

Setup creates an isolated `.venv-camera`, installs desktop OpenCV and downloads
[YuNet from OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet).
It also prepares SFace for the separate local matching tool. It verifies
both model checksums and runs inference on a blank image before replacing
the cached models. Only setup needs internet. On subsequent runs
use the second command alone. No API key, microphone, Pi drivers or changes to
your existing voice environment are needed.

Allow camera access for the launching application when macOS asks. If denied,
open **System Settings → Privacy & Security → Camera**, enable Terminal or your
IDE, quit that app and reopen it. Close other apps using the camera.
To try another camera, run `.venv-camera/bin/python -m robot_agent.camera --camera 1`.
If the model is missing or damaged, repeat setup.

## What to try

1. Start with an empty view. Expect `IDLE` and zero faces. Look at the camera in
   good light. After three consecutive single-face detections, expect a green
   box and `TRACKING`. Move slowly. The number should stay with the box.
2. Ask another person to enter from the side without crossing your face.
   Their box should be gray. Press **R** with both faces visible. Expect
   `MULTIPLE` without a green box. Let just one person remain in view.
3. Briefly cover the selected face. A short miss can show `MISSING` without
   drawing a stale box. Leave while the other person stays. Expect `LOST`
   after 0.75 seconds. Competing overlapping boxes can yield `UNCERTAIN`.
   After either state, press **R** or leave the view empty for a full second.
4. Press **Q**, **Esc**, close the window or press Ctrl+C in the terminal.
   Reopen immediately to check camera release. Repeat in different lighting.
   Record the Mac model, measured FPS and any missed detections or ID changes.
   Keep frames and personal information out of reports.

The mirrored preview limits the longest edge to 640 pixels and runs detection
at most 15 times a second. FPS measures processed frames. Only recent box
coordinates and timing stay in memory. No images or biometric references are saved.

**A green box is a visual target only.** Two people moving through the same
position can look identical to this tracker. It cannot recognize a person,
tell who spoke or protect a profile. With your existing voice setup you can
run `.venv/bin/python -m robot_agent --voice` in another terminal to observe
combined load. The voice agent still uses its usual profile and API settings
independently of the preview.

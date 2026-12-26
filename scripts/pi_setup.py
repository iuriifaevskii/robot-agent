"""Give the Pi installer only fixed choices. Never source .env in a shell."""

import os
from pathlib import Path

from dotenv import load_dotenv

from robot_agent.local_controls import DEFAULT_CONTROLS


def setup_plan() -> str:
    load_dotenv(".env")
    mode = os.getenv("AGENT_MODE", "voice").strip().lower()
    if mode == "voice":
        return "voice"
    if mode != "robot":
        raise SystemExit("Set AGENT_MODE to voice or robot on the Pi.")
    camera = os.getenv("AGENT_CAMERA_BACKEND", "auto").strip().lower()
    if camera not in {"auto", "opencv", "rpicam"}:
        raise SystemExit("Choose auto, opencv or rpicam for AGENT_CAMERA_BACKEND.")
    language = os.getenv("AGENT_STT_LANGUAGE", "").strip().lower() or "uk"
    enabled = os.getenv("AGENT_LOCAL_CONTROLS", "1").strip()
    if enabled not in {"0", "1"}:
        raise SystemExit("Set AGENT_LOCAL_CONTROLS to 0 or 1.")
    controls = "none"
    if enabled == "1" and language == "uk":
        model = Path(os.getenv("AGENT_CONTROLS_MODEL") or DEFAULT_CONTROLS)
        controls = "default" if model == DEFAULT_CONTROLS else "custom"
    return f"robot {camera} {controls}"


if __name__ == "__main__":
    print(setup_plan())

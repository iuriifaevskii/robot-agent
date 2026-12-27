"""Give the Pi installer only fixed choices. Never source .env in a shell."""

import os

from dotenv import load_dotenv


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
    return f"robot {camera}"


if __name__ == "__main__":
    print(setup_plan())

"""Validate the configured Pi audio route without starting another recorder."""

import sys

from dotenv import load_dotenv

from robot_agent.cli import _audio_environment, _audio_route
from robot_agent.pipewire import check_pair
from robot_agent.voice import VoiceError


def check_audio(pid: int):
    load_dotenv(".env")
    route = _audio_route()
    with _audio_environment(route):
        import sounddevice as audio

        route.check(audio)
        if route.aec == "pipewire":
            if pid <= 0:
                raise VoiceError("Start robot-agent.service to verify its audio links.")
            check_pair(route.input_device, route.output_device, service_pid=pid)
            print("WebRTC pair and service capture verified. Speak to test playback.")
        else:
            print(f"Audio route checked ({route.aec}).")


if __name__ == "__main__":
    try:
        check_audio(int(sys.argv[1]))
    except (ImportError, OSError, VoiceError) as exc:
        sys.exit(f"Audio check failed. {exc} See docs/pi-audio-connections.md.")

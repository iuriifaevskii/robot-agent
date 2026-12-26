"""Explicit hands-free device selection. Keep PortAudio optional."""

import os
from dataclasses import dataclass

from robot_agent.voice import SAMPLE_RATE, VoiceError


def _device(audio, name: str, direction: str) -> int | None:
    if not name:
        return None
    # PortAudio indices change after a reboot. sounddevice's string lookup
    # also accepts substrings, which could silently select a different mic.
    matches = [
        entry["index"]
        for entry in audio.query_devices()
        if entry["name"] == name and entry[f"max_{direction}_channels"] > 0
    ]
    if len(matches) != 1:
        raise VoiceError(
            f"Expected one {direction} device named {name!r}, found {len(matches)}. "
            "Run python -m sounddevice and check the exact names."
        )
    return matches[0]


def _silence(out, _frames, _timing, _status):
    out[:] = bytes(len(out))


@dataclass(frozen=True)
class AudioRoute:
    aec: str = "local"
    input_device: str = ""
    output_device: str = ""

    def __post_init__(self) -> None:
        if self.aec not in {"local", "device", "pipewire"}:
            raise VoiceError("AGENT_AUDIO_AEC must be local, device or pipewire.")
        if self.aec != "local" and not (self.input_device and self.output_device):
            raise VoiceError(
                "Set both AGENT_AUDIO_INPUT_DEVICE and AGENT_AUDIO_OUTPUT_DEVICE "
                "for external echo cancellation."
            )

    def check(self, audio) -> int | None:
        """Resolve the pair before recording. Never reroute on a failed check."""
        try:
            mic, speaker = self.input_device, self.output_device
            if self.aec == "pipewire":
                from robot_agent.pipewire import check_pair

                check_pair(mic, speaker)
                mic = speaker = "pulse"
            source = _device(audio, mic, "input")
            sink = _device(audio, speaker, "output")
            if source is not None:
                audio.check_input_settings(
                    device=source, samplerate=SAMPLE_RATE, channels=1, dtype="int16"
                )
            if sink is not None:
                audio.check_output_settings(
                    device=sink, samplerate=SAMPLE_RATE, channels=1, dtype="int16"
                )
        except (audio.PortAudioError, ValueError) as exc:
            raise VoiceError(
                f"Audio pair unavailable. Check mono 16 kHz support. {exc}"
            ) from exc
        return source

    def verify_streams(self, audio) -> None:
        """Check real Pulse links with a silent probe before accepting input."""
        if self.aec == "pipewire":
            from robot_agent.pipewire import check_pair

            with audio.RawOutputStream(
                device=_device(audio, "pulse", "output"),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                latency="low",
                callback=_silence,
            ):
                check_pair(self.input_device, self.output_device, capture=True)

    def output(self, audio) -> int | None:
        if self.aec == "pipewire":
            from robot_agent.pipewire import check_pair

            check_pair(self.input_device, self.output_device, service_pid=os.getpid())
            return _device(audio, "pulse", "output")
        return _device(audio, self.output_device, "output")

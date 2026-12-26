"""Inspect a PipeWire echo-cancel pair outside the sounddevice callbacks."""

import json
import os
import subprocess
import time

from robot_agent.voice import VoiceError


def _snapshot() -> list[dict]:
    try:
        result = subprocess.run(
            ["pw-dump"], capture_output=True, check=True, timeout=2
        )
        objects = json.loads(result.stdout)
        if isinstance(objects, list):
            return objects
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    raise VoiceError("Cannot read pw-dump. Check the user PipeWire service.")


class _Graph:
    def __init__(self, objects):
        self.nodes = {}
        self.clients = {}
        self.links = set()
        for item in objects:
            info = item.get("info") or {}
            props = info.get("props") or {}
            match item["type"]:
                case "PipeWire:Interface:Node":
                    self.nodes[item["id"]] = props
                case "PipeWire:Interface:Client":
                    self.clients[str(item["id"])] = props
                case "PipeWire:Interface:Link" if info["state"] in ("active", "paused"):
                    self.links.add((info["output-node-id"], info["input-node-id"]))

    def node(self, name, kind):
        ids = [
            number
            for number, props in self.nodes.items()
            if props.get("node.name") == name and props.get("media.class") == kind
        ]
        if not name or len(ids) != 1:
            raise VoiceError(
                f"Missing or ambiguous PipeWire {kind} {name!r}. "
                "Check wpctl status -n and 80-robot-aec.conf."
            )
        return ids[0]

    def linked(self, stream, target, recording):
        peers = (
            {out for out, inp in self.links if inp == stream}
            if recording
            else {inp for out, inp in self.links if out == stream}
        )
        if peers != {target}:
            name = self.nodes[target]["node.name"]
            raise VoiceError(
                f"Missing or misrouted PipeWire link to {name}. "
                "Check pw-link -l and restart the agent."
            )

    def pair(self, source, sink):
        mic = self.node(source, "Audio/Source")
        speaker = self.node(sink, "Audio/Sink")
        capture = self.node("robot_aec_capture", "Stream/Input/Audio")
        playback = self.node("robot_aec_playback", "Stream/Output/Audio")
        members = (mic, speaker, capture, playback)
        groups = {self.nodes[n].get("node.group") for n in members}
        if len(groups) != 1 or None in groups:
            raise VoiceError("Use the same PipeWire echo-cancel module for both ends.")
        for stream, kind in ((capture, "Audio/Source"), (playback, "Audio/Sink")):
            target = self.node(self.nodes[stream].get("target.object"), kind)
            if target in members:
                raise VoiceError("Choose physical targets in 80-robot-aec.conf.")
            self.linked(stream, target, stream == capture)
        return mic, speaker

    def process(self, pid, mic, speaker, probe):
        found = set()
        for stream, props in self.nodes.items():
            client = self.clients.get(str(props.get("client.id")), {})
            owner = props.get(
                "application.process.id", client.get("application.process.id")
            )
            if str(owner) != str(pid):
                continue
            kind = props.get("media.class")
            if kind == "Stream/Input/Audio":
                self.linked(stream, mic, True)
            elif kind == "Stream/Output/Audio":
                self.linked(stream, speaker, False)
            found.add(kind)
        if "Stream/Input/Audio" not in found or (
            probe and "Stream/Output/Audio" not in found
        ):
            raise VoiceError(
                "Cannot verify the robot's live PipeWire streams. "
                "Check pipewire-pulse, libasound2-plugins and wpctl status."
            )


def check_pair(
    source: str, sink: str, *, capture: bool = False, service_pid: int = 0
) -> None:
    """Check physical links, then the silent startup probe or live service streams."""
    for attempt in range(3):
        graph = _Graph(_snapshot())
        mic, speaker = graph.pair(source, sink)
        if not capture and not service_pid:
            return
        try:
            graph.process(service_pid or os.getpid(), mic, speaker, capture)
            return
        except VoiceError:
            if attempt == 2:
                raise
            time.sleep(0.05)

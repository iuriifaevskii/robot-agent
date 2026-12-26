"""The Pi must use both halves of its configured echo-cancel route."""

import json
import os
import unittest
from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import patch

from robot_agent.pipewire import check_pair
from robot_agent.voice import VoiceError

SOURCE, SINK = "robot_aec_source", "robot_aec_sink"


def node(number, kind, name, **props):
    return {
        "id": number,
        "type": "PipeWire:Interface:Node",
        "info": {"props": {"node.name": name, "media.class": kind, **props}},
    }


def link(src, dst):
    return {
        "type": "PipeWire:Interface:Link",
        "info": {"output-node-id": src, "input-node-id": dst, "state": "active"},
    }


def graph():
    group = {"node.group": "echo-cancel-1-2"}
    mic = group | {"target.object": "usb-mic"}
    speaker = group | {"target.object": "usb-dac"}
    return [
        node(1, "Audio/Source", "usb-mic"),
        node(2, "Audio/Sink", "usb-dac"),
        node(3, "Stream/Input/Audio", "robot_aec_capture", **mic),
        node(4, "Stream/Output/Audio", "robot_aec_playback", **speaker),
        node(5, "Audio/Source", SOURCE, **group),
        node(6, "Audio/Sink", SINK, **group),
        link(1, 3),
        link(4, 2),
        node(7, "Stream/Input/Audio", "record", **{"client.id": 9}),
        node(8, "Stream/Output/Audio", "play", **{"client.id": 9}),
        {
            "type": "PipeWire:Interface:Client",
            "id": 9,
            "info": {"props": {"application.process.id": str(os.getpid())}},
        },
        link(5, 7),
        link(8, 6),
    ]


class PipeWireTests(unittest.TestCase):
    def setUp(self):
        self.objects = graph()
        self.run = self.enterContext(patch("robot_agent.pipewire.subprocess.run"))
        self.run.side_effect = lambda *a, **kw: CompletedProcess(
            a, 0, json.dumps(self.objects)
        )
        self.enterContext(patch("robot_agent.pipewire.time.sleep"))

    def test_probe_checks_both_links_and_accepts_idle_service_afterward(self):
        check_pair(SOURCE, SINK, capture=True)
        self.objects.pop()
        del self.objects[9]  # no output stream exists while the robot is idle
        check_pair(SOURCE, SINK, service_pid=os.getpid())
        with self.assertRaises(VoiceError):
            check_pair(SOURCE, SINK, capture=True)
        with self.assertRaises(VoiceError):
            check_pair(SOURCE, SINK, service_pid=os.getpid() + 1)

    def test_a_misdirected_stream_or_extra_live_link_is_rejected(self):
        for bad_link in (link(8, 2), link(1, 7)):
            with self.subTest(bad_link=bad_link), self.assertRaises(VoiceError):
                self.objects = [*graph(), bad_link]
                check_pair(SOURCE, SINK, capture=True)

    def test_missing_device_or_link_and_unrelated_source_fail_closed(self):
        for index in (0, 1, 4, 5, 6, 7):
            with self.subTest(index=index), self.assertRaises(VoiceError):
                self.objects = graph()
                del self.objects[index]
                check_pair(SOURCE, SINK)
        self.objects = graph()
        self.objects[4]["info"]["props"]["node.group"] = "other"
        with self.assertRaises(VoiceError):
            check_pair(SOURCE, SINK)

    def test_no_fallback_when_pipewire_cannot_be_checked(self):
        for error in (FileNotFoundError(), TimeoutExpired("pw-dump", 2)):
            self.run.side_effect = error
            with self.assertRaisesRegex(VoiceError, "pw-dump"):
                check_pair(SOURCE, SINK)

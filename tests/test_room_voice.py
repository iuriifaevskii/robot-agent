"""Replies played into a simulated room, where the microphone hears the speaker."""

from queue import Empty
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robot_agent import detection, duplex, mouth, speaker_enrollment, voice, voice_loop
from robot_agent.audio_routing import AudioRoute
from robot_agent.commands import Conversation
from robot_agent.detection import FRAME, Detection
from robot_agent.duplex import Capture, DuplexVoice
from robot_agent.eyes import Eye
from robot_agent.voice import SAMPLE_RATE
from robot_agent.voice_loop import (
    COMMAND_PROMPT,
    DEFAULT_WAKE,
    VoiceLoop,
    local_only,
    wake_prompt,
)
from robot_agent.voice_tools import shortcut

LATENCY = 0.02
WINDOW = 400


class RoomSim:
    """One virtual clock drives the speaker, the air and the microphone."""

    CallbackStop = type("CallbackStop", (Exception,), {})
    CallbackAbort = type("CallbackAbort", (Exception,), {})
    PortAudioError = type("PortAudioError", (Exception,), {})

    def __init__(self, gain=0.4, reverb=0.2, seconds=40, *, external=False):
        self.route = duplex.DEFAULT_ROUTE
        if external:
            self.route = AudioRoute("device", "USB", "USB")
        self.now = 1.0
        self.rng = np.random.default_rng(7)
        self.air = np.zeros(seconds * SAMPLE_RATE)
        self.near = np.zeros(seconds * SAMPLE_RATE)
        taps = int(reverb * SAMPLE_RATE)
        tail = self.rng.normal(size=taps) * np.exp(-6.9 * np.arange(taps) / taps)
        self.echo = (
            gain * np.r_[1.0, tail / np.sqrt(tail @ tail)] if gain else np.zeros(1)
        )
        self.capture = None
        self.stream = None
        self.next_mic = self.now + FRAME / SAMPLE_RATE
        self.next_out = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        end = self.now + seconds
        while True:
            playing = self.stream is not None and self.stream.active
            due = min(self.next_mic, self.next_out) if playing else self.next_mic
            if due > end:
                self.now = end
                return
            self.now = due
            if playing and due == self.next_out:
                self._render()
            else:
                self._record()

    def _render(self):
        out = bytearray(2 * WINDOW)
        timing = SimpleNamespace(
            currentTime=self.now, outputBufferDacTime=self.now + LATENCY
        )
        self.next_out += WINDOW / SAMPLE_RATE
        start = round((self.now + LATENCY) * SAMPLE_RATE)
        try:
            self.stream.callback(out, WINDOW, timing, None)
        except (self.CallbackStop, self.CallbackAbort):
            self.stream.active = False
        samples = np.frombuffer(bytes(out), "<i2")
        self.air[start : start + WINDOW] = samples
        self.stream.played.extend(samples.tolist())

    def _record(self):
        end = round(self.now * SAMPLE_RATE)
        start = end - FRAME
        source = self.air[max(0, start - self.echo.size + 1) : end]
        heard = np.convolve(source, self.echo)[source.size - FRAME : source.size]
        heard = heard + self.near[start:end]
        pcm = heard.clip(-32768, 32767).astype("<i2").tobytes()
        self.capture.process(start / SAMPLE_RATE, pcm)
        self.next_mic += FRAME / SAMPLE_RATE

    def talk(self, at, seconds, level=5000):
        start, size = round(at * SAMPLE_RATE), round(seconds * SAMPLE_RATE)
        self.near[start : start + size] = self.rng.normal(size=size) * level

    def query_devices(self):
        return [{"index": 1, "name": "USB", "max_output_channels": 1}]

    def RawOutputStream(self, callback, **_settings):
        sim = self

        class Stream:
            active = False
            latency = LATENCY

            @property
            def time(self):
                return sim.now

            def start(self):
                self.active = True
                sim.next_out = sim.now

            def stop(self):
                self.active = False

            abort = close = stop

        self.stream = Stream()
        self.stream.callback = callback
        self.stream.played = []
        return self.stream

    def queue(self, maxsize=0):
        """A queue whose waiting time passes in the room."""
        sim, items = self, []

        def put(item):
            assert not maxsize or len(items) < maxsize
            items.append(item)

        def get(timeout):
            if not items:
                sim.sleep(timeout)
            if not items:
                raise Empty
            return items.pop(0)

        return SimpleNamespace(
            put=put, put_nowait=put, get=get, empty=lambda: not items
        )


def loud(audio):
    return float(np.sqrt(np.mean(audio * audio)) > 0.02)


def build(monkeypatch, sim, score=loud, engine=None, *, config=None):
    monkeypatch.setattr(duplex, "Queue", sim.queue)
    for module in (duplex, detection, mouth):
        monkeypatch.setattr(module, "time", sim)
    sim.capture = Capture(config or Detection(), score, sim.route)
    sim.packets = []
    return DuplexVoice(
        engine or Mock(),
        sim.capture,
        SimpleNamespace(connected=True, send=sim.packets.append),
        Mock(),
    )


def reply(sim, seconds=3.0):
    """Speech-like syllables: noise bursts separated by short gaps."""
    size = round(seconds * SAMPLE_RATE)
    pcm = sim.rng.normal(size=size) * 5000
    pcm *= np.sin(np.arange(size) * np.pi / 4000) ** 2
    pcm = pcm.clip(-32768, 32767).astype("<i2")
    data = memoryview(pcm.tobytes())
    levels = [100] * -(-size // WINDOW)
    return pcm.tolist(), mouth._Clip(data, 1, SAMPLE_RATE, WINDOW, levels)


def assert_played_once(sim, pcm):
    assert sim.stream.played[: len(pcm)] == pcm
    assert not any(sim.stream.played[len(pcm) :])


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("minimum_ms", [96, 256, 320])
def test_playback_and_replay_ignore_even_sustained_speech(
    monkeypatch, external, minimum_ms
):
    sim = RoomSim(external=external)
    room = build(
        monkeypatch,
        sim,
        score=lambda audio: float(audio.any()),
        config=Detection(minimum_ms=minimum_ms),
    )
    remote = Mock(return_value="Запам'ятай це")
    room.check_stop = Mock()
    expressions = []
    room.eyes = expressions.append
    pcm, clip = reply(sim, 6)
    for _ in range(2):
        sim.talk(sim.now + 0.2, 0.064)
        sim.talk(sim.now + 0.6, 0.16)
        sim.talk(sim.now + 1.2, 1.2)
        sim.talk(sim.now + 5.8, 0.16)
        room.play(clip, sim)
        assert_played_once(sim, pcm)
        assert sim.packets[-1] == mouth.STOP
        assert room.listen(1, COMMAND_PROMPT, recognize=remote) == ""
    assert expressions == [Eye.SPEAKING, Eye.LISTENING] * 2
    assert sim.packets.count(mouth.STOP) == 2
    assert sim.capture.stats.clips == 0
    remote.assert_not_called()
    room.check_stop.assert_not_called()
    room.engine.transcribe_pcm.assert_not_called()


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("start", [-0.25, 0.05, 0.26])
def test_overlapping_yes_never_reaches_consent_or_the_next_sample(
    monkeypatch, external, start
):
    sim = RoomSim(gain=0, external=external)
    room = build(monkeypatch, sim, config=Detection(minimum_ms=320))
    room.engine.transcribe_pcm.return_value = "Так."
    _, clip = reply(sim)
    sim.talk(sim.now + 3 + start, 1.0)
    room.play(clip, sim)
    end = sim.now
    sim.talk(end + 2.2, 0.192)
    with sim.capture.short_reply(end):
        assert room.listen_for_check(4, single=True) == "Так."
    sample = room.take_sample()
    assert sim.capture.received >= end + 2.1
    assert room.take_sample() is None
    assert len(sample) < SAMPLE_RATE * 2 * 1.5
    room.engine.transcribe_pcm.assert_called_once_with(sample)
    assert room.listen(1) == ""


@pytest.mark.parametrize("offset", [-1, 0])
def test_one_quiet_frame_at_the_boundary_cannot_split_a_reply(monkeypatch, offset):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    room.engine.transcribe_pcm.return_value = "Так."
    sim.talk(sim.now, 1.0)
    sim.sleep(0.25)
    # The frame in flight started too early. Drop it or the one just after it.
    gap = round(sim.next_mic * SAMPLE_RATE) + offset * FRAME
    sim.near[gap : gap + FRAME] = 0
    fresh = sim.now + 1.8
    sim.talk(fresh, 0.192)
    with sim.capture.short_reply(sim.now):
        assert room.listen(3) == "Так."
    assert sim.capture.received >= fresh - FRAME / SAMPLE_RATE
    room.engine.transcribe_pcm.assert_called_once()


def test_processing_and_recognition_do_not_queue_a_second_turn(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    for offset in range(8):
        sim.talk(sim.now + offset * 1.5, 0.8)
    sim.sleep(12)
    assert not sim.capture.cancelled()
    assert sim.capture.stats.clips == 0

    def recognize(_pcm):
        sim.talk(sim.now + 0.1, 0.8)
        sim.sleep(2)
        assert not sim.capture.cancelled()
        return "Котра година?"

    remote = Mock(side_effect=recognize)
    sim.talk(sim.now + 0.3, 0.8)
    assert room.listen(3, COMMAND_PROMPT, recognize=remote) == "Котра година?"
    assert room.listen(2, COMMAND_PROMPT, recognize=remote) == ""
    remote.assert_called_once()
    assert sim.capture.stats.clips == 1
    assert not sim.capture.failed.is_set()


def test_fresh_stop_still_reaches_the_neck_while_listening(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    room.engine.transcribe_pcm.return_value = "Стоп"
    room.check_stop = Mock()
    sim.talk(sim.now + 0.2, 0.5)
    assert room.listen(2) == "Стоп"
    room.check_stop.assert_called_once_with("Стоп")
    room.engine.transcribe_pcm.assert_called_once()


def test_short_answers_still_reach_choices_and_separate_voice_consent(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    monkeypatch.setattr(voice_loop, "time", sim)
    monkeypatch.setattr(speaker_enrollment, "monotonic", sim.monotonic)
    room.speak = lambda _: sim.talk(sim.now + 0.5, 0.192)
    room.engine.transcribe_pcm.side_effect = ["Так.", "Так, погоджуюся."]
    limits = SimpleNamespace(cancelled=sim.capture.cancelled)
    dialog = Mock(spec=Conversation, limits=limits, chat=Mock())
    loop = VoiceLoop(room, dialog, Mock())
    assert loop.ask("Зберегти факт?") == "Так."
    setup = speaker_enrollment.Enrollment(room, Mock(), 10)
    assert setup.consents()
    assert room.take_sample() is None
    sim.talk(sim.now + 0.2, 0.160)
    assert room.listen(1.2) == ""
    assert room.engine.transcribe_pcm.call_count == 2


def test_only_a_direct_opt_out_disables_cloud():
    for text in ("Робот, локально", "Лише локально", "Без хмари", "Вимкни хмару"):
        assert local_only(text, DEFAULT_WAKE)
    assert local_only("кілька локально", DEFAULT_WAKE)
    assert local_only("Робот, вимкних мару.", DEFAULT_WAKE)
    assert not local_only("Робот, вимкних мару?", DEFAULT_WAKE)
    assert not local_only("Робот, вимкни фару.", DEFAULT_WAKE)
    assert not local_only("Працюєш локально?", DEFAULT_WAKE)
    assert not local_only("Що працює локально?", DEFAULT_WAKE)


def test_repeated_stop_stays_local():
    for text in ("Стоп, стоп, стоп!", "Стоп-стоп-стоп!", "Стій!"):
        assert shortcut(text).name == "stop_speech"


def test_standby_hints_without_the_transcript_and_uses_the_wake_prompt():
    heard = iter(["Чужа приватна фраза", "", "Робот", "заверши програму"])
    prompts = []

    def listen(_timeout, prompt=""):
        prompts.append(prompt)
        return next(heard)

    limits = SimpleNamespace(cancelled=lambda: False)
    dialog = Mock(spec=Conversation, limits=limits, chat=Mock(), done=False)

    def respond(_text):
        dialog.done = True

    dialog.respond.side_effect = respond
    show = Mock()
    VoiceLoop(Mock(listen=listen), dialog, show).hands_free(DEFAULT_WAKE, 10)
    lines = [call.args[0] for call in show.call_args_list]
    assert lines.count("Standby. Local microphone on.") == 1
    assert lines.count("Speech heard, but not the wake word. Say «Робот».") == 1
    assert not any("приватна" in line for line in lines)
    dialog.respond.assert_called_once_with("заверши програму")
    assert prompts == [wake_prompt(DEFAULT_WAKE)] * 3 + [COMMAND_PROMPT]


@pytest.mark.parametrize(
    ("prompt", "heard", "expected"),
    [
        (COMMAND_PROMPT, "Розмова українською мовою!", ""),
        ("Робот, слухай мене.", "робот слухай мене", ""),
        ("Робот, слухай мене.", "Робот, котра година?", "Робот, котра година?"),
        ("Робот, слухай мене.", "Робот!", "Робот!"),
        ("", "Розмова українською мовою.", "Розмова українською мовою."),
    ],
)
def test_whisper_hint_alone_cannot_wake_or_start_a_turn(
    monkeypatch, tmp_path, prompt, heard, expected
):
    def transcribe(_stage, _args):
        (tmp_path / "out.txt").write_text(heard, encoding="utf-8")

    monkeypatch.setattr(voice, "_run", transcribe)
    engine = voice.LocalVoice()
    result = engine.transcribe(tmp_path / "in.wav", tmp_path / "out", prompt)
    assert result == expected


def test_whisper_receives_the_prompt_only_when_given(monkeypatch, tmp_path):
    commands = []

    def run(_stage, args, **_options):
        commands.append(args)
        (tmp_path / "out.txt").write_text("Робот", encoding="utf-8")

    monkeypatch.setattr(voice, "_run", run)
    engine = voice.LocalVoice()
    engine.transcribe(tmp_path / "in.wav", tmp_path / "out")
    engine.transcribe(tmp_path / "in.wav", tmp_path / "out", "Робот, слухай мене.")
    assert "--prompt" not in commands[0]
    assert commands[1][-2:] == ["--prompt", "Робот, слухай мене."]


def test_standby_and_conversation_ignore_brief_noise(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim, config=Detection(minimum_ms=320))
    room.engine.transcribe_pcm.return_value = "Робот, привіт"
    remote = Mock()
    prompt = wake_prompt(DEFAULT_WAKE)
    sim.talk(1.4, 0.192)
    sim.talk(2.8, 0.55)
    assert room.listen(None, prompt, recognize=remote) == "Робот, привіт"
    assert sim.capture.received >= 2.7
    room.engine.transcribe_pcm.assert_called_once()
    assert room.engine.transcribe_pcm.call_args.args[1] == prompt
    sim.talk(sim.now + 0.4, 0.192)
    assert room.listen(1.5, COMMAND_PROMPT, recognize=remote) == ""
    assert sim.capture.stats.clips == 1
    remote.assert_not_called()


@pytest.mark.parametrize(
    ("text", "tail"),
    [
        ("Роботе, як справи?", "як справи?"),
        ("Роботу локально", "локально"),
        ("Роботи вимкни хмару", "вимкни хмару"),
        ("Мій робот", None),
        ("Роботу завершено", None),
        ("Роботи", None),
        ("Робота", None),
    ],
)
def test_wake_recovery_is_limited_to_an_address_or_privacy_control(text, tail):
    assert voice_loop.wake_request(text, DEFAULT_WAKE) == tail
    assert voice_loop.wake_request(text, "Оріон") is None

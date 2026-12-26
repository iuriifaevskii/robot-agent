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
from robot_agent.duplex import ECHO_MESSAGE, Capture, DuplexVoice
from robot_agent.eyes import Eye
from robot_agent.interrupt import Interrupted
from robot_agent.voice import SAMPLE_RATE
from robot_agent.voice_loop import (
    COMMAND_PROMPT,
    DEFAULT_WAKE,
    VoiceLoop,
    local_only,
    short_command,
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
        self.echo = gain * np.r_[1.0, tail / np.sqrt(tail @ tail)]
        self.capture = None
        self.stream = None
        self.next_mic = self.now + FRAME / SAMPLE_RATE
        self.next_out = 0.0
        self.pauses = 0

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
        paused = self.capture.gate.paused
        self.pauses += paused and not self.was_paused
        self.was_paused = paused
        try:
            self.stream.callback(out, WINDOW, timing, None)
        except (self.CallbackStop, self.CallbackAbort):
            self.stream.active = False
        samples = np.frombuffer(bytes(out), "<i2")
        self.air[start : start + WINDOW] = samples
        if not paused:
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
                sim.was_paused = False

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
        lambda text, spoken: short_command(text, spoken, DEFAULT_WAKE),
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


def test_reverberant_echo_never_becomes_a_turn(monkeypatch):
    sim = RoomSim()
    # Trigger the fallback by treating even faint residual echo as speech.
    room = build(monkeypatch, sim, score=lambda audio: float(audio.any()))
    room.engine.transcribe_pcm.return_value = "Якщо?"
    room.spoken = "Якщо ти питаєш, чи це все, ні."
    pcm, clip = reply(sim, 6)
    room.play(clip, sim)
    assert_played_once(sim, pcm)
    assert room.listen(3) == ""
    # After three false starts the reply finishes without more pauses.
    assert sim.pauses == 3
    assert sim.capture.stats.pauses == sim.capture.stats.false_pauses == 3
    assert sim.capture.stats.interruptions == 0
    room.report.assert_called_once_with(ECHO_MESSAGE)


@pytest.mark.parametrize("minimum_ms", [96, 256])
def test_noise_does_not_pause_playback_or_start_whisper(monkeypatch, minimum_ms):
    sim = RoomSim(gain=0)

    def score(audio):
        # Brief high-confidence bursts, then sustained low-confidence noise.
        return loud(audio) * (1.0 if sim.now < 2.5 else 0.74)

    room = build(monkeypatch, sim, score, config=Detection(minimum_ms=minimum_ms))
    pcm, clip = reply(sim)
    sim.talk(1.4, 0.096)
    sim.talk(1.8, 0.160)
    sim.talk(2.2, 0.192)
    sim.talk(2.8, 0.6)
    room.play(clip, sim)
    assert sim.pauses == 0
    assert_played_once(sim, pcm)
    assert room.listen(1) == ""
    room.engine.transcribe_pcm.assert_not_called()
    room.report.assert_not_called()


@pytest.mark.parametrize("external", [False, True])
def test_person_talking_over_a_reply_cancels_it_and_is_heard_once(
    monkeypatch, external
):
    sim = RoomSim(gain=0, external=external)
    room = build(monkeypatch, sim)
    room.engine.transcribe_pcm.return_value = "Котра година?"
    _, clip = reply(sim, 8)
    expressions = []
    room.eyes = expressions.append
    sim.talk(2.0, 1.2)
    with pytest.raises(Interrupted):
        room.play(clip, sim)
    assert sim.capture.stats.interruptions == sim.capture.stats.pauses == 1
    # Silence follows the detected onset, before the person is confirmed.
    last = np.flatnonzero(sim.air)[-1] / SAMPLE_RATE
    assert 2.0 + 0.224 < last < 2.0 + 0.320
    assert sim.packets[-1] == mouth.STOP
    assert expressions == [Eye.SPEAKING, Eye.LISTENING]
    room.engine.transcribe_pcm.assert_not_called()
    assert room.listen(3) == "Котра година?"
    heard = np.frombuffer(room.engine.transcribe_pcm.call_args.args[0], "<i2")
    spoken = sim.near[2 * SAMPLE_RATE : 2 * SAMPLE_RATE + FRAME].astype("<i2")
    assert spoken.tobytes() in heard.tobytes()
    assert expressions[-1] is Eye.PROCESSING
    assert room.listen(3) == ""
    assert expressions[-1] is Eye.LISTENING
    assert expressions.count(Eye.SPEAKING) == 1


@pytest.mark.parametrize("external", [False, True])
def test_short_stop_cancels_but_noise_resumes_on_the_same_sample(monkeypatch, external):
    for text, stops in (("Стоп!", True), ("", False), ("Шум", False)):
        sim = RoomSim(gain=0, external=external)
        room = build(monkeypatch, sim, score=lambda audio: 0.75 * loud(audio))
        room.engine.transcribe_pcm.return_value = text
        pcm, clip = reply(sim)
        expressions = []
        room.eyes = expressions.append
        sim.talk(2.0, 0.3)
        if stops:
            with pytest.raises(Interrupted):
                room.play(clip, sim)
            assert room.listen(3) == "стоп"
        else:
            room.play(clip, sim)
            assert_played_once(sim, pcm)
            assert room.listen(3) == ""
        assert sim.pauses == 1
        assert sim.capture.stats.interruptions == int(stops)
        assert sim.capture.stats.false_pauses == int(not stops)
        assert expressions.count(Eye.SPEAKING) == (1 if stops else 2)
        room.report.assert_not_called()


def test_external_aec_keeps_the_post_prompt_echo_guard(monkeypatch):
    sim = RoomSim(gain=0, external=True)
    room = build(monkeypatch, sim)
    room.engine.transcribe_pcm.return_value = "Так."
    _, clip = reply(sim)
    room.play(clip, sim)
    with sim.capture.short_reply(sim.now):
        sim.talk(sim.now + 0.05, 0.19)
        assert room.listen_for_check(1.5) == ""
        assert room.take_sample() is None
    assert sim.capture.stats.suspected_echo == 1
    with sim.capture.short_reply(sim.now):
        sim.talk(sim.now + 0.5, 0.19)
        assert room.listen_for_check(1.5) == "Так."
        assert room.take_sample()


def test_long_pause_does_not_time_out_and_keeps_the_mouth_still(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)

    def slow(_pcm):
        sim.sleep(9)
        assert sim.packets[-1] == mouth.STOP
        return ""

    room.engine.transcribe_pcm.side_effect = slow
    pcm, clip = reply(sim)
    sim.talk(2.0, 0.3)
    room.play(clip, sim)
    assert_played_once(sim, pcm)


def test_speech_without_playback_cancels_work_at_onset(monkeypatch):
    sim = RoomSim(gain=0)
    build(monkeypatch, sim)
    sim.talk(2.0, 1.0)
    sim.sleep(1.2)
    assert not sim.capture.cancelled()
    sim.sleep(0.12)
    assert sim.capture.cancelled()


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


@pytest.mark.parametrize(
    ("text", "spoken", "expected"),
    [
        ("Стоп.", "Можна сказати повтори.", "стоп"),
        ("не кажи стоп", "Гаразд.", ""),
        ("Робот привіт", "Скажи «Робот», потім привітайся.", ""),
        ("Тоді стоп!", "Гаразд.", "стоп"),
        ("Зупини голову!", "Гаразд.", "зупини голову"),
        ("Зупини голову!", "Скажи зупини голову.", ""),
        ("тут стоп-стоп", "Гаразд.", "стоп"),
        ("Стоп-стоп!", "Скажи стоп.", ""),
        ("піт-стоп", "Гаразд.", ""),
        ("стопка", "Гаразд.", ""),
        ("Робот!", "Гаразд.", "Робот!"),
        ("Стоп.", "Скажи повтори, стоп, запам'ятай.", ""),
        ("Так", "Зберегти факт?", ""),
        ("", "Гаразд.", ""),
    ],
)
def test_only_a_command_the_robot_did_not_say_is_accepted(text, spoken, expected):
    assert short_command(text, spoken, DEFAULT_WAKE) == expected


def test_only_a_direct_opt_out_disables_cloud():
    for text in ("Робот, локально", "Лише локально", "Без хмари", "Вимкни хмару"):
        assert local_only(text, DEFAULT_WAKE)
    assert local_only("кілька локально", DEFAULT_WAKE)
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


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize(
    ("heard", "spoken", "stop"),
    [
        ("Стоп", "Гаразд.", True),
        ("Стоп", "Скажи стоп.", False),
        ("Робот, видали все", "Гаразд.", False),
        ("Так", "Гаразд.", False),
        ("", "Гаразд.", False),
    ],
)
def test_brief_playback_probe_never_pauses_for_a_guess(
    monkeypatch, external, heard, spoken, stop
):
    from tests.test_voice import finish_at_once

    sim = RoomSim(gain=0, external=external)
    room = build(monkeypatch, sim, config=Detection(minimum_ms=320))
    monkeypatch.setattr(duplex.background, "start", finish_at_once)
    room.spoken = spoken
    local = Mock(return_value=heard)
    room.enable_controls(local)
    pcm, clip = reply(sim)
    sim.talk(1.4, 0.064)
    sim.talk(2.0, 0.16)
    if stop:
        with pytest.raises(Interrupted):
            room.play(clip, sim)
        assert sim.packets[-1] == mouth.STOP
        assert room.listen(1) == "стоп"
        assert room.listen(1) == ""
    else:
        room.play(clip, sim)
        assert_played_once(sim, pcm)
        assert room.listen(1) == ""
    assert sim.pauses == 0
    assert sim.capture.stats.interruptions == int(stop)
    local.assert_called_once()
    room.engine.transcribe_pcm.assert_not_called()


def test_standby_can_hear_short_wake_without_lowering_turn_onset(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim, config=Detection(minimum_ms=320))
    recognize = Mock(return_value="Робот")
    room.enable_controls(recognize)
    sim.talk(1.4, 0.192)
    assert room.listen(None, wake_prompt(DEFAULT_WAKE)) == "Робот"
    sim.talk(sim.now + 0.4, 0.192)
    assert room.listen(1.5, COMMAND_PROMPT) == ""
    recognize.assert_called_once()
    room.engine.transcribe_pcm.assert_not_called()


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


def test_brief_stop_on_final_syllable_survives_into_listening(monkeypatch):
    from tests.test_voice import finish_at_once

    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    monkeypatch.setattr(duplex.background, "start", finish_at_once)
    room.enable_controls(Mock(return_value="Стоп"))
    room.check_stop = Mock()
    _, clip = reply(sim)
    sim.talk(3.78, 0.16)
    room.play(clip, sim)
    assert sim.pauses == 0
    assert room.listen(1) == "стоп"
    assert room.listen(1) == ""
    room.check_stop.assert_called_once_with("стоп")


@pytest.mark.parametrize("duration", [0.16, 0.30])
def test_acoustic_stop_is_only_consulted_for_playback(monkeypatch, duration):
    from tests.test_voice import finish_at_once

    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    probe = Mock(return_value=True)
    monkeypatch.setattr(duplex, "load_stop", lambda: probe)
    monkeypatch.setattr(duplex.background, "start", finish_at_once)
    room.enable_controls(Mock(return_value=""))
    assert room.private_transcribe(b"private") == ""
    probe.assert_not_called()
    _, clip = reply(sim)
    sim.talk(2.0, duration)
    with pytest.raises(Interrupted):
        room.play(clip, sim)
    assert room.listen(1) == "стоп"
    probe.assert_called_once()
    room.engine.transcribe_pcm.assert_not_called()

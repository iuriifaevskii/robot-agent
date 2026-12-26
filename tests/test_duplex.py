"""Synthetic PCM, provider and playback boundaries. No microphone or model files."""

import asyncio
import subprocess
import sys
from contextlib import nullcontext
from queue import Empty
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robot_agent import mouth, voice
from robot_agent.detection import FRAME, Detection, Segmenter, Silero, pcm_samples
from robot_agent.duplex import Capture, DuplexVoice
from robot_agent.interrupt import Interrupted, until_interrupted
from tests.test_mouth import Clock, FakeAudio
from tests.test_room_voice import RoomSim, build
from tests.test_voice import write_wav


def _block(value):
    return np.full(FRAME, value, dtype="<i2").tobytes()


def _detector():
    return Capture(
        Detection(pre_roll_ms=64, minimum_ms=96),
        lambda a: float(np.max(np.abs(a)) > 0.05),
    )


def test_only_one_fresh_reply_can_use_the_shorter_onset(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    room.engine.transcribe_pcm.return_value = "Так"
    with sim.capture.short_reply(sim.now):
        sim.talk(sim.now + 0.3, 0.16)
        assert room.listen(2) == "Так"
        sim.talk(sim.now + 0.3, 0.16)
        assert room.listen(2) == ""
    room.engine.transcribe_pcm.assert_called_once()


@pytest.mark.parametrize("error", [None, Interrupted, voice.TranscriptionError])
def test_unanswered_or_interrupted_question_restores_normal_onset(monkeypatch, error):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    expected = pytest.raises(error) if error else nullcontext()
    with expected, sim.capture.short_reply(sim.now):
        if error:
            raise error
        assert room.listen(1) == ""
    sim.talk(sim.now + 0.3, 0.16)
    assert room.listen(2) == ""
    room.engine.transcribe_pcm.assert_not_called()


def test_speech_preserves_onset_and_brief_pause():
    segmenter = Segmenter(Detection(pre_roll_ms=64, minimum_ms=96))
    samples = [1, 1, 1, 2, 3, 5000, 6000, 7000] + [0] * 12 + [8000] * 3 + [0] * 19
    clips = []
    for i, value in enumerate(samples):
        audio = pcm_samples(_block(value))
        clip = segmenter.feed(audio, i * 0.032, float(value > 1000))
        if clip is not None:
            clips.append(clip)
    assert segmenter.started == 5 * 0.032
    assert clips == [b"".join(map(_block, samples[3:]))]


def test_noise_during_synthesis_neither_cancels_nor_supplies_any_input(
    monkeypatch, tmp_path
):
    capture = _detector()
    process = Mock()
    process.returncode = 0
    process.communicate.side_effect = [subprocess.TimeoutExpired("piper", 0.025), None]
    popen = Mock()
    popen.return_value.__enter__ = Mock(return_value=process)
    popen.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(subprocess, "Popen", popen)
    model = tmp_path / "test.onnx"
    (tmp_path / "test.onnx.json").write_text("{}")
    write_wav(tmp_path / "out.wav", 3200)

    def noisy_room():
        for value in [5000] * 24 + [0] * 20:
            capture.process(1, _block(value))
        return capture.cancelled()

    voice.LocalVoice(piper_model=model).synthesize(
        "reply", tmp_path / "out.wav", noisy_room
    )
    popen.assert_called_once()
    process.kill.assert_not_called()
    assert capture.stats.clips == 0


def test_silero_uses_local_state_and_one_frame_of_pcm(monkeypatch, tmp_path):
    model = tmp_path / "vad.onnx"
    options = SimpleNamespace()
    run = Mock(return_value=(np.array([[0.8]]), np.ones((2, 1, 128))))
    ort = SimpleNamespace(
        SessionOptions=lambda: options,
        InferenceSession=Mock(return_value=SimpleNamespace(run=run)),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    with pytest.raises(voice.VoiceError, match="missing Silero"):
        Silero(model)
    model.touch()
    vad = Silero(model)
    assert vad(np.ones(FRAME)) == 0.8
    vad(np.zeros(FRAME))
    feeds = run.call_args.args[1]
    assert feeds["input"].shape == (1, 576)
    assert feeds["input"][0, :64].all() and feeds["state"].all()
    assert options.intra_op_num_threads == 1


def test_pcm_follows_the_existing_transcriber_once(monkeypatch):
    transcribe = Mock(return_value="Інше питання")
    monkeypatch.setattr(voice.LocalVoice, "transcribe", transcribe)
    sim = RoomSim(gain=0)
    duplex = build(monkeypatch, sim, engine=voice.LocalVoice())
    sim.talk(sim.now + 0.2, 0.5)
    assert duplex.listen(1) == "Інше питання"
    transcribe.assert_called_once()
    assert not transcribe.call_args.args[0].exists()


@pytest.mark.parametrize("interrupt", [False, True])
def test_playback_and_abort_stop_the_mouth(monkeypatch, tmp_path, interrupt):
    capture = _detector()
    path = tmp_path / "out.wav"
    write_wav(path, 57)
    clock = Clock()
    audio = FakeAudio(clock)
    monkeypatch.setattr(mouth, "time", clock)
    packets = []

    def send(packet):
        packets.append(packet)
        if interrupt:
            capture.permitted = lambda: False

    duplex = DuplexVoice(None, capture, SimpleNamespace(send=send))
    clip = mouth._read_clip(path)
    if interrupt:
        with pytest.raises(Interrupted):
            duplex.play(clip, audio)
        with pytest.raises(Interrupted):
            duplex.play(clip, audio)
    else:
        duplex.play(clip, audio)
    assert len(audio.streams) == 1
    assert audio.streams[0].closed and not audio.streams[0].active
    assert packets[-1] == mouth.STOP
    assert capture.reference.blocks


def test_synthesis_is_killed_and_reaped_before_playback(monkeypatch, tmp_path):
    process = Mock()
    process.communicate.side_effect = subprocess.TimeoutExpired("piper", 0.025)
    process.poll.return_value = None
    popen = Mock()
    popen.return_value.__enter__ = Mock(return_value=process)
    popen.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(subprocess, "Popen", popen)
    model = tmp_path / "test.onnx"
    (tmp_path / "test.onnx.json").write_text("{}")
    cancelled = iter([False, False, True])
    with pytest.raises(Interrupted):
        voice.LocalVoice(piper_model=model).synthesize(
            "old", tmp_path / "out.wav", lambda: next(cancelled)
        )
    process.kill.assert_called_once()
    process.wait.assert_called_once()


def test_cancel_and_join_provider_even_if_it_returns_a_late_answer():
    events = []

    async def provider():
        events.append("start")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            events.append("cancel")
            return "late"

    with pytest.raises(Interrupted):
        asyncio.run(until_interrupted(provider(), lambda: bool(events)))
    assert events == ["start", "cancel"]


def test_input_failure_aborts_work_instead_of_retrying():
    capture = _detector()
    capture.receive(b"", 0, None, SimpleNamespace(input_overflow=True))
    with pytest.raises(voice.VoiceError):
        capture.next_clip(1)
    with pytest.raises(voice.VoiceError, match="VAD"):
        Detection(threshold=1.1)


def test_abort_while_waiting_for_next_cue_is_a_normal_interruption():
    stream = SimpleNamespace(active=False)
    cues = Mock()
    cues.get.side_effect = Empty
    cancelled = iter([False, True])
    with pytest.raises(Interrupted):
        mouth._send_on_playback_clock(
            stream, cues, Mock(), 1, lambda: next(cancelled)
        )


def test_long_speech_discards_prefix_and_tail_until_silence(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    sim.talk(sim.now + 0.1, voice.MAX_RECORD_SECONDS + 1)
    with pytest.raises(voice.SpeechTooLong):
        room.listen(2)
    room.engine.transcribe_pcm.assert_not_called()
    sim.talk(sim.now + 2.4, 0.5)
    started = sim.now
    assert sim.capture.next_clip(4)
    assert sim.capture.received >= started + 2.3
    assert sim.capture.stats.clips == 2


def test_frame_uses_microphone_time_before_end_of_prompt(monkeypatch):
    capture = _detector()
    monkeypatch.setattr("robot_agent.duplex.time.monotonic", lambda: 10.01)
    timing = SimpleNamespace(currentTime=5.0, inputBufferAdcTime=4.95)
    capture.receive(_block(5000), FRAME, timing, SimpleNamespace(input_overflow=False))
    timestamp, _ = capture.frames.get_nowait()
    assert timestamp == pytest.approx(9.96)


def test_identity_loss_discards_in_progress_approval(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    sim.capture.permitted = lambda: sim.now < 1.8
    sim.talk(1.2, 1.2)
    with pytest.raises(Interrupted):
        room.listen_for_check(2)
    assert room.take_sample() is None
    room.discard()
    sim.capture.permitted = None
    sim.talk(3.5, 0.5)
    room.engine.transcribe_pcm.return_value = "new question"
    assert room.listen(4) == "new question"
    assert sim.capture.received >= 3.4
    room.engine.transcribe_pcm.assert_called_once()


def test_identity_loss_silences_real_output_callback_and_stops_mouth(tmp_path):
    capture = _detector()
    capture.permitted = Mock(return_value=True)
    audio = FakeAudio(Clock())
    audio.CallbackAbort = RuntimeError
    path = tmp_path / "out.wav"
    write_wav(path, 57)
    stream = Mock()
    player = Mock()

    def open_stream(*, callback, **_settings):
        def start():
            capture.poll_access = Mock()
            timing = SimpleNamespace(currentTime=1, outputBufferDacTime=1.1)
            out = bytearray(16)
            callback(out, 8, timing, None)
            capture.permitted.return_value = False
            out[:] = b"x" * len(out)
            with pytest.raises(audio.CallbackAbort):
                callback(out, 8, timing, None)
            assert not any(out)
            capture.poll_access.assert_not_called()

        stream.start.side_effect = start
        return stream

    audio.RawOutputStream = open_stream
    with pytest.raises(Interrupted):
        DuplexVoice(None, capture, player).play(mouth._read_clip(path), audio)
    stream.abort.assert_called_once()
    stream.close.assert_called_once()
    player.send.assert_called_once_with(mouth.STOP)


def test_expired_window_cannot_seed_a_command_or_extend_the_next_timeout(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    sim.talk(1.9, 0.8)
    assert room.listen(1) == ""
    room.discard()
    assert room.listen(1.5) == ""
    assert not sim.capture.cancelled()
    room.engine.transcribe_pcm.assert_not_called()

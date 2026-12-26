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
from robot_agent.detection import FRAME, MAX_FRAMES, Detection, Silero
from robot_agent.duplex import Capture, DuplexVoice
from robot_agent.interrupt import Interrupted, until_interrupted
from tests.test_mouth import Clock, FakeAudio
from tests.test_voice import write_wav


def _block(value):
    return np.full(FRAME, value, dtype="<i2").tobytes()


def _detector():
    return Capture(
        Detection(pre_roll_ms=64, minimum_ms=96),
        lambda a: float(np.max(np.abs(a)) > 0.05),
    )


def test_only_one_fresh_reply_can_use_the_shorter_onset():
    capture = Capture(Detection(), lambda audio: float(audio.any()))

    def burst(start):
        for i, value in enumerate([5000] * 6 + [0] * 20):
            capture.process(start + i * FRAME / voice.SAMPLE_RATE, _block(value))

    with capture.short_reply(1.0):
        burst(0.95)  # Began before the question ended.
        assert not capture.cancelled() and capture.clips.empty()
        burst(2.0)
        assert capture.cancelled()
        pcm, doubtful = capture.take()
        assert pcm and not doubtful and capture.received == 2.0
        burst(3.0)  # The first answer is still being transcribed.
        assert not capture.cancelled() and capture.clips.empty()
    burst(4.0)
    assert not capture.cancelled() and capture.clips.empty()


@pytest.mark.parametrize("error", [None, Interrupted, voice.TranscriptionError])
def test_unanswered_or_interrupted_question_restores_normal_onset(error):
    capture = Capture(Detection(), lambda audio: float(audio.any()))
    expected = pytest.raises(error) if error else nullcontext()
    with expected, capture.short_reply(1.0):
        if error:
            raise error
    for value in [5000] * 6 + [0] * 20:
        capture.process(2.0, _block(value))
    assert not capture.cancelled() and capture.clips.empty()


def test_speech_preserves_onset_and_brief_pause_then_interrupts_again():
    capture = _detector()
    for _ in range(2):
        for value in [1, 1, 1, 2, 3, 5000, 6000]:
            capture.process(0, _block(value))
        assert not capture.cancelled()
        capture.process(1, _block(7000))
        assert capture.cancelled()
        for value in [0] * 12 + [8000] * 3 + [0] * 18:
            capture.process(2, _block(value))
        assert capture.clips.empty()
        capture.process(3, _block(0))
        pcm, _ = capture.next_clip(1)
        assert pcm.startswith(b"".join(map(_block, [2, 3, 5000, 6000, 7000])))
        assert _block(8000) in pcm
        assert not capture.cancelled()
        assert capture.clips.empty()


def test_weak_frames_before_playback_cannot_prime_an_interruption():
    scores = iter([0.54] * 7 + [0.9] * 8)
    capture = Capture(Detection(), lambda _: next(scores))
    for _ in range(7):
        capture.process(1, _block(5000))
    capture.gate.begin()
    capture.gate.audible_until = 2
    for _ in range(7):
        capture.process(1.5, _block(5000))
    assert not capture.gate.paused
    capture.process(1.8, _block(5000))
    assert capture.gate.paused


def test_noise_and_delayed_echo_are_ignored_but_overlap_interrupts():
    rng = np.random.default_rng(18)
    capture = _detector()
    sound = rng.integers(-8000, 8000, FRAME * 24, dtype=np.int16)
    for value in [30, 50, 9000, 10, 0]:
        capture.process(0, _block(value))
    for n in range(20):
        start = n * FRAME
        capture.reference.submit(sound[start : start + FRAME].tobytes())
        if n:
            echo = (
                sound[start - 127 : start - 127 + FRAME] // 2
                + sound[start - 160 : start - 160 + FRAME] // 4
                + sound[start - 237 : start - 237 + FRAME] // 6
            )
            capture.process(n, echo.tobytes())
    assert not capture.cancelled()
    for n in range(3):
        near = rng.integers(-5000, 5000, FRAME, dtype=np.int16)
        capture.process(21 + n, (echo + near).tobytes())
    assert capture.cancelled()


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
    capture = _detector()
    for value in [5000] * 5 + [0] * 20:
        capture.process(1, _block(value))
    duplex = DuplexVoice(voice.LocalVoice(), capture, None)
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
            capture.active.set()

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
            stream, cues, Mock(), lambda: 1, lambda: next(cancelled)
        )


def test_long_speech_discards_prefix_and_tail_until_silence():
    capture = _detector()
    engine = Mock()
    voice_input = DuplexVoice(engine, capture, None)
    for _ in range(MAX_FRAMES + 9):
        capture.process(1, _block(5000))
    with pytest.raises(voice.SpeechTooLong):
        voice_input.listen(1)
    engine.transcribe_pcm.assert_not_called()
    for _ in range(20):
        capture.process(2, _block(0))
    assert capture.clips.empty()
    for value in [6000] * 4 + [0] * 20:
        capture.process(3, _block(value))
    pcm, _ = capture.next_clip(1)
    assert _block(6000) in pcm and _block(5000) not in pcm


def test_frame_uses_microphone_time_before_end_of_prompt(monkeypatch):
    capture = _detector()
    monkeypatch.setattr("robot_agent.duplex.time.monotonic", lambda: 10.01)
    timing = SimpleNamespace(currentTime=5.0, inputBufferAdcTime=4.95)
    capture.receive(_block(5000), FRAME, timing, SimpleNamespace(input_overflow=False))
    timestamp, _ = capture.frames.get_nowait()
    assert timestamp == pytest.approx(9.96)


def test_identity_loss_interrupts_before_taking_a_queued_approval():
    capture = _detector()
    capture.permitted = lambda: False
    capture.clips.put_nowait((1, b"approval", capture.active, False))
    with pytest.raises(Interrupted):
        capture.next_clip(1)


def test_owner_change_discards_queued_and_in_progress_approvals():
    capture = _detector()
    engine = Mock()
    engine.transcribe_pcm.return_value = "new question"
    duplex = DuplexVoice(engine, capture, None)
    duplex.heard = "yes"
    duplex.spoken = "private reply"
    for value in [5000] * 4 + [0] * 20:
        capture.process(1, _block(value))
    for _ in range(4):
        capture.process(2, _block(6000))

    duplex.discard()
    assert not duplex.heard and not duplex.spoken
    assert not capture.cancelled()
    # A clip started before revocation can finish after the new owner wakes.
    for _ in range(20):
        capture.process(capture.discard_before + 1, _block(0))
    for value in [7000] * 4 + [0] * 20:
        capture.process(capture.discard_before + 2, _block(value))
    assert duplex.listen(1) == "new question"
    engine.transcribe_pcm.assert_called_once()
    pcm = engine.transcribe_pcm.call_args.args[0]
    assert _block(7000) in pcm
    assert _block(5000) not in pcm and _block(6000) not in pcm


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


def test_onset_before_discard_confirmed_late_does_not_block_idle_timeout():
    capture = _detector()
    capture.process(1, _block(5000))
    duplex = DuplexVoice(Mock(), capture, None)
    duplex.discard()
    for value in [5000] * 3 + [0] * 20:
        capture.process(capture.discard_before + 1, _block(value))
    assert capture.take() is None
    assert not capture.cancelled()
    assert capture.next_clip(0) is None


def test_late_short_stop_cannot_interrupt_another_reply(monkeypatch):
    from concurrent.futures import Future

    from robot_agent import duplex

    pending = Future()
    launch = Mock(return_value=pending)
    monkeypatch.setattr(duplex.background, "start", launch)
    check = duplex._BriefStop(Mock())
    check.offer(2.0, b"first")
    assert check.poll(1) == ""
    check.offer(2.5, b"later")
    check.offer(2.6, b"latest")
    assert check.poll(1) == ""
    launch.assert_called_once()
    pending.set_result("стоп")
    assert check.poll(3) == ""
    assert check.poll(3) == ""
    launch.assert_called_once()

"""Hands-free audio. The input worker only handles PCM and cancellation."""

import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread

from robot_agent import background
from robot_agent.audio_routing import AudioRoute
from robot_agent.detection import (
    FRAME,
    Detection,
    Segmenter,
    Silero,
    SpeakerReference,
    pcm_samples,
)
from robot_agent.eyes import Eye, ShowEyes, ignore_eyes
from robot_agent.interrupt import Interrupted
from robot_agent.mouth import (
    STOP,
    _audio_callback,
    _read_clip,
    _send_on_playback_clock,
    playback_feedback,
)
from robot_agent.stop_word import load_stop, playback_text
from robot_agent.voice import (
    SAMPLE_RATE,
    LocalVoice,
    SpeechTooLong,
    TranscriptionError,
    VoiceError,
    run_interruptible,
)

# Device latency plus the room tail. Sound this soon after output may be echo.
ECHO_SECONDS = 0.35
# Continuous speech in a silent room, 160 ms, that proves a person is talking.
PERSON_FRAMES = 5
MAX_FALSE_STARTS = 3
DEFAULT_ROUTE = AudioRoute()
ECHO_MESSAGE = "Too much speaker echo. Lower the volume or move the microphone."


class Gate:
    """Pause a reply on possible speech. Only the main thread resumes it."""

    def __init__(self):
        self.playing = False
        self.began = float("-inf")
        self.paused = False
        self.audible_until = float("-inf")
        self.false_starts = 0
        self.held = 0.0

    def begin(self) -> None:
        self.began = time.monotonic()
        self.playing, self.paused = True, False
        self.false_starts = 0
        self.held = 0.0

    def end(self) -> None:
        self.playing = self.paused = False

    @property
    def muted(self) -> bool:
        """Echo keeps pausing this reply, so let it finish."""
        return self.playing and self.false_starts >= MAX_FALSE_STARTS

    def pause(self) -> None:
        if self.playing and not self.muted:
            self.paused = True

    def may_be_echo(self, timestamp: float) -> bool:
        return timestamp < self.audible_until + ECHO_SECONDS

    def wait_for_tail(self) -> None:
        """Keep the listening cue off until a short reply can be used."""
        remaining = self.audible_until + ECHO_SECONDS - time.monotonic()
        if remaining > 0:
            time.sleep(min(remaining, ECHO_SECONDS))


@dataclass
class AudioStats:
    """Session counters only. Suspected echo can include someone speaking."""

    onsets: int = 0
    pauses: int = 0
    interruptions: int = 0
    suspected_echo: int = 0
    false_pauses: int = 0
    dropped_frames: int = 0


class Capture:
    def __init__(self, config: Detection, score, route: AudioRoute = DEFAULT_ROUTE):
        self.route = route
        self.ready = route.aec != "pipewire"
        self.reference = SpeakerReference() if route.aec == "local" else None
        self.stats = AudioStats()
        self.gate = Gate()
        self.frames = Queue(maxsize=12)
        self.clips = Queue(maxsize=3)
        self.failed = Event()
        self.closed = Event()
        self.active = Event()
        self.latest = self.active
        self.transcribing = False
        self.segmenter = Segmenter(config, score, self._onset)
        self.started = 0.0
        self.received = 0.0
        self._reply_after = float("inf")
        self.discard_before = float("-inf")
        self._input_boundary = self.discard_before
        self.permitted: Callable[[], bool] | None = None
        self.poll_access: Callable[[], None] | None = None
        self.poll_stop: Callable[[], bool] | None = None
        self.doubtful = False
        self.evidence = 0

    @contextmanager
    def short_reply(self, after: float):
        """Enable one brief answer after a completed question on the same mic."""
        self._reply_after = after
        try:
            yield
        finally:
            self._reply_after = float("inf")

    def _onset(self, timestamp: float) -> None:
        self.stats.onsets += 1
        self._reply_after = float("inf")
        self.started = timestamp
        self.evidence = 0
        self.doubtful = self.gate.may_be_echo(timestamp)
        if self.doubtful:
            self.stats.suspected_echo += 1
            if self.gate.playing and not self.gate.muted:
                self.stats.pauses += 1
            self.gate.pause()
        else:
            self._supersede()

    def _supersede(self) -> None:
        """A person is talking. Cancel the operation before this clip."""
        self.doubtful = False
        if self.started < self.discard_before:
            return
        if self.gate.playing:
            self.stats.interruptions += 1
        self.latest.set()
        self.latest = Event()

    def _weigh(self, timestamp: float) -> None:
        """Echo dies with the output. A person keeps talking."""
        speaking = self.segmenter.speech and not self.segmenter.quiet
        if speaking and not self.gate.may_be_echo(timestamp):
            self.evidence += 1
        else:
            self.evidence = 0
        if self.evidence >= PERSON_FRAMES:
            self._supersede()

    def blocked(self) -> bool:
        """Only read the camera's in-memory permission in the audio callback."""
        return self.permitted is not None and not self.permitted()

    def cancelled(self) -> bool:
        if self.failed.is_set():
            raise VoiceError("Voice capture failed. Check the input device and VAD.")
        if self.poll_access:
            self.poll_access()
        return self.active.is_set() or self.blocked()

    def receive(self, data, frames, timing, status):
        if not self.ready:
            return
        if status.input_overflow:
            self.stats.dropped_frames += 1
            self.failed.set()
            return
        try:
            # Map the first captured sample to the prompt's monotonic clock.
            age = frames / SAMPLE_RATE
            if timing.inputBufferAdcTime:
                age = max(age, timing.currentTime - timing.inputBufferAdcTime)
            start = time.monotonic() - age
            self.frames.put_nowait((start, bytes(data)))
        except Full:
            self.stats.dropped_frames += 1
            self.failed.set()

    def detect(self):
        try:
            while not self.closed.is_set():
                timestamp, data = self.frames.get(timeout=2)
                self.process(timestamp, data)
        except (Empty, Full):
            return
        finally:
            if not self.closed.is_set():
                self.failed.set()

    def process(self, timestamp: float, data: bytes):
        boundary = self.discard_before
        if self._input_boundary != boundary and timestamp >= boundary:
            self._input_boundary = boundary
            # Only the VAD worker owns these samples. Keep the onset timestamp
            # of ongoing speech so it still gets discarded when it ends.
            self.segmenter.pre.clear()
        samples = pcm_samples(data)
        if self.reference is not None:
            samples = self.reference.clean(samples)
        clip = self.segmenter.feed(
            samples,
            timestamp,
            playing=self.gate.playing,
            reply_after=self._reply_after,
        )
        if self.doubtful:
            self._weigh(timestamp)
        if clip is None:
            return
        doubtful, self.doubtful = self.doubtful, False
        if doubtful and self.gate.muted:
            # Do not pause again for echo, but a short stop still matters.
            if self.segmenter.on_brief and 0 < len(clip) <= 2 * SAMPLE_RATE * 2:
                self.segmenter.on_brief(self.started, clip)
        else:
            self.clips.put_nowait((self.started, clip, self.latest, doubtful))

    def discard(self) -> None:
        """Drop queued and in-flight speech from an earlier context."""
        self._reply_after = float("inf")
        self.discard_before = time.monotonic()
        self.active = self.latest
        while not self.clips.empty():
            with suppress(Empty):
                self.clips.get_nowait()

    def take(self) -> tuple[bytes, bool] | None:
        """Return a finished clip and whether it may be speaker echo."""
        try:
            started, pcm, active, doubtful = self.clips.get(timeout=0.05)
        except Empty:
            return None
        if started < self.discard_before:
            self.active = active
            return None
        self.received, self.active = started, active
        return pcm, doubtful

    def next_clip(self, timeout: float | None) -> tuple[bytes, bool] | None:
        deadline = time.monotonic() + timeout if timeout is not None else None
        while deadline is None or time.monotonic() < deadline or self.active.is_set():
            self.cancelled()
            if self.blocked():
                raise Interrupted
            if self.poll_stop and self.poll_stop():
                return None
            if (item := self.take()) is not None:
                if self.blocked():
                    raise Interrupted
                return item
        return None


@contextmanager
def microphone(config: Detection, model: Path, route: AudioRoute = DEFAULT_ROUTE):
    import sounddevice as audio

    source = route.check(audio)
    capture = Capture(config, Silero(model), route)
    worker = Thread(target=capture.detect, name="voice-activity")
    try:
        with audio.RawInputStream(
            device=source,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME,
            latency="low",
            callback=capture.receive,
        ):
            route.verify_streams(audio)
            capture.ready = True
            worker.start()
            try:
                yield capture
            finally:
                capture.closed.set()
                worker.join(timeout=2.1)
    except audio.PortAudioError as exc:
        raise VoiceError(f"Hands-free audio unavailable: {exc}") from exc


class _BriefStop:
    """One local check in flight, with only the latest candidate waiting."""

    def __init__(self, decode: Callable[[bytes], str]):
        self.decode = decode
        self.clips = deque(maxlen=1)
        self.pending: Future | None = None
        self.started = 0.0

    def offer(self, started: float, pcm: bytes) -> None:
        self.clips.append((started, pcm))

    def poll(self, after: float) -> str:
        # Only the playback clock consumes results. A late stop cannot leak
        # into the next prompt, or take precedence over a new full utterance.
        if self.pending is not None:
            if not self.pending.done():
                return ""
            ready, self.pending = self.pending, None
            if self.started >= after:
                return ready.result()
        if self.clips:
            self.started, pcm = self.clips.popleft()
            if self.started >= after:
                self.pending = background.start(lambda: self.decode(pcm))
        return ""


class DuplexVoice:
    def __init__(
        self,
        engine: LocalVoice,
        capture: Capture,
        player,
        short_command: Callable[[str, str], str] = lambda _text, _spoken: "",
        report: Callable[[str], None] = lambda _message: None,
    ):
        """short_command(text, spoken) finds a command in a clip that may be echo."""
        # Fixed phrases are synthesized once and then start without a delay.
        self.fixed: tuple[str, ...] = ()
        self.clips = {}
        self.eyes: ShowEyes = ignore_eyes
        self.engine = engine
        self.controls: Callable[[bytes], str] | None = None
        self.brief: _BriefStop | None = None
        self.match_stop: Callable[[bytes], bool] | None = None
        self.check_stop: Callable[[str], None] | None = None
        self.capture = capture
        self.player = player
        self.short_command = short_command
        self.report = report
        self.spoken = ""
        self.heard = ""
        self._collect_sample = False
        self._sample: bytes | None = None

    def enable_controls(self, recognize: Callable[[bytes], str]) -> None:
        self.controls = recognize
        self.match_stop = load_stop()
        if self.match_stop:
            self.report("Using synthetic references for isolated playback stops.")
        self.brief = _BriefStop(
            lambda pcm: playback_text(recognize(pcm), pcm, self.match_stop)
        )
        self.capture.segmenter.on_brief = self.brief.offer
        self.capture.poll_stop = self._check_brief

    def discard(self) -> None:
        if self.brief:
            self.brief.clips.clear()
        self.spoken = self.heard = ""
        self._sample = None
        self.capture.discard()

    def listen_for_check(
        self, timeout=None, prompt: str = "", *, single: bool = False
    ) -> str:
        """Keep only the corresponding clip until the local speaker check."""
        self._sample = None
        self._collect_sample = True
        try:
            if single:
                reply = self.listen_once(timeout)
                return reply[0] if reply and not reply[1] else ""
            return self.listen(timeout, prompt)
        finally:
            self._collect_sample = False

    def take_sample(self) -> bytes | None:
        sample, self._sample = self._sample, None
        return sample

    def private_transcribe(self, pcm: bytes, prompt: str = "") -> str:
        """Wake and private prompts have no remote path."""
        if self.controls:
            try:
                return self.controls(pcm)
            except TranscriptionError:
                self.report("Local controls failed, using Whisper.")
        if prompt:
            return self.engine.transcribe_pcm(pcm, prompt)
        return self.engine.transcribe_pcm(pcm)

    def listen(
        self,
        timeout=None,
        prompt: str = "",
        *,
        recognize: Callable[[bytes], str] | None = None,
    ) -> str:
        """Return recognized words, or an empty string only after the timeout.

        A cough or another sound without words does not end the wait.
        """
        if self.capture.blocked():
            raise Interrupted
        if self.heard:
            self.eyes(Eye.PROCESSING)
            text, self.heard = self.heard, ""
            return text
        deadline = None if timeout is None else time.monotonic() + timeout
        if not prompt and recognize is None:
            recognize = self.private_transcribe
        while True:
            left = None if deadline is None else deadline - time.monotonic()
            item = self.listen_once(left, prompt, recognize=recognize)
            if item is None:
                return ""
            text, doubtful = item
            if doubtful:
                text = self.short_command(text, self.spoken)
            if text:
                return text

    def listen_once(
        self,
        timeout,
        prompt: str = "",
        *,
        recognize: Callable[[bytes], str] | None = None,
    ) -> tuple[str, bool] | None:
        """Return one transcript and its echo flag, or None on timeout.

        Doubtful speech must never be used as an approval or a name.
        """
        standby = timeout is None and bool(prompt)
        self.eyes(Eye.STANDBY if standby else Eye.LISTENING)
        self.capture.segmenter.standby = standby and self.controls is not None
        try:
            item = self.capture.next_clip(timeout)
        finally:
            self.capture.segmenter.standby = False
        if item is None:
            # A stop caught on the last syllable can finish decoding here.
            if self.heard:
                text, self.heard = self.heard, ""
                return text, True
            return None
        pcm, doubtful = item
        if not pcm and not doubtful:
            raise SpeechTooLong("Speech exceeded the capture limit.")
        if not standby:
            self.eyes(Eye.PROCESSING)
        overlap = doubtful or self.capture.gate.may_be_echo(self.capture.received)
        private = overlap or standby or (not prompt and self._collect_sample)
        text = self._transcribe(pcm, prompt, recognize, private, overlap)
        if self.capture.blocked():
            raise Interrupted
        if text:
            self._retain_sample(pcm, doubtful)
        return text, doubtful

    def _transcribe(self, pcm, prompt, recognize, private, overlap) -> str:
        """Hold tracking through local recognition, remote STT and fallback."""
        self.capture.transcribing = True
        try:
            if private:
                text = self.private_transcribe(pcm, prompt) if pcm else ""
            elif recognize:
                text = recognize(pcm)
            else:
                text = self.engine.transcribe_pcm(pcm, prompt)
            if overlap:
                text = playback_text(text, pcm, self.match_stop)
            if self.check_stop and text:
                command = self.short_command(text, self.spoken) if overlap else text
                self.check_stop(command)
            return text
        finally:
            self.capture.transcribing = False

    def _retain_sample(self, pcm: bytes, doubtful: bool) -> None:
        # A long barge-in may have outlasted echo suppression but still
        # contain the robot's voice. Never use it as evidence.
        echo = doubtful or self.capture.gate.may_be_echo(self.capture.received)
        if self._collect_sample and not echo:
            self._sample = pcm

    def _cancelled(self, send) -> bool:
        """Hold a paused reply until its sound proves to be a person or echo."""
        gate = self.capture.gate
        if gate.playing and not self.capture.cancelled() and self._check_brief():
            raise Interrupted
        if gate.paused and not self.capture.cancelled():
            send(STOP)
            began = time.monotonic()
            while gate.paused and not self.capture.cancelled():
                self._judge()
            gate.held += time.monotonic() - began
        return self.capture.cancelled()

    def _check_brief(self) -> bool:
        if self.brief is None:
            return False
        gate = self.capture.gate
        after = max(gate.began, self.capture.discard_before, self.capture.started)
        try:
            text = self.brief.poll(after)
        except TranscriptionError:
            self.report("Short stop check failed. Continuing playback.")
            return False
        command = self.short_command(text, self.spoken) if text else ""
        if command not in {"стоп", "стій", "stop"}:
            return False
        self._stop(command)
        return True

    def _stop(self, command: str) -> None:
        self.capture.stats.interruptions += 1
        # Enrollment and consent discard pending replies on interruption.
        if self.check_stop:
            self.check_stop(command)
        self.heard = command

    def _judge(self) -> None:
        # A person's clip cannot be taken here. It ends at least 100 ms after
        # it cancels the reply, and the caller checks that every 50 ms.
        item = self.capture.take()
        if item is None:
            return
        pcm, _ = item
        text = self.private_transcribe(pcm) if pcm else ""
        text = playback_text(text, pcm, self.match_stop)
        command = self.short_command(text, self.spoken)
        if command:
            self._stop(command)
            raise Interrupted
        self.capture.stats.false_pauses += 1
        gate = self.capture.gate
        gate.false_starts += 1
        if gate.muted:
            self.report(ECHO_MESSAGE)
        gate.paused = False

    def prepare(self, text: str):
        """Return the reply's sound, reusing a fixed phrase made earlier."""
        if text in self.clips:
            return self.clips[text]
        cancelled = self.capture.cancelled
        with TemporaryDirectory(prefix="robot-agent-speak-") as tmp:
            source, output = Path(tmp) / "voice.wav", Path(tmp) / "speaker.wav"
            self.engine.synthesize(text, source, cancelled)
            # The speaker reference and microphone share a sample clock format.
            run_interruptible(
                "Speaker conversion",
                ["sox", str(source), "-r", str(SAMPLE_RATE), "-c", "1", str(output)],
                cancelled,
            )
            try:
                clip = _read_clip(output)
            except (OSError, ValueError) as exc:
                raise VoiceError(f"Hands-free playback failed: {exc}") from exc
        if text in self.fixed:
            self.clips[text] = clip
        return clip

    def speak(self, text: str) -> None:
        import sounddevice as audio

        self.eyes(Eye.PROCESSING)
        try:
            clip = self.prepare(text)
            self.spoken = text
            if self.player and not self.player.connected:
                # Reopen between replies, never from the audio callback.
                self.player.connect()
            self.play(clip, audio)
        except Interrupted:
            self.eyes(Eye.LISTENING)
            raise
        except VoiceError:
            self.eyes(Eye.ERROR)
            raise
        except (OSError, ValueError, audio.PortAudioError) as exc:
            self.eyes(Eye.ERROR)
            raise VoiceError(f"Hands-free playback failed: {exc}") from exc
        self.eyes(Eye.PROCESSING)

    def play(self, clip, audio):
        cues = Queue()
        gate = self.capture.gate
        output = self.player.send if self.player else _ignore
        send = playback_feedback(output, self.eyes)
        fill = _audio_callback(clip, cues, audio)

        def callback(out, frames, timing, status):
            if (
                self.capture.active.is_set()
                or self.capture.failed.is_set()
                or self.capture.blocked()
            ):
                out[:] = bytes(len(out))
                raise audio.CallbackAbort
            try:
                if gate.paused:
                    # Keep the clip cursor, so playback resumes on this sample.
                    out[:] = bytes(len(out))
                    return
                gate.audible_until = time.monotonic() + _output_age(frames, timing)
                fill(out, frames, timing, status)
            except audio.CallbackStop:
                gate.playing = False
                raise
            finally:
                if self.capture.reference is not None:
                    self.capture.reference.submit(bytes(out))

        if self.capture.cancelled():
            raise Interrupted
        with closing(
            audio.RawOutputStream(
                device=self.capture.route.output(audio),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=clip.window,
                latency="low",
                callback=callback,
            )
        ) as stream:
            gate.begin()
            try:
                stream.start()
                _send_on_playback_clock(
                    stream,
                    cues,
                    send,
                    lambda: clip.frames / SAMPLE_RATE + gate.held,
                    lambda: self._cancelled(send),
                )
                stream.stop()
            finally:
                gate.end()
                try:
                    stream.abort()
                finally:
                    output(STOP)


def _output_age(frames, timing) -> float:
    """Seconds until the last of these samples leaves the speaker."""
    delay = frames / SAMPLE_RATE
    if timing.outputBufferDacTime:
        delay += max(0.0, timing.outputBufferDacTime - timing.currentTime)
    return delay


def _ignore(_packet):
    pass

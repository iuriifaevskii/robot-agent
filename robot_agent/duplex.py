"""Hands-free audio with one explicit listening window per utterance."""

import time
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread

from robot_agent.audio_routing import AudioRoute
from robot_agent.detection import (
    FRAME,
    FRAME_MS,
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
# A single low VAD score can occur inside a syllable at the listening boundary.
_BOUNDARY_QUIET_FRAMES = 2
DEFAULT_ROUTE = AudioRoute()


@dataclass
class Gate:
    """Account for buffered output and the room tail before listening."""

    playing: bool = False
    audible_until: float = float("-inf")

    def may_be_echo(self, timestamp: float) -> bool:
        return timestamp < self.audible_until + ECHO_SECONDS

    def wait_for_tail(self) -> None:
        """Keep the listening cue off until a short reply can be used."""
        remaining = self.audible_until + ECHO_SECONDS - time.monotonic()
        if remaining > 0:
            time.sleep(min(remaining, ECHO_SECONDS))


@dataclass
class AudioStats:
    """Aggregate counters only. No audio or transcripts."""

    clips: int = 0
    dropped_frames: int = 0


@dataclass
class _Window:
    after: float
    segmenter: Segmenter
    result: Queue = field(default_factory=lambda: Queue(maxsize=1))
    finished: bool = False


class Capture:
    def __init__(self, config: Detection, score, route: AudioRoute = DEFAULT_ROUTE):
        self.route = route
        self.ready = route.aec != "pipewire"
        self.reference = SpeakerReference() if route.aec == "local" else None
        self.stats = AudioStats()
        self.gate = Gate()
        self.frames = Queue(maxsize=12)
        self.failed = Event()
        self.closed = Event()
        self.transcribing = False
        self.config = config
        self.score = score
        self.received = 0.0
        self.standby = False
        self._reply_after = float("inf")
        self._window: _Window | None = None
        # The VAD worker alone tracks speech spanning a closed window.
        self._draining = False
        self._quiet = _BOUNDARY_QUIET_FRAMES
        self.permitted: Callable[[], bool] | None = None
        self.poll_access: Callable[[], None] | None = None

    @property
    def utterance(self) -> Segmenter | None:
        """Expose current speech to head tracking without cancelling any work."""
        window = self._window
        if window and window.segmenter.speech:
            return window.segmenter
        return None

    @contextmanager
    def short_reply(self, after: float):
        """Enable one brief, fresh answer after a completed question."""
        self._reply_after = after
        try:
            yield
        finally:
            self._reply_after = float("inf")

    def blocked(self) -> bool:
        """Only read the camera's in-memory permission in the audio callback."""
        return self.permitted is not None and not self.permitted()

    def cancelled(self) -> bool:
        if self.failed.is_set():
            raise VoiceError("Voice capture failed. Check the input device and VAD.")
        if self.poll_access:
            self.poll_access()
        return self.blocked()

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
        window = self._window
        samples = pcm_samples(data)
        if self.reference is not None:
            samples = self.reference.clean(samples)
        score = self.score(samples)
        voiced = score >= self.config.threshold
        if self._draining:
            self._quiet = 0 if voiced else self._quiet + 1
            if self._quiet * FRAME_MS >= self.config.silence_ms:
                self._draining = False
            return
        listening = (
            window is not None
            and not window.finished
            and not self.gate.playing
            and timestamp >= window.after
        )
        if not listening or self._quiet < _BOUNDARY_QUIET_FRAMES:
            # Keep only activity across the boundary, never audio or pre-roll.
            # If speech continues into listening, require full end silence.
            self._draining = listening and voiced
            self._quiet = 0 if voiced else min(self._quiet + 1, _BOUNDARY_QUIET_FRAMES)
            return
        clip = window.segmenter.feed(samples, timestamp, score)
        if clip is not None:
            window.finished = True
            if not clip:
                self._draining = True
                self._quiet = window.segmenter.quiet
            self.stats.clips += 1
            window.result.put_nowait(clip)

    def discard(self) -> None:
        """Revoke the current window. A late worker result stays with its owner."""
        self._reply_after = float("inf")
        self._window = None

    def next_clip(
        self, timeout: float | None, *, for_transcription: bool = False
    ) -> bytes | None:
        """Only this call can accept speech, including during wake and setup."""
        if self.cancelled():
            raise Interrupted
        after = time.monotonic()
        deadline = None if timeout is None else after + timeout
        segmenter = Segmenter(
            self.config, standby=self.standby, short=after >= self._reply_after
        )
        window = _Window(max(after, self.gate.audible_until + ECHO_SECONDS), segmenter)
        self._window = window
        try:
            while deadline is None or time.monotonic() < deadline or segmenter.speech:
                if self.cancelled() or self._window is not window:
                    raise Interrupted
                try:
                    pcm = window.result.get(timeout=0.05)
                except Empty:
                    continue
                if self.cancelled() or self._window is not window:
                    raise Interrupted
                self.received = segmenter.started
                self._reply_after = float("inf")
                # Hand off the neck hold before closing the listening window.
                # Raw sample collectors have no recognition step.
                self.transcribing = for_transcription and bool(pcm)
                return pcm
            return None
        finally:
            self._window = None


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


class DuplexVoice:
    def __init__(
        self,
        engine: LocalVoice,
        capture: Capture,
        player,
        report: Callable[[str], None] = lambda _message: None,
    ):
        # Fixed phrases are synthesized once and then start without a delay.
        self.fixed: tuple[str, ...] = ()
        self.clips = {}
        self.eyes: ShowEyes = ignore_eyes
        self.engine = engine
        self.controls: Callable[[bytes], str] | None = None
        self.check_stop: Callable[[str], None] | None = None
        self.capture = capture
        self.player = player
        self.report = report
        self._collect_sample = False
        self._sample: bytes | None = None

    def enable_controls(self, recognize: Callable[[bytes], str]) -> None:
        self.controls = recognize

    def discard(self) -> None:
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
                return self.listen_once(timeout) or ""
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
        self.capture.gate.wait_for_tail()
        deadline = None if timeout is None else time.monotonic() + timeout
        if not prompt and recognize is None:
            recognize = self.private_transcribe
        while True:
            left = None if deadline is None else deadline - time.monotonic()
            item = self.listen_once(left, prompt, recognize=recognize)
            if item is None:
                return ""
            if item:
                return item

    def listen_once(
        self,
        timeout,
        prompt: str = "",
        *,
        recognize: Callable[[bytes], str] | None = None,
    ) -> str | None:
        """Return one fresh transcript, an empty result or None on timeout."""
        standby = timeout is None and bool(prompt)
        self.capture.gate.wait_for_tail()
        self.eyes(Eye.STANDBY if standby else Eye.LISTENING)
        self.capture.standby = standby and self.controls is not None
        try:
            pcm = self.capture.next_clip(timeout, for_transcription=True)
            if pcm is None:
                return None
            if not pcm:
                raise SpeechTooLong("Speech exceeded the capture limit.")
            if self.capture.gate.may_be_echo(self.capture.received):
                return ""
            if not standby:
                self.eyes(Eye.PROCESSING)
            private = standby or (not prompt and self._collect_sample)
            text = self._transcribe(pcm, prompt, recognize, private)
            if self.capture.blocked():
                raise Interrupted
            if text and self._collect_sample:
                self._sample = pcm
            return text
        finally:
            self.capture.standby = False
            self.capture.transcribing = False

    def _transcribe(self, pcm, prompt, recognize, private) -> str:
        if private:
            text = self.private_transcribe(pcm, prompt)
        elif recognize:
            text = recognize(pcm)
        else:
            text = self.engine.transcribe_pcm(pcm, prompt)
        if self.check_stop and text:
            self.check_stop(text)
        return text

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
            if self.capture.failed.is_set() or self.capture.blocked():
                out[:] = bytes(len(out))
                raise audio.CallbackAbort
            try:
                fill(out, frames, timing, status)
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
            gate.playing = True
            try:
                stream.start()
                _send_on_playback_clock(
                    stream,
                    cues,
                    send,
                    clip.frames / SAMPLE_RATE,
                    self.capture.cancelled,
                )
                stream.stop()
            finally:
                try:
                    stream.abort()
                finally:
                    # stop() drains the output. An aborted stream may also
                    # have played a prefix, so protect the next listen either way.
                    gate.audible_until = time.monotonic()
                    gate.playing = False
                    output(STOP)


def _ignore(_packet):
    pass

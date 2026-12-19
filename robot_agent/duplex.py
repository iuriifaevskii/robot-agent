"""Hands-free audio. The input worker only handles PCM and cancellation."""

import time
from contextlib import closing, contextmanager
from pathlib import Path
from queue import Empty, Full, Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread

from robot_agent.detection import (
    FRAME,
    Detection,
    Segmenter,
    Silero,
    SpeakerReference,
    pcm_samples,
)
from robot_agent.interrupt import Interrupted
from robot_agent.mouth import STOP, _audio_callback, _read_clip, _send_on_playback_clock
from robot_agent.voice import SAMPLE_RATE, LocalVoice, VoiceError, run_interruptible


class Capture:
    def __init__(self, config: Detection, score):
        self.reference = SpeakerReference()
        self.frames = Queue(maxsize=12)
        self.clips = Queue(maxsize=3)
        self.failed = Event()
        self.closed = Event()
        self.active = Event()
        self.latest = self.active
        self.segmenter = Segmenter(config, score, self._onset)
        self.started = 0.0
        self.received = 0.0

    def _onset(self, timestamp: float) -> None:
        self.latest.set()
        self.latest = Event()
        self.started = timestamp

    def cancelled(self) -> bool:
        if self.failed.is_set():
            raise VoiceError("Voice capture failed. Check the input device and VAD.")
        return self.active.is_set()

    def receive(self, data, frames, timing, status):
        if status.input_overflow:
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
        cleaned = self.reference.clean(pcm_samples(data))
        clip = self.segmenter.feed(cleaned, timestamp)
        if clip is not None:
            self.clips.put_nowait((self.started, clip, self.latest))

    def next_clip(self, timeout: float | None):
        deadline = time.monotonic() + timeout if timeout is not None else None
        while deadline is None or time.monotonic() < deadline or self.active.is_set():
            self.cancelled()
            try:
                self.received, pcm, self.active = self.clips.get(timeout=0.05)
            except Empty:
                continue
            return pcm
        return None


@contextmanager
def microphone(config: Detection, model: Path):
    import sounddevice as audio

    capture = Capture(config, Silero(model))
    worker = Thread(target=capture.detect, name="voice-activity")
    try:
        with audio.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME,
            latency="low",
            callback=capture.receive,
        ):
            worker.start()
            try:
                yield capture
            finally:
                capture.closed.set()
                worker.join(timeout=2.1)
    except audio.PortAudioError as exc:
        raise VoiceError(f"Hands-free audio unavailable: {exc}") from exc


class DuplexVoice:
    def __init__(self, engine: LocalVoice, capture: Capture, player):
        self.engine = engine
        self.capture = capture
        self.player = player

    def listen(self, timeout=None) -> str:
        pcm = self.capture.next_clip(timeout)
        if not pcm:
            return ""
        return self.engine.transcribe_pcm(pcm)

    def speak(self, text: str) -> None:
        import sounddevice as audio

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
                self.play(_read_clip(output), audio)
            except (OSError, ValueError, audio.PortAudioError) as exc:
                raise VoiceError(f"Hands-free playback failed: {exc}") from exc

    def play(self, clip, audio):
        cues = Queue()
        cancelled = self.capture.cancelled
        send = self.player.send if self.player else _ignore
        fill = _audio_callback(clip, cues, audio)

        def callback(out, frames, timing, status):
            if self.capture.active.is_set() or self.capture.failed.is_set():
                out[:] = bytes(len(out))
                raise audio.CallbackAbort
            try:
                fill(out, frames, timing, status)
            finally:
                self.capture.reference.submit(bytes(out))

        if cancelled():
            raise Interrupted
        with closing(
            audio.RawOutputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=clip.window,
                latency="low",
                callback=callback,
            )
        ) as stream:
            try:
                stream.start()
                _send_on_playback_clock(
                    stream, cues, send, clip.frames / SAMPLE_RATE, cancelled
                )
                stream.stop()
            finally:
                try:
                    stream.abort()
                finally:
                    send(STOP)


def _ignore(_packet):
    pass

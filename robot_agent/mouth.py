"""Play a Piper WAV once and send its volume to the optional serial mouth."""

import math
import subprocess
import sys
import time
import wave
from array import array
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from tempfile import TemporaryDirectory

from robot_agent.eyes import Eye, ShowEyes, ignore_eyes
from robot_agent.interrupt import Interrupted
from robot_agent.voice import VoiceError, play_wav

WINDOW_SECONDS = 0.025
STOP = b"S\n"


@dataclass(frozen=True)
class _Clip:
    pcm: memoryview
    channels: int
    rate: int
    window: int
    levels: list[int]

    @property
    def frames(self) -> int:
        return len(self.pcm) // (2 * self.channels)


def _level(samples: memoryview) -> int:
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    # Map a speech envelope in dBFS onto the mouth firmware's 0..255 range.
    db = 20 * math.log10(max(1.0, rms) / 32768)
    return round(255 * min(1.0, max(0.0, (db + 45) / 33)))


def _read_clip(path: Path) -> _Clip:
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, frames, encoding, _ = wav.getparams()
        if width != 2 or channels not in (1, 2) or encoding != "NONE":
            raise ValueError("Mouth playback needs a mono or stereo PCM16 WAV.")
        raw = wav.readframes(frames)
    if not frames or len(raw) != 2 * channels * frames:
        raise ValueError("Empty or truncated speech WAV.")
    samples = array("h", raw)
    if sys.byteorder == "big":
        samples.byteswap()
    window = max(1, round(rate * WINDOW_SECONDS))
    stride = window * channels
    words = memoryview(samples)
    levels = [_level(words[i : i + stride]) for i in range(0, len(words), stride)]
    return _Clip(words.cast("B"), channels, rate, window, levels)


def _output_clip(path, audio) -> _Clip:
    clip = _read_clip(path)
    try:
        audio.check_output_settings(
            channels=clip.channels, dtype="int16", samplerate=clip.rate
        )
        return clip
    except audio.PortAudioError:
        # Some USB/HDMI outputs accept only stereo or a fixed sample rate.
        output = audio.query_devices(kind="output")
        rate = str(round(output["default_samplerate"]))
        channels = str(min(2, output["max_output_channels"]))
    with TemporaryDirectory(prefix="robot-agent-mouth-") as directory:
        converted = Path(directory) / "speaker.wav"
        subprocess.run(
            ["sox", str(path), "-r", rate, "-c", channels, "-b", "16", str(converted)],
            check=True,
            timeout=30,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return _read_clip(converted)


def _audio_callback(clip, cues, audio):
    cursor = 0
    stride = 2 * clip.channels

    def fill(outdata, frames, timing, _status):
        nonlocal cursor
        end = min(clip.frames, cursor + frames)
        size = (end - cursor) * stride
        outdata[:size] = clip.pcm[cursor * stride : end * stride]
        if size < len(outdata):
            outdata[size:] = bytes(len(outdata) - size)

        # Queue the output time of each window, even across partial buffers.
        # The callback never waits for USB/UART or reads from disk.
        estimate = not timing.outputBufferDacTime
        start_time = timing.outputBufferDacTime or timing.currentTime
        first = (cursor + clip.window - 1) // clip.window
        stop = (end + clip.window - 1) // clip.window
        for i in range(first, stop):
            due = start_time + (i * clip.window - cursor) / clip.rate
            cues.put((due, clip.levels[i], estimate))
        if end == clip.frames:
            cues.put((start_time + (end - cursor) / clip.rate, None, estimate))
            raise audio.CallbackStop
        cursor = end

    return fill


def _send_on_playback_clock(stream, cues, send, duration, cancelled=None):
    # duration() grows while a reply is paused, so a pause cannot time out.
    deadline = time.monotonic() + 5
    while (remaining := deadline + duration() - time.monotonic()) > 0:
        try:
            if cancelled and cancelled():
                raise Interrupted
            due, level, estimate = cues.get(timeout=0.02 if cancelled else 0.1)
        except Empty:
            _check_stream(stream, cancelled)
            continue
        if estimate:
            due += stream.latency
        delay = due - stream.time
        if delay > remaining:
            break
        _wait_for_output(delay, cancelled)
        if level is None:
            return
        if stream.time - due < WINDOW_SECONDS:
            send(f"{level}\n".encode("ascii"))
    raise VoiceError("Audio output timed out during speech.")


def _check_stream(stream, cancelled):
    # CallbackAbort can race an empty cue queue. This is an ordinary handover.
    if cancelled and cancelled():
        raise Interrupted
    if not stream.active:
        raise VoiceError("Audio output stopped during speech.") from None


def _wait_for_output(delay, cancelled):
    if not cancelled:
        if delay > 0:
            time.sleep(delay)
        return
    while delay > 0:
        if cancelled():
            raise Interrupted
        interval = min(delay, 0.01)
        time.sleep(interval)
        delay -= interval
    if cancelled():
        raise Interrupted


def playback_feedback(send, eyes: ShowEyes):
    """Run on the playback clock, never in the PortAudio callback."""
    speaking = False

    def publish(packet: bytes):
        nonlocal speaking
        if packet == STOP:
            speaking = False
            eyes(Eye.LISTENING)
        elif not speaking:
            speaking = True
            eyes(Eye.SPEAKING)
        send(packet)

    return publish


def _ordinary_playback(path: Path, eyes: ShowEyes) -> None:
    eyes(Eye.SPEAKING)
    play_wav(path)


class _MouthPlayer:
    def __init__(self, open_port, timeout_error, audio, report):
        self.open_port = open_port
        self.timeout_error = timeout_error
        self.audio = audio
        self.report = report
        self.port = None
        self.connected = False

    def connect(self) -> bool:
        try:
            self.port = self.open_port()
        except OSError as exc:
            self.report(
                f"LED mouth unavailable ({exc}). Continuing with ordinary voice."
            )
            return False
        self.connected = True
        self.send(b"\nS\n")  # Resync a partial line or a bench test on GPIO UART.
        return self.connected

    def send(self, packet: bytes) -> None:
        if self.connected:
            try:
                if self.port.write(packet) != len(packet):
                    raise OSError("incomplete serial write")
            except self.timeout_error:
                # A slow USB write only loses this level. The next one resyncs;
                # the firmware also drops to silence after 200 ms without input.
                pass
            except OSError as exc:
                self.connected = False
                self.close()
                self.report(f"LED mouth disconnected ({exc}). Voice will continue.")

    def close(self) -> None:
        if self.port is not None:
            try:
                self.port.close()
            except OSError as exc:
                self.report(f"LED mouth port closed with an error: {exc}")
            self.port = None

    def play(self, path: Path, eyes: ShowEyes = ignore_eyes) -> None:
        if not self.connected and not self.connect():
            _ordinary_playback(path, eyes)
            return
        cues = SimpleQueue()
        try:
            clip = _output_clip(path, self.audio)
            stream = self.audio.RawOutputStream(
                samplerate=clip.rate,
                channels=clip.channels,
                dtype="int16",
                blocksize=clip.window,
                callback=_audio_callback(clip, cues, self.audio),
            )
        except (
            OSError,
            EOFError,
            wave.Error,
            ValueError,
            subprocess.SubprocessError,
            self.audio.PortAudioError,
        ):
            # Audio has not started. SoX can still play this reply once.
            self.report("LED mouth playback unavailable for this reply. Using SoX.")
            _ordinary_playback(path, eyes)
            return
        with closing(stream):
            try:
                stream.start()
                duration = clip.frames / clip.rate
                send = playback_feedback(self.send, eyes)
                _send_on_playback_clock(stream, cues, send, lambda: duration)
                stream.stop()
            except self.audio.PortAudioError as exc:
                raise VoiceError(f"Audio playback failed: {exc}") from exc
            finally:
                try:
                    self.send(STOP)
                finally:
                    stream.abort()


@contextmanager
def mouth_playback(
    device: str, report: Callable[[str], None], eyes: ShowEyes = ignore_eyes
) -> Iterator[Callable[[Path], None]]:
    """Own one optional port for the voice session, including explicit replays."""
    with mouth_player(device, report) as player:
        if player:
            yield lambda path: player.play(path, eyes)
        else:
            yield lambda path: _ordinary_playback(path, eyes)


@contextmanager
def mouth_player(
    device: str, report: Callable[[str], None]
) -> Iterator[_MouthPlayer | None]:
    if not device:
        yield None
        return
    try:
        import serial
        import sounddevice
    except (ImportError, OSError) as exc:
        report(f"LED mouth unavailable ({exc}). Continuing with ordinary voice.")
        yield None
        return

    def open_port():
        port = serial.Serial(device, baudrate=115200, timeout=0, write_timeout=0.1)
        # USB open can reset an Uno or ESP32. Wait before sending or recording.
        usb_prefixes = (
            "/dev/cu.",
            "/dev/tty.usb",
            "/dev/ttyACM",
            "/dev/ttyUSB",
            "/dev/serial/",
        )
        if device.startswith(usb_prefixes):
            time.sleep(2)
        return port

    player = _MouthPlayer(open_port, serial.SerialTimeoutException, sounddevice, report)
    try:
        # Keep the configured port available for a late USB connection.
        player.connect()
        yield player
    finally:
        player.close()

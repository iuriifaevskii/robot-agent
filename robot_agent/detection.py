"""Bounded mono PCM16 segmentation and suppression of delayed speaker audio."""

import math
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from robot_agent.voice import MAX_RECORD_SECONDS, SAMPLE_RATE, VoiceError

FRAME = 512
FRAME_MS = FRAME * 1000 // SAMPLE_RATE
MAX_FRAMES = MAX_RECORD_SECONDS * SAMPLE_RATE // FRAME
DEFAULT_VAD = Path(".voice-models/silero_vad.onnx")
_REPLY_FRAMES = 3


@dataclass(frozen=True)
class Detection:
    threshold: float = 0.5
    silence_ms: int = 600
    minimum_ms: int = 256
    pre_roll_ms: int = 256

    @classmethod
    def from_settings(cls, settings: Mapping[str, str]) -> Self:
        try:
            return cls(
                threshold=float(settings.get("AGENT_VAD_THRESHOLD", cls.threshold)),
                silence_ms=int(settings.get("AGENT_VAD_SILENCE_MS", cls.silence_ms)),
                minimum_ms=int(settings.get("AGENT_VAD_MIN_SPEECH_MS", cls.minimum_ms)),
                pre_roll_ms=int(settings.get("AGENT_VAD_PRE_ROLL_MS", cls.pre_roll_ms)),
            )
        except (TypeError, ValueError) as exc:
            raise VoiceError("Invalid numeric VAD setting. See .env.example.") from exc

    def __post_init__(self) -> None:
        if not (
            0 < self.threshold < 1
            and 100 <= self.silence_ms <= 3000
            and 32 <= self.minimum_ms <= 1000
            and 0 <= self.pre_roll_ms <= 1000
        ):
            raise VoiceError("Invalid VAD settings. Check the ranges in .env.example.")


class Silero:
    """Stateful 16 kHz ONNX inference, one CPU thread and no Torch runtime."""

    def __init__(self, model: Path):
        import onnxruntime as ort

        if not model.is_file():
            raise VoiceError(f"Voice setup: missing Silero model {model}.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(
                str(model), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            # ONNX exposes several native load errors with no common base class.
            raise VoiceError(f"Cannot load Silero model {model}: {exc}") from exc
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)
        self.rate = np.array(SAMPLE_RATE, dtype=np.int64)

    def __call__(self, audio: np.ndarray) -> float:
        window = np.concatenate((self.context, audio.reshape(1, FRAME)), axis=1)
        score, self.state = self.session.run(
            None, {"input": window, "state": self.state, "sr": self.rate}
        )
        self.context = window[:, -64:].copy()
        return float(score.item())


def pcm_samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


class SpeakerReference:
    """Align the speaker signal, then learn its early reflections on the VAD worker."""

    _MAX_GAP = 0.35
    _MIN_FIT = 0.08
    _LEARN_BELOW = 0.66
    _STEP = 0.65

    def __init__(self):
        # 18 output windows (450 ms) cover 350 ms delay plus two 32 ms frames.
        self.blocks = deque(maxlen=18)
        self._tail = np.zeros(FRAME, dtype=np.float32)

    def submit(self, pcm: bytes) -> None:
        now = time.monotonic()
        if self.blocks and now - self.blocks[-1][0] > self._MAX_GAP:
            self.blocks.clear()
        self.blocks.append((now, pcm))

    def clean(self, mic: np.ndarray) -> np.ndarray:
        # Snapshot before NumPy releases the GIL. Only the output callback writes.
        recent = tuple(self.blocks)
        if not recent or time.monotonic() - recent[-1][0] > self._MAX_GAP:
            return mic
        ref = pcm_samples(b"".join(block for _, block in recent))
        if ref.size < FRAME:
            return mic
        # Match across block boundaries. Subtract the correlated component
        # instead of muting the microphone for the duration of the reply.
        energy = np.cumsum(np.r_[0.0, ref * ref], dtype=np.float64)
        power = energy[FRAME:] - energy[:-FRAME] + 1e-8
        original = mic @ mic
        residual = mic
        # Keep two extra matches for distinct, late reflections. Never round
        # a small residual to silence: it can contain a quiet voice.
        for path in range(3):
            cross = np.correlate(ref, residual, mode="valid")
            fit = cross * cross / power
            offset = int(fit.argmax())
            if fit[offset] <= self._MIN_FIT * (residual @ residual):
                break
            gain = float(cross[offset] / power[offset])
            residual = residual - gain * ref[offset : offset + FRAME]
            if path == 0 and offset >= FRAME:
                aligned = ref[offset - FRAME : offset + FRAME]
                residual = self._reflections(aligned, gain, residual, original)
        return residual

    def _reflections(self, aligned, gain, residual, original):
        """One block of normalized adaptive filtering, relative to the direct path."""
        # Overlap-save: only the second half has all preceding speaker samples.
        source = np.fft.rfft(aligned)
        response = np.fft.rfft(self._tail, n=2 * FRAME)
        predicted = np.fft.irfft(source * response)[FRAME:]
        error = residual - gain * predicted
        power = error @ error
        # Freeze adaptation during double talk. Regularize quiet frequency bins
        # and reject implausible filter energy before it can affect later frames.
        if power < self._LEARN_BELOW * original:
            spectrum = np.fft.rfft(np.pad(error, (FRAME, 0)))
            scale = abs(source) ** 2 + 0.1 * (aligned @ aligned) + 1e-8
            gradient = np.fft.irfft(source.conj() * spectrum / scale)[:FRAME]
            update = self._tail + self._STEP * gradient / gain
            update[0] = 0  # Direct gain is measured afresh on every frame.
            if update @ update < 4:
                self._tail[:] = update
        # A changed room or delay must never amplify the microphone signal.
        return error.astype(np.float32) if power < residual @ residual else residual


class Segmenter:
    """One listening window. Never reuse audio or pre-roll across turns."""

    def __init__(self, config: Detection, *, short=False):
        self.config = config
        self.minimum = math.ceil(config.minimum_ms / FRAME_MS)
        if short:
            self.minimum = min(self.minimum, _REPLY_FRAMES)
        self.pre_roll = math.ceil(config.pre_roll_ms / FRAME_MS)
        self.pre = deque(maxlen=self.pre_roll + self.minimum)
        self.speech = []
        self.voiced = self.quiet = 0
        self.started = 0.0

    def _start_frame(self, pcm, timestamp):
        self.pre.append(pcm)
        if not self.voiced:
            self.started = timestamp
        self.voiced += 1
        if self.voiced >= self.minimum:
            self.speech = list(self.pre)[-(self.pre_roll + self.voiced) :]
            self.pre.clear()

    def feed(self, audio: np.ndarray, timestamp: float, score: float) -> bytes | None:
        voiced = score >= self.config.threshold
        pcm = (audio.clip(-1, 0.99996) * 32768).astype("<i2").tobytes()
        if not self.speech:
            if voiced:
                self._start_frame(pcm, timestamp)
            else:
                self.pre.append(pcm)
                self.voiced = 0
            return None
        self.speech.append(pcm)
        self.quiet = 0 if voiced else self.quiet + 1
        if self.quiet * FRAME_MS >= self.config.silence_ms:
            return b"".join(self.speech)
        if len(self.speech) >= MAX_FRAMES:
            # Reject the entire utterance. Capture drains the tail until silence.
            return b""
        return None

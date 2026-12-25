"""Bounded mono PCM16 segmentation and suppression of delayed speaker audio."""

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_agent.voice import MAX_RECORD_SECONDS, SAMPLE_RATE, VoiceError

FRAME = 512
FRAME_MS = FRAME * 1000 // SAMPLE_RATE
MAX_FRAMES = MAX_RECORD_SECONDS * SAMPLE_RATE // FRAME
DEFAULT_VAD = Path(".voice-models/silero_vad.onnx")
DEFAULT_MIN_SPEECH_MS = 256
_REPLY_FRAMES = 3
_INTERRUPT_FRAMES = math.ceil(DEFAULT_MIN_SPEECH_MS / FRAME_MS)
_INTERRUPT_THRESHOLD = 0.75


@dataclass(frozen=True)
class Detection:
    threshold: float = 0.5
    silence_ms: int = 600
    minimum_ms: int = DEFAULT_MIN_SPEECH_MS
    pre_roll_ms: int = 256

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
    """Estimate delay and gain from recent output, including the last echo tail."""

    def __init__(self):
        self.blocks = deque(maxlen=12)

    def submit(self, pcm: bytes) -> None:
        self.blocks.append((time.monotonic(), pcm))

    def clean(self, mic: np.ndarray) -> np.ndarray:
        # Snapshot before NumPy releases the GIL. Only the output callback writes.
        recent = tuple(self.blocks)
        if not recent or time.monotonic() - recent[-1][0] > 0.35:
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
        # Remove the direct path and up to two strong room reflections.
        # Stop fitting when the remaining audio is mostly unrelated speech.
        for _ in range(3):
            cross = np.correlate(ref, residual, mode="valid")
            fit = cross * cross / power
            offset = int(fit.argmax())
            if fit[offset] <= 0.08 * (residual @ residual):
                break
            gain = float(cross[offset] / power[offset])
            residual = residual - gain * ref[offset : offset + FRAME]
            if residual @ residual < 0.04 * original:
                return np.zeros_like(mic)
        return residual


class Segmenter:
    """Emit one onset and one bounded clip, keeping onset frames plus pre-roll."""

    def __init__(self, config: Detection, score: Callable, onset: Callable):
        self.config = config
        self.score = score
        self.onset = onset
        self.minimum = math.ceil(config.minimum_ms / FRAME_MS)
        self.interrupt = max(self.minimum, _INTERRUPT_FRAMES)
        self.pre_roll = math.ceil(config.pre_roll_ms / FRAME_MS)
        self.pre = deque(maxlen=self.pre_roll + self.interrupt)
        self.speech = []
        self.voiced = self.strong = self.quiet = 0
        self.started = 0.0
        self.draining = False

    def _ready(self, playing: bool, reply_after: float) -> bool:
        if playing:
            return self.strong >= self.interrupt
        if self.started >= reply_after:
            return self.voiced >= min(self.minimum, _REPLY_FRAMES)
        return self.voiced >= self.minimum

    def feed(
        self,
        audio: np.ndarray,
        timestamp: float,
        *,
        playing: bool = False,
        reply_after: float = math.inf,
    ) -> bytes | None:
        # Reject short or weak playback noise before it can pause the speaker.
        # Once a clip starts, keep normal sensitivity for quieter syllables.
        threshold = self.config.threshold
        if playing and not self.speech and not self.draining:
            threshold = max(threshold, _INTERRUPT_THRESHOLD)
        score = self.score(audio)
        voiced = score >= threshold
        if self.draining:
            self.quiet = 0 if voiced else self.quiet + 1
            if self.quiet * FRAME_MS >= self.config.silence_ms:
                self.draining = False
                self.quiet = 0
            return None
        pcm = (audio.clip(-1, 0.99996) * 32768).astype("<i2").tobytes()
        if not self.speech:
            self.pre.append(pcm)
            if voiced and not self.voiced:
                self.started = timestamp
            self.voiced = self.voiced + 1 if voiced else 0
            # A weak run before playback cannot prime the interruption counter.
            strong = voiced and score >= _INTERRUPT_THRESHOLD
            self.strong = self.strong + 1 if strong else 0
            if self._ready(playing, reply_after):
                self.onset(self.started)
                self.speech = list(self.pre)[-(self.pre_roll + self.voiced) :]
                self.pre.clear()
            return None
        self.speech.append(pcm)
        self.quiet = 0 if voiced else self.quiet + 1
        if self.quiet * FRAME_MS >= self.config.silence_ms:
            clip = b"".join(self.speech)
            self.quiet = 0
        elif len(self.speech) >= MAX_FRAMES:
            # Signal a rejected utterance. Neither a truncated instruction
            # nor its trailing words may become a command or an approval.
            self.draining = True
            clip = b""
        else:
            return None
        self.speech.clear()
        self.voiced = self.strong = 0
        return clip

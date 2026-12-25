"""Optional offline checks for one face-selected speaker, without identification."""

import hashlib
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from robot_agent.camera import PreviewError
from robot_agent.detection import pcm_samples
from robot_agent.voice import SAMPLE_RATE

PIPELINE = "wespeaker-voxceleb-resnet34-lm-ce2c5db3+seg3-057ee564:16k-unit-v1"
_ROOT = Path(".voice-models")
WEIGHTS = (
    (
        _ROOT / "wespeaker_en_voxceleb_resnet34_LM.onnx",
        "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b",
    ),
    (
        _ROOT / "speaker-segmentation.onnx",
        "057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25",
    ),
)
# Trial settings. Measure false accepts and rejects on each device.
_MIN_SECONDS = 1.2
_MAX_SECONDS = 10
_MIN_SCORE = 0.55
_MIN_ENROLL = 0.45
_CONFIDENCE = 0.65
_CLASSES = 7
_SAMPLES = 3
_SETUP = "Local speaker model unavailable. Run bash scripts/setup-speaker.sh."
_UNCLEAR = "Use a longer, clear phrase with only one person speaking."
Vector = tuple[float, ...]


class UnclearSpeech(PreviewError):
    """A clip cannot safely corroborate the current speaker."""


def _unit(values) -> Vector:
    vector = tuple(float(x) for x in values)
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm < 1e-8:
        raise UnclearSpeech(_UNCLEAR)
    return tuple(x / norm for x in vector)


def reference(samples: list[Vector]) -> Vector:
    if len(samples) != _SAMPLES or len({len(v) for v in samples}) != 1:
        raise UnclearSpeech(_UNCLEAR)
    vectors = [_unit(v) for v in samples]
    if any(math.sumprod(a, b) < _MIN_ENROLL for a, b in combinations(vectors, 2)):
        raise UnclearSpeech(_UNCLEAR)
    return _unit(map(sum, zip(*vectors, strict=True)))


def matches(enrolled: Vector, candidate: Vector) -> bool:
    """Only normalized embeddings from the same pipeline may be compared."""
    return len(enrolled) == len(candidate) and (
        math.sumprod(enrolled, candidate) >= _MIN_SCORE
    )


def check_weights() -> None:
    for path, expected in WEIGHTS:
        try:
            with path.open("rb") as model:
                digest = hashlib.file_digest(model, "sha256").hexdigest()
        except OSError:
            raise PreviewError(_SETUP) from None
        if digest != expected:
            raise PreviewError(_SETUP)


def _wave(pcm: bytes) -> np.ndarray:
    seconds = len(pcm) / (2 * SAMPLE_RATE)
    if len(pcm) % 2 or not _MIN_SECONDS <= seconds <= _MAX_SECONDS:
        raise UnclearSpeech(_UNCLEAR)
    samples = pcm_samples(pcm)
    if np.mean(np.abs(samples) >= 0.999) > 0.005 or np.std(samples) < 0.003:
        raise UnclearSpeech(_UNCLEAR)
    return samples


def _single_speaker(logits: np.ndarray, seconds: float) -> None:
    """Segmentation 3.0 emits silence, three single voices and three pairs."""
    if (
        logits.ndim != 2
        or not logits.size
        or logits.shape[1] != _CLASSES
        or not np.isfinite(logits).all()
    ):
        raise PreviewError(_SETUP)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    labels = p.argmax(axis=1)
    speakers = set(labels[labels != 0])
    if len(speakers) != 1 or not speakers <= {1, 2, 3}:
        raise UnclearSpeech(_UNCLEAR)
    # Reject close competing voices, even if their combined probability
    # is split between single speaker and pair classes.
    winner = speakers.pop()
    uncertain = (p[:, 1:].sum(axis=1) - p[:, winner] >= 0.4).any()
    confident = (labels != 0) & (p.max(axis=1) >= _CONFIDENCE)
    if uncertain or confident.mean() * seconds < _MIN_SECONDS:
        raise UnclearSpeech(_UNCLEAR)


class SpeakerModel:
    """Run CPU models on a finished utterance, never on an audio callback."""

    def __init__(self):
        check_weights()
        try:
            import onnxruntime as ort
            import sherpa_onnx as sherpa

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            self.segment = ort.InferenceSession(
                str(WEIGHTS[1][0]), options, providers=["CPUExecutionProvider"]
            )
            cfg = sherpa.SpeakerEmbeddingExtractorConfig(
                model=str(WEIGHTS[0][0]), num_threads=1, debug=False, provider="cpu"
            )
            if not cfg.validate():
                raise PreviewError(_SETUP)
            self.extractor = sherpa.SpeakerEmbeddingExtractor(cfg)
        except Exception:
            # Native runtimes have different exception classes across wheels.
            raise PreviewError(_SETUP) from None

    def sample(self, pcm: bytes) -> Vector:
        samples = _wave(pcm)
        try:
            inputs = {"input_values": samples[None, None]}
            scores = self.segment.run(["logits"], inputs)
            _single_speaker(scores[0][0], len(samples) / SAMPLE_RATE)
            stream = self.extractor.create_stream()
            stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=samples)
            stream.input_finished()
            if not self.extractor.is_ready(stream):
                raise UnclearSpeech(_UNCLEAR)
            return _unit(self.extractor.compute(stream))
        except PreviewError:
            raise
        except Exception:
            # Never forward native error data or embedding values to the caller.
            raise PreviewError(_SETUP) from None

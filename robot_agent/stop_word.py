"""A playback-only second opinion for isolated Ukrainian stop clips."""

from pathlib import Path

import numpy as np

from robot_agent.voice import SAMPLE_RATE

DEFAULT_PATH = Path(".voice-models/uk-stop-v1.npy")
POSITIVE = ("Стоп", "Стоп.", "Стоп!", "Стоп") * 2
CONTRAST = (
    "Сто",
    "Стопа",
    "Стопка",
    "Суп",
    "Сироп",
    "Степ",
    "Стіл",
    "Робот",
    "Робота",
    "Сотня",
    "Сон",
    "Столик",
)
_STEPS = 32
_BANDS = 20
# A high absolute match matters more than a large gap between close vowels.
_MIN_SIMILARITY = 0.85
_MIN_MARGIN = 0.02
_CONTRAST_WORDS = frozenset(word.casefold() for word in CONTRAST)


def _banks():
    # Triangular mel filters. Keep high bands for the initial sibilant.
    hz = np.fft.rfftfreq(512, 1 / SAMPLE_RATE)
    bins = np.log1p(hz[:, None] / 700)
    edges = np.linspace(np.log1p(80 / 700), bins.max(), _BANDS + 2)
    weights = np.maximum(0, 1 - abs(bins - edges[1:-1]) / (edges[1] - edges[0]))
    return weights / weights.sum(axis=0)


_BANKS = _banks()


def features(pcm: bytes) -> np.ndarray | None:
    """Normalize the word's spectral envelope for level and speaking speed."""
    if len(pcm) % 2 or not 3200 <= len(pcm) <= 4 * SAMPLE_RATE:
        return None
    samples = np.frombuffer(pcm, "<i2").astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    power = np.mean(frames**2, axis=1)
    if power.max() < 80**2:
        return None
    active = np.flatnonzero(power > max(power.max() * 0.0003, np.min(power) * 4))
    if active.size < 9 or active[-1] - active[0] > 75:
        return None
    # Sample a fixed number of positions between the first and last sounds.
    positions = np.linspace(active[0], active[-1], _STEPS).round().astype(int)
    spectrum = abs(np.fft.rfft(frames[positions] * np.hanning(400), n=512))
    energy = spectrum @ _BANKS
    envelope = np.log1p(energy / (energy.max() * 0.003 + 1e-6))
    envelope -= envelope.mean()
    # Reduce persistent colouration of a particular voice or microphone.
    envelope -= 0.5 * envelope.mean(axis=0)
    return (envelope / (np.linalg.norm(envelope) + 1e-6)).astype(np.float32)


def scores(pcm, references):
    vector = features(pcm)
    if vector is None:
        return 0.0, 0.0
    # Allow a longer consonant or vowel without matching a different word
    # out of order. Penalize shifts and require coverage in both directions.
    distances = (
        np.sum(references**2, axis=2)[:, :, None]
        + np.sum(vector**2, axis=1)
        - 2 * (references @ vector.T)
    )
    steps = np.arange(_STEPS, dtype=np.float32)
    distances += ((steps[:, None] - steps) / 10) ** 2 / _STEPS
    forward = distances.min(axis=2).sum(axis=1)
    backward = distances.min(axis=1).sum(axis=1)
    similarity = 1 - (forward + backward) / 4
    matches = np.sort(similarity[: len(POSITIVE)])
    return float(matches[-2]), float(max(similarity[len(POSITIVE) :]))


def load_stop(path: Path = DEFAULT_PATH):
    """Optional synthetic references. Missing or invalid data leaves Vosk alone."""
    try:
        if path.stat().st_size > 65536:
            return None
        references = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    shape = (len(POSITIVE) + len(CONTRAST), _STEPS, _BANDS)
    if not isinstance(references, np.ndarray) or references.shape != shape:
        return None
    if references.dtype != np.float32 or not np.isfinite(references).all():
        return None

    def match(pcm: bytes) -> bool:
        target, other = scores(pcm, references)
        return target >= _MIN_SIMILARITY and target >= other + _MIN_MARGIN

    return match


def playback_text(text: str, pcm: bytes, match) -> str:
    """Only recover an isolated stop. Never reinterpret sentences or near misses."""
    word = text.casefold().strip(" .,!?…")
    if match is None or len(word.split()) > 1 or word in _CONTRAST_WORDS:
        return text
    # A clipped initial consonant can leave only a fragment. If Vosk did
    # hear a word, require the vowel and a bilabial stop (possibly voiced).
    # A similar vowel alone also matches «сток» or «стовп».
    if word and "оп" not in word and "\u043e\u0431" not in word:
        return text
    if match(pcm):
        return "стоп"
    return text

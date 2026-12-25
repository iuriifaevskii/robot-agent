"""Keep encrypted per-owner speaker embeddings separate from face templates."""

import json
import math
import os
import struct
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from robot_agent.camera import PreviewError
from robot_agent.face_store import _load_key

_NONCE = 12
_TAG = 16
_FLOAT = 4
_MAX_DIMENSION = 1024
_INVALID = "Cannot use the protected speaker reference. Check the key and model."


def _aad(owner: str, pipeline: str) -> bytes:
    if not owner or not pipeline:
        raise PreviewError(_INVALID)
    return json.dumps(["speaker-v1", owner, pipeline], separators=(",", ":")).encode()


def _unit(vector: tuple[float, ...]) -> tuple[float, ...]:
    if not 0 < len(vector) <= _MAX_DIMENSION:
        raise PreviewError(_INVALID)
    length = math.hypot(*vector)
    if not math.isfinite(length) or length < 1e-8:
        raise PreviewError(_INVALID)
    return tuple(float(value) / length for value in vector)


class SpeakerVault:
    """Use the existing local key only after the owner has enrolled a face."""

    def __init__(self, directory: Path):
        try:
            self._cipher = AESGCM(_load_key(directory, create=False))
        except (OSError, PreviewError):
            raise PreviewError(_INVALID) from None

    def seal(self, owner: str, pipeline: str, vector: tuple[float, ...]) -> bytes:
        normalized = _unit(vector)
        data = struct.pack(f"<{len(normalized)}f", *normalized)
        nonce = os.urandom(_NONCE)
        return nonce + self._cipher.encrypt(nonce, data, _aad(owner, pipeline))

    def open(self, owner: str, pipeline: str, payload: bytes) -> tuple[float, ...]:
        if not isinstance(payload, bytes):
            raise PreviewError(_INVALID)
        size, remainder = divmod(len(payload) - _NONCE - _TAG, _FLOAT)
        if remainder or not 0 < size <= _MAX_DIMENSION:
            raise PreviewError(_INVALID)
        try:
            data = self._cipher.decrypt(
                payload[:_NONCE], payload[_NONCE:], _aad(owner, pipeline)
            )
        except InvalidTag:
            raise PreviewError(_INVALID) from None
        return _unit(struct.unpack(f"<{size}f", data))

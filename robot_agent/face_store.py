"""Local reference protection. The key stays outside the SQLite database."""

import os
import stat
import struct
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from robot_agent.camera import PreviewError
from robot_agent.faces import DIMENSION, PIPELINE, Vector, normalize

_FORMAT = struct.Struct(f"<{DIMENSION}f")
_NONCE = 12
_INVALID = "Cannot read protected face data. Check the local key and references."


def _private(info: os.stat_result) -> bool:
    return info.st_uid == os.getuid() and not info.st_mode & 0o077


def _create_key(path: Path) -> None:
    # Publish only a complete key. Concurrent first enrollments share the winner.
    with NamedTemporaryFile(dir=path.parent) as output:
        output.write(AESGCM.generate_key(bit_length=256))
        output.flush()
        os.fsync(output.fileno())
        with suppress(FileExistsError):
            os.link(output.name, path)


def _load_key(directory: Path, create: bool) -> bytes:
    if create:
        directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or not _private(info):
        raise PreviewError("The face key directory must be private (mode 700).")
    path = directory / "faces.key"
    if create and not path.exists():
        _create_key(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or not _private(info):
            raise PreviewError("The local face key must be a private file (mode 600).")
        key = f.read(33)
    if len(key) != 32:
        raise PreviewError(_INVALID)
    return key


class FaceVault:
    def __init__(self, directory: Path, *, create: bool = False):
        try:
            self._cipher = AESGCM(_load_key(directory, create))
        except OSError as exc:
            raise PreviewError(_INVALID) from exc

    def seal(self, owner: str, vector: Vector) -> bytes:
        nonce = os.urandom(_NONCE)
        data = _FORMAT.pack(*vector)
        aad = f"{PIPELINE}:{owner}".encode()
        return nonce + self._cipher.encrypt(nonce, data, aad)

    def open(self, owner: str, pipeline: str, payload: bytes) -> Vector:
        if pipeline != PIPELINE:
            raise PreviewError("Incompatible face model. Re-enrollment is required.")
        if not isinstance(payload, bytes) or len(payload) != _NONCE + _FORMAT.size + 16:
            raise PreviewError(_INVALID)
        try:
            aad = f"{pipeline}:{owner}".encode()
            data = self._cipher.decrypt(payload[:_NONCE], payload[_NONCE:], aad)
        except InvalidTag as exc:
            raise PreviewError(_INVALID) from exc
        return normalize(_FORMAT.unpack(data))

"""Use Raspberry Pi OS's own Python for its matching libcamera bindings."""

import socket
import subprocess
import sys
from contextlib import contextmanager
from time import monotonic

_WIDTH, _HEIGHT = 640, 480
_SHAPE = (_HEIGHT, _WIDTH, 3)


def _serve(channel):
    from picamera2 import Picamera2

    with Picamera2() as camera:
        # Picamera2 RGB888 arrays have OpenCV's BGR byte order.
        config = camera.create_preview_configuration(
            main={"size": (_WIDTH, _HEIGHT), "format": "RGB888"}, queue=False
        )
        camera.start(config)
        channel.sendall(b"R")
        while channel.recv(1) == b"F":
            # Only expose after the parent has requested this particular frame.
            request = camera.capture_request(flush=True)
            try:
                frame = request.make_array("main")
            finally:
                request.release()
            if frame.shape != _SHAPE or frame.dtype != "uint8":
                return
            channel.sendall(frame.tobytes())
            del frame


@contextmanager
def stream():
    """Keep one private local socket and at most one requested frame in flight."""
    parent, child = socket.socketpair()
    with parent, child:
        fd = child.fileno()
        with subprocess.Popen(
            ["/usr/bin/python3", "-I", __file__, str(fd)],
            pass_fds=(fd,),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as worker:
            child.close()
            try:
                parent.settimeout(5)
                if parent.recv(1) != b"R":
                    raise OSError("Pi camera failed to start.")
                yield parent
            finally:
                parent.close()
                try:
                    worker.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    worker.kill()


def read_frame(channel, deadline: float):
    import numpy as np

    frame = np.empty(_SHAPE, dtype=np.uint8)
    view = memoryview(frame).cast("B")
    channel.settimeout(max(0, deadline - monotonic()))
    channel.sendall(b"F")
    while view:
        channel.settimeout(max(0, deadline - monotonic()))
        count = channel.recv_into(view)
        if not count:
            raise OSError("Incomplete Pi camera frame.")
        view = view[count:]
    return frame


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as connection:
        _serve(connection)

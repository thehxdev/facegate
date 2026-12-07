import numpy as np
import pytest

import facegate.capture as capture_module
from facegate.capture import VideoCaptureStream, is_network_source


class FakeCapture:
    """Minimal cv2.VideoCapture stand-in driven by a list of frames."""

    def __init__(self, frames, fail_after=None, open_ok=True, on_release=None):
        self.frames = list(frames)
        self.fail_after = fail_after if fail_after is not None else len(self.frames)
        self.open_ok = open_ok
        self.on_release = on_release
        self.index = 0
        self.released = False
        self.props = {}

    def isOpened(self):
        return self.open_ok and not self.released

    def read(self):
        if self.released or self.index >= self.fail_after:
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame.copy()

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def release(self):
        self.released = True
        if self.on_release is not None:
            self.on_release()


def test_is_network_source():
    assert is_network_source("http://127.0.0.1:8080/stream.mjpg")
    assert is_network_source("https://example.local/stream")
    assert is_network_source("rtsp://192.168.1.50:8554/cam")
    assert is_network_source("tcp://127.0.0.1:8888")
    assert not is_network_source(0)
    assert not is_network_source("/dev/video0")
    assert not is_network_source("video.mp4")


def test_network_source_defaults_to_reconnect(monkeypatch):
    fake = FakeCapture([np.zeros((4, 4, 3), dtype=np.uint8)])
    monkeypatch.setattr(capture_module.cv2, "VideoCapture", lambda src: fake)

    stream = VideoCaptureStream("http://127.0.0.1:9/stream.mjpg")
    assert stream.reconnect_attempts == 5
    stream.close()


def test_local_source_defaults_to_no_reconnect(monkeypatch):
    fake = FakeCapture([np.zeros((4, 4, 3), dtype=np.uint8)])
    monkeypatch.setattr(capture_module.cv2, "VideoCapture", lambda src: fake)

    stream = VideoCaptureStream(0)
    assert stream.reconnect_attempts == 0
    stream.close()


def test_reconnects_after_stream_failure(monkeypatch):
    first = FakeCapture([np.ones((4, 4, 3), dtype=np.uint8)] * 2)
    second = FakeCapture([np.full((4, 4, 3), 2, dtype=np.uint8)] * 3)
    caps = [first, second]

    def factory(source):
        return caps.pop(0)

    monkeypatch.setattr(capture_module.cv2, "VideoCapture", factory)

    stream = VideoCaptureStream(
        "http://127.0.0.1:9/stream.mjpg",
        reconnect_attempts=2,
        reconnect_delay=0,
    )
    frames = list(stream.stream_frames(max_frames=5))
    stream.close()

    assert len(frames) == 5
    assert [int(f[0, 0, 0]) for f in frames] == [1, 1, 2, 2, 2]
    assert first.released is True


def test_gives_up_when_reconnect_fails(monkeypatch):
    first = FakeCapture([np.ones((4, 4, 3), dtype=np.uint8)])
    attempts = []

    def factory(source):
        attempts.append(source)
        if len(attempts) == 1:
            return first
        return FakeCapture([], open_ok=False)

    monkeypatch.setattr(capture_module.cv2, "VideoCapture", factory)

    stream = VideoCaptureStream(
        "http://127.0.0.1:9/stream.mjpg",
        reconnect_attempts=3,
        reconnect_delay=0,
    )
    frames = list(stream.stream_frames())
    stream.close()

    assert len(frames) == 1
    assert len(attempts) == 4  # initial open + 3 reconnect attempts


def test_closed_stream_raises():
    stream = VideoCaptureStream.__new__(VideoCaptureStream)
    stream._cap = None
    with pytest.raises(RuntimeError, match="closed or uninitialized"):
        list(stream.stream_frames())


def test_reconnect_disabled_ends_stream(monkeypatch):
    fake = FakeCapture([np.zeros((4, 4, 3), dtype=np.uint8)], fail_after=1)
    calls = []

    def factory(source):
        calls.append(source)
        return fake

    monkeypatch.setattr(capture_module.cv2, "VideoCapture", factory)

    stream = VideoCaptureStream("http://127.0.0.1:9/stream.mjpg", reconnect_attempts=0)
    frames = list(stream.stream_frames())
    stream.close()

    assert len(frames) == 1
    assert len(calls) == 1

import numpy as np
import pytest

from facegate.capture import (
    MockCaptureStream,
    VideoCaptureStream,
    parse_flip_mode,
)


def test_mock_capture_stream():
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    stream = MockCaptureStream(frames=[dummy_frame, dummy_frame])

    with stream:
        frames = list(stream.stream_frames())
        assert len(frames) == 2
        assert frames[0].shape == (480, 640, 3)


def test_mock_capture_infinite_generator():
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    stream = MockCaptureStream(single_frame=dummy_frame)

    with stream:
        frames = []
        for frame in stream.stream_frames(max_frames=5):
            frames.append(frame)
        assert len(frames) == 5


def test_invalid_device_capture():
    # Device index 99999 should fail to open
    with pytest.raises(RuntimeError, match="Could not open video stream"):
        with VideoCaptureStream(device_index=99999):
            pass


def test_parse_flip_mode():
    assert parse_flip_mode(None) is None
    assert parse_flip_mode("none") is None
    assert parse_flip_mode(1) == 1
    assert parse_flip_mode("horizontal") == 1
    assert parse_flip_mode("h") == 1
    assert parse_flip_mode(True) == 1
    assert parse_flip_mode(False) is None
    assert parse_flip_mode(0) == 0
    assert parse_flip_mode("vertical") == 0
    assert parse_flip_mode("v") == 0
    assert parse_flip_mode(-1) == -1
    assert parse_flip_mode("both") == -1
    assert parse_flip_mode("hv") == -1

    with pytest.raises(ValueError, match="Invalid flip mode"):
        parse_flip_mode("diagonal")


def test_mock_capture_stream_horizontal_flip():
    # Asymmetric test frame: left half black (0), right half white (255)
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[:, 5:] = 255

    stream = MockCaptureStream(frames=[frame], flip_mode="horizontal")
    with stream:
        flipped_frames = list(stream.stream_frames())
        assert len(flipped_frames) == 1
        flipped = flipped_frames[0]
        # After horizontal flip, left half should be 255 and right half 0
        assert np.all(flipped[:, :5] == 255)
        assert np.all(flipped[:, 5:] == 0)


def test_stream_toggle_horizontal_flip():
    stream = MockCaptureStream(single_frame=np.zeros((10, 10, 3), dtype=np.uint8))
    assert stream.flip_mode is None
    stream.toggle_horizontal_flip()
    assert stream.flip_mode == 1
    stream.toggle_horizontal_flip()
    assert stream.flip_mode is None

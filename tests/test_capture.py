import numpy as np
import pytest

from facegate.capture import MockCaptureStream, VideoCaptureStream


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

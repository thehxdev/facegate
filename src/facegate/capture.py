from abc import ABC, abstractmethod
from typing import Any, Iterator, Optional, Sequence

import cv2
import numpy as np


class BaseCaptureStream(ABC):
    """Abstract base class for video capture streams."""

    @abstractmethod
    def stream_frames(self, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
        """Yield video frames continuously."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Release underlying camera or stream resources."""
        pass

    def __enter__(self) -> "BaseCaptureStream":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class VideoCaptureStream(BaseCaptureStream):
    """Encapsulates OpenCV VideoCapture with robust lifecycle management."""

    def __init__(
        self,
        device_index: int | str = 0,
        width: Optional[int] = 640,
        height: Optional[int] = 480,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._open()

    def _open(self) -> None:
        cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open video stream on device/source: {self.device_index}"
            )

        if self.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        if self.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))

        self._cap = cap

    def stream_frames(self, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Capture device is closed or uninitialized.")

        count = 0
        while self._cap.isOpened():
            if max_frames is not None and count >= max_frames:
                break

            ret, frame = self._cap.read()
            if not ret or frame is None:
                break

            yield frame
            count += 1

    def close(self) -> None:
        if self._cap is not None:
            if self._cap.isOpened():
                self._cap.release()
            self._cap = None


class MockCaptureStream(BaseCaptureStream):
    """Mock capture stream generating predetermined frames for tests/headless environments."""

    def __init__(
        self,
        frames: Optional[Sequence[np.ndarray]] = None,
        single_frame: Optional[np.ndarray] = None,
    ) -> None:
        self.frames = list(frames) if frames is not None else None
        self.single_frame = single_frame
        self._closed = False

    def stream_frames(self, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
        count = 0
        if self.frames is not None:
            for frame in self.frames:
                if self._closed:
                    break
                if max_frames is not None and count >= max_frames:
                    break
                yield frame.copy()
                count += 1
        elif self.single_frame is not None:
            while not self._closed:
                if max_frames is not None and count >= max_frames:
                    break
                yield self.single_frame.copy()
                count += 1

    def close(self) -> None:
        self._closed = True

from abc import ABC, abstractmethod
import sys
import time
from typing import Any, Iterator, Optional, Sequence

import cv2
import numpy as np

NETWORK_SOURCE_PREFIXES = ("http://", "https://", "rtsp://", "rtmp://", "tcp://", "udp://")


def is_network_source(source: int | str) -> bool:
    """Return True when the capture source is a network URL."""
    return isinstance(source, str) and source.lower().startswith(NETWORK_SOURCE_PREFIXES)


def parse_camera_source(val: str) -> int | str:
    """Parse a CLI camera value as an integer index when possible, else a path/URL."""
    try:
        return int(val)
    except ValueError:
        return val


def parse_flip_mode(val: Optional[int | str | bool]) -> Optional[int]:
    """Parse flip mode into OpenCV flip code (1: horizontal, 0: vertical, -1: both) or None."""
    if val is None or val is False:
        return None
    if val is True:
        return 1
    if isinstance(val, int):
        if val in (1, 0, -1):
            return val
        raise ValueError(f"Invalid integer flip mode: {val}. Expected 1, 0, or -1.")
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("none", ""):
            return None
        if v in ("1", "horizontal", "h"):
            return 1
        if v in ("0", "vertical", "v"):
            return 0
        if v in ("-1", "both", "hv"):
            return -1
        raise ValueError(
            f"Invalid flip mode '{val}'. Expected 'horizontal' (1), 'vertical' (0), 'both' (-1), or 'none'."
        )
    raise ValueError(f"Unexpected type for flip mode: {type(val).__name__}")


class BaseCaptureStream(ABC):
    """Abstract base class for video capture streams."""

    flip_mode: Optional[int] = None

    def toggle_horizontal_flip(self) -> None:
        """Toggle horizontal flip (switches between 1 and None)."""
        if self.flip_mode == 1:
            self.flip_mode = None
        else:
            self.flip_mode = 1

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
        flip_mode: Optional[int | str | bool] = None,
        reconnect_attempts: Optional[int] = None,
        reconnect_delay: float = 1.0,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.flip_mode = parse_flip_mode(flip_mode)
        self.reconnect_delay = max(0.0, float(reconnect_delay))
        # Network sources default to 5 reconnect attempts; local devices default to none.
        if reconnect_attempts is None:
            reconnect_attempts = 5 if is_network_source(device_index) else 0
        self.reconnect_attempts = max(0, int(reconnect_attempts))
        self._cap: Optional[cv2.VideoCapture] = None
        self._open()

    def _open_capture(self) -> cv2.VideoCapture:
        if is_network_source(self.device_index):
            # OpenCV's FFmpeg backend otherwise waits ~30 s on a dead TCP stream,
            # so one Wi-Fi hiccup turns into half a minute of "camera error".
            cap = cv2.VideoCapture(
                self.device_index,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
                ],
            )
        else:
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
        return cap

    def _open(self) -> None:
        self._cap = self._open_capture()

    def _reconnect(self, reason: str) -> bool:
        """Try to reopen the source after a read failure; returns True on success."""
        if self.reconnect_attempts <= 0:
            return False

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        for attempt in range(1, self.reconnect_attempts + 1):
            print(
                f"[!] Video source lost ({reason}); reconnect attempt "
                f"{attempt}/{self.reconnect_attempts}...",
                file=sys.stderr,
            )
            time.sleep(self.reconnect_delay)
            try:
                self._cap = self._open_capture()
            except RuntimeError:
                continue
            print(f"[+] Reconnected to video source: {self.device_index}", file=sys.stderr)
            return True

        print(
            f"[!] Giving up after {self.reconnect_attempts} reconnect attempt(s).",
            file=sys.stderr,
        )
        return False

    def stream_frames(self, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Capture device is closed or uninitialized.")

        count = 0
        while self._cap is not None and self._cap.isOpened():
            if max_frames is not None and count >= max_frames:
                break

            ret, frame = self._cap.read()
            if not ret or frame is None:
                if self._reconnect("read failed") and self._cap is not None:
                    continue
                break

            if self.flip_mode is not None:
                frame = cv2.flip(frame, self.flip_mode)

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
        flip_mode: Optional[int | str | bool] = None,
    ) -> None:
        self.frames = list(frames) if frames is not None else None
        self.single_frame = single_frame
        self.flip_mode = parse_flip_mode(flip_mode)
        self._closed = False

    def stream_frames(self, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
        count = 0
        if self.frames is not None:
            for frame in self.frames:
                if self._closed:
                    break
                if max_frames is not None and count >= max_frames:
                    break
                out = frame.copy()
                if self.flip_mode is not None:
                    out = cv2.flip(out, self.flip_mode)
                yield out
                count += 1
        elif self.single_frame is not None:
            while not self._closed:
                if max_frames is not None and count >= max_frames:
                    break
                out = self.single_frame.copy()
                if self.flip_mode is not None:
                    out = cv2.flip(out, self.flip_mode)
                yield out
                count += 1

    def close(self) -> None:
        self._closed = True

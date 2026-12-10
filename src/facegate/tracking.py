"""Per-subject tracking warm-up before face detection runs.

Every time a subject appears in front of the camera, the pipeline first spends
``delay_s`` seconds *tracking* them (cheap presence analysis: no detection, no
recognition). Only after that warm-up does face detection switch on. When the
subject leaves, the gate resets, so the next person goes through the same
tracking phase again.

The gate is the single source of truth for the phase reported to both the CLI
and the dashboard, which keeps the UI in lockstep with the pipeline.
"""

import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

DEFAULT_TRACKING_DELAY = 3.0
DEFAULT_GRACE = 1.5

IDLE_PHASE = "idle"
TRACKING_PHASE = "tracking"
DETECTION_PHASE = "detection"

PHASE_LABELS = {
    IDLE_PHASE: "AWAITING SUBJECT",
    TRACKING_PHASE: "TRACKING",
    DETECTION_PHASE: "FACE DETECTION ACTIVE",
}


class DetectionGate:
    """Hold detection back until a subject has been tracked for ``delay_s``.

    ``update(present)`` is called once per frame; it returns the phase that
    applies to that frame. Brief dropouts (head turn, blink) shorter than
    ``grace_s`` keep the current phase; longer ones reset to idle.
    """

    def __init__(
        self,
        delay_s: float = DEFAULT_TRACKING_DELAY,
        grace_s: float = DEFAULT_GRACE,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.delay_s = max(0.0, float(delay_s))
        self.grace_s = max(0.0, float(grace_s))
        self._clock = clock if clock is not None else time.monotonic
        self._phase = IDLE_PHASE
        self._tracking_since: Optional[float] = None
        self._last_seen: Optional[float] = None

    # -- state ---------------------------------------------------------
    @property
    def phase(self) -> str:
        return self._phase

    @property
    def phase_label(self) -> str:
        return PHASE_LABELS[self._phase]

    @property
    def detection_active(self) -> bool:
        return self._phase == DETECTION_PHASE

    @property
    def started(self) -> bool:
        return self._tracking_since is not None

    def elapsed(self) -> float:
        if self._tracking_since is None:
            return 0.0
        return max(0.0, self._clock() - self._tracking_since)

    def remaining(self) -> float:
        if self._phase != TRACKING_PHASE:
            return 0.0
        return max(0.0, self.delay_s - self.elapsed())

    # -- transitions ---------------------------------------------------
    def reset(self) -> None:
        """Forget the current subject (they left, or the stream restarted)."""
        self._phase = IDLE_PHASE
        self._tracking_since = None
        self._last_seen = None

    def update(self, present: bool) -> str:
        """Feed the latest presence signal; returns the phase for this frame."""
        now = self._clock()

        if present:
            self._last_seen = now
            if self._phase == IDLE_PHASE:
                self._phase = TRACKING_PHASE
                self._tracking_since = now
            if self._phase == TRACKING_PHASE and self.elapsed() >= self.delay_s:
                self._phase = DETECTION_PHASE
            return self._phase

        # Nobody visible: hold the phase briefly so a blink or a head turn does
        # not throw away the warm-up, then drop back to idle.
        if self._phase != IDLE_PHASE and self._last_seen is not None:
            if now - self._last_seen >= self.grace_s:
                self.reset()
        return self._phase

    def snapshot(self) -> dict:
        """Serializable view of the gate, shared by the CLI and /status.json."""
        return {
            "phase": self._phase,
            "phase_label": self.phase_label,
            "detection_active": self.detection_active,
            "tracking_delay_s": round(self.delay_s, 2),
            "tracking_elapsed_s": round(self.elapsed(), 2),
            "tracking_remaining_s": round(self.remaining(), 2),
        }


class PresenceTracker:
    """Cheap subject signal used while detection is held back.

    YuNet at 320px finds faces that are already in view; frame differencing
    catches someone who just walked in (or a face that is momentarily lost).
    Both are orders of magnitude cheaper than the SCRFD detector, and neither
    produces an identity, so nothing is "detected" during the warm-up.
    """

    def __init__(
        self,
        yunet_path: Optional[str] = None,
        score_threshold: float = 0.6,
        min_motion_ratio: float = 0.012,
        diff_threshold: int = 25,
    ) -> None:
        self.min_motion_ratio = min_motion_ratio
        self.diff_threshold = diff_threshold
        self.boxes = []
        self._prev: Optional[np.ndarray] = None
        self._input_size = None
        self._yunet = self._open_yunet(yunet_path, score_threshold)

    @staticmethod
    def _open_yunet(path: Optional[str], score_threshold: float):
        # Imported lazily so importing facegate.tracking stays lightweight
        # (the model manager pulls in the download stack).
        from facegate.model_manager import OPENCV_YUNET_FILENAME, get_opencv_models_dir

        candidate = Path(path) if path else get_opencv_models_dir() / OPENCV_YUNET_FILENAME
        if not candidate.exists() or not hasattr(cv2, "FaceDetectorYN"):
            return None
        try:
            return cv2.FaceDetectorYN.create(
                str(candidate), "", (320, 320), score_threshold, 0.3, 5000
            )
        except cv2.error:
            return None

    def _motion(self, gray: np.ndarray) -> bool:
        prev = self._prev
        self._prev = gray
        if prev is None or prev.shape != gray.shape:
            return False
        diff = cv2.absdiff(gray, prev)
        ratio = float(np.count_nonzero(diff > self.diff_threshold)) / diff.size
        return ratio >= self.min_motion_ratio

    def detect(self, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        scale = min(1.0, 320.0 / max(w, 1))
        small = (
            cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        found = []
        if self._yunet is not None:
            size = (small.shape[1], small.shape[0])
            if self._input_size != size:
                self._yunet.setInputSize(size)
                self._input_size = size
            _, faces = self._yunet.detect(small)
            if faces is not None:
                found = faces
        inv = 1.0 / scale if scale else 1.0
        self.boxes = [
            (int(f[0] * inv), int(f[1] * inv), int(f[2] * inv), int(f[3] * inv))
            for f in found
        ]
        present = len(self.boxes) > 0
        return present or self._motion(gray)

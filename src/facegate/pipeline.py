"""Frame-level recognition pipeline shared by every frontend.

The CLI and the dashboard used to run their own copies of the same loop
(presence -> tracking gate -> detect -> embed -> match). That is the main
reason the two could drift. :class:`FacePipeline` owns that loop once; the
frontends only decide what to do with the result (print, draw, publish).

The pipeline is intentionally UI-free and store-free: candidates are handed in,
the caller owns the database and the display.
"""

from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterable, Optional, Protocol

import numpy as np

from facegate.database import IdentityRecord
from facegate.engine import DetectedFace, FaceEngine, MatchResult
from facegate.tracking import DEFAULT_TRACKING_DELAY, DetectionGate, PresenceTracker


class PresenceSource(Protocol):
    """Minimal presence signal the pipeline needs (real tracker or a test double)."""

    boxes: list

    def detect(self, frame: np.ndarray) -> bool: ...


@dataclass(frozen=True)
class FaceAnnotation:
    """A detected face together with the identity decision for it."""

    face: DetectedFace
    match: Optional[MatchResult]

    @property
    def label(self) -> str:
        if self.match is None:
            return "Unknown"
        return f"{self.match.identity.name} ({self.match.score:.2f})"


@dataclass
class FrameResult:
    """Everything a frontend needs to render or report one processed frame."""

    present: bool
    phase: str
    detection_active: bool
    faces: list[DetectedFace] = field(default_factory=list)
    embeddings: list[np.ndarray] = field(default_factory=list)
    matches: list[Optional[MatchResult]] = field(default_factory=list)
    annotations: list[FaceAnnotation] = field(default_factory=list)
    infer_ms: float = 0.0

    @property
    def matched(self) -> list[MatchResult]:
        return [m for m in self.matches if m is not None]


class FacePipeline:
    """Presence tracking -> warm-up gate -> detection -> matching.

    ``gate`` and ``tracker`` are injectable so tests (and the dashboard) can
    script the warm-up without touching the real clock or camera.
    """

    def __init__(
        self,
        engine: FaceEngine,
        candidates: Iterable[IdentityRecord] = (),
        threshold: Optional[float] = None,
        tracking_delay: float = DEFAULT_TRACKING_DELAY,
        gate: Optional[DetectionGate] = None,
        tracker: Optional[PresenceSource] = None,
    ) -> None:
        self.engine = engine
        self.candidates: list[IdentityRecord] = list(candidates)
        self.threshold = self._resolve_threshold(engine, threshold)
        self.gate = gate if gate is not None else DetectionGate(tracking_delay)
        self.tracker = tracker if tracker is not None else PresenceTracker()

    @staticmethod
    def _resolve_threshold(engine: FaceEngine, threshold: Optional[float]) -> float:
        if threshold is not None:
            return float(threshold)
        default = getattr(engine, "default_threshold", None)
        return float(default) if isinstance(default, (int, float)) else 0.45

    def set_candidates(self, candidates: Iterable[IdentityRecord]) -> None:
        """Replace the identity set used for matching (e.g. after an enroll)."""
        self.candidates = list(candidates)

    @property
    def phase(self) -> str:
        return self.gate.phase

    @property
    def detection_active(self) -> bool:
        return self.gate.detection_active

    @property
    def delay_s(self) -> float:
        return self.gate.delay_s

    def remaining(self) -> float:
        return self.gate.remaining()

    def snapshot(self) -> dict:
        """Serializable gate state for JSON frontends (dashboard/CLI)."""
        return self.gate.snapshot()

    @property
    def tracking_boxes(self) -> list[tuple[int, int, int, int]]:
        return list(getattr(self.tracker, "boxes", []))

    def process(self, frame: np.ndarray) -> FrameResult:
        """Run one frame through presence, warm-up, detection and matching."""
        present = self.tracker.detect(frame)
        self.gate.update(present)

        t0 = perf_counter()
        faces: list[DetectedFace] = []
        embeddings: list[np.ndarray] = []
        matches: list[Optional[MatchResult]] = []

        if self.gate.detection_active:
            faces = self.engine.detect_faces(frame)
            for face in faces:
                embedding = self.engine.extract_embedding(frame, face)
                match = self.engine.match(
                    embedding, self.candidates, threshold=self.threshold
                )
                embeddings.append(embedding)
                matches.append(match)

        infer_ms = (perf_counter() - t0) * 1000.0 if self.gate.detection_active else 0.0
        annotations = [
            FaceAnnotation(face=face, match=match) for face, match in zip(faces, matches)
        ]

        return FrameResult(
            present=present,
            phase=self.gate.phase,
            detection_active=self.gate.detection_active,
            faces=faces,
            embeddings=embeddings,
            matches=matches,
            annotations=annotations,
            infer_ms=infer_ms,
        )

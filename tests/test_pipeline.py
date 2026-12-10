"""Tests for the shared frame pipeline used by the CLI and the dashboard."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from facegate.database import IdentityRecord
from facegate.engine import DetectedFace, MatchResult
from facegate.pipeline import FaceAnnotation, FacePipeline
from facegate.tracking import DETECTION_PHASE, TRACKING_PHASE, DetectionGate


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ScriptedPresence:
    def __init__(self, script=None, default: bool = True) -> None:
        self.script = list(script or [])
        self.default = default
        self.boxes = []

    def detect(self, frame) -> bool:
        return self.script.pop(0) if self.script else self.default


def _face() -> DetectedFace:
    raw = np.array(
        [10, 10, 50, 50, 20, 20, 40, 20, 30, 30, 20, 40, 40, 40, 0.95],
        dtype=np.float32,
    )
    return DetectedFace.from_raw(raw)


def _identity() -> IdentityRecord:
    embedding = np.ones(512, dtype=np.float32)
    embedding /= np.linalg.norm(embedding)
    return IdentityRecord(
        id="id-alice",
        name="Alice",
        embedding=embedding,
        created_at="2026-01-01T00:00:00+00:00",
    )


def _engine(match: MatchResult | None) -> MagicMock:
    engine = MagicMock()
    engine.default_threshold = 0.45
    engine.detect_faces.return_value = [_face()]
    engine.extract_embedding.return_value = _identity().embedding
    engine.match.return_value = match
    return engine


def _result_for(identity: IdentityRecord) -> MatchResult:
    return MatchResult(identity=identity, score=0.9, distance=0.1)


def test_pipeline_holds_detection_until_the_warmup_finishes():
    clock = FakeClock()
    engine = _engine(_result_for(_identity()))
    pipeline = FacePipeline(
        engine,
        threshold=0.45,
        gate=DetectionGate(delay_s=3.0, clock=clock),
        tracker=ScriptedPresence(default=True),
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    first = pipeline.process(frame)
    assert first.phase == TRACKING_PHASE
    assert first.detection_active is False
    assert first.faces == []
    assert first.infer_ms == 0.0
    engine.detect_faces.assert_not_called()

    clock.advance(3.1)
    second = pipeline.process(frame)
    assert second.phase == DETECTION_PHASE
    assert second.detection_active is True
    assert len(second.faces) == 1
    assert len(second.embeddings) == 1
    assert second.matches[0] is not None
    assert second.annotations[0].label == "Alice (0.90)"


def test_pipeline_uses_the_current_candidate_set():
    engine = _engine(None)
    pipeline = FacePipeline(
        engine,
        candidates=[_identity()],
        threshold=0.5,
        tracking_delay=0.0,
        tracker=ScriptedPresence(default=True),
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    pipeline.process(frame)
    passed_candidates = engine.match.call_args.args[1]
    assert [c.id for c in passed_candidates] == ["id-alice"]
    assert engine.match.call_args.kwargs["threshold"] == 0.5

    pipeline.set_candidates([])
    pipeline.process(frame)
    assert engine.match.call_args.args[1] == []


def test_pipeline_annotation_without_a_match_is_unknown():
    annotation = FaceAnnotation(face=_face(), match=None)
    assert annotation.label == "Unknown"


def test_pipeline_exposes_presence_boxes_during_tracking():
    clock = FakeClock()
    tracker = ScriptedPresence(default=True)
    pipeline = FacePipeline(
        _engine(None),
        threshold=0.45,
        gate=DetectionGate(delay_s=1.0, clock=clock),
        tracker=tracker,
    )
    tracker.boxes = [(1, 2, 3, 4)]
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    assert pipeline.tracking_boxes == [(1, 2, 3, 4)]
    pipeline.process(frame)
    assert pipeline.gate.detection_active is False

    clock.advance(1.1)
    pipeline.process(frame)
    assert pipeline.gate.detection_active is True


def test_pipeline_default_threshold_comes_from_the_engine():
    engine = _engine(None)
    pipeline = FacePipeline(engine, tracker=ScriptedPresence())
    assert pipeline.threshold == pytest.approx(0.45)

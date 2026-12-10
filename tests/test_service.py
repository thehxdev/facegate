import numpy as np
import pytest
from unittest.mock import MagicMock

from facegate.capture import MockCaptureStream
from facegate.database import FaceDatabase
from facegate.engine import DetectedFace, FaceEngine, MatchResult
from facegate.service import FaceGateService
from facegate.tracking import DetectionGate


@pytest.fixture
def in_memory_db(tmp_path):
    db_file = tmp_path / "test_service.db"
    db = FaceDatabase(db_file)
    yield db
    db.close()


@pytest.fixture
def mock_engine():
    engine = MagicMock(spec=FaceEngine)
    engine.DEFAULT_COSINE_THRESHOLD = 0.45
    engine.min_confidence = 0.8

    # Fake detected face
    fake_raw = np.array(
        [10, 10, 50, 50, 20, 20, 40, 20, 30, 30, 20, 40, 40, 40, 0.95],
        dtype=np.float32,
    )
    fake_face = DetectedFace.from_raw(fake_raw)
    engine.detect_faces.return_value = [fake_face]

    # Deterministic 512-d embedding
    fixed_embedding = np.ones(512, dtype=np.float32)
    fixed_embedding /= np.linalg.norm(fixed_embedding)
    engine.extract_embedding.return_value = fixed_embedding

    def mock_match(query, candidates, threshold=0.45):
        for c in candidates:
            dot = float(np.dot(c.embedding, query))
            if dot >= threshold:
                return MatchResult(identity=c, score=dot, distance=1.0 - dot)
        return None

    engine.match.side_effect = mock_match
    return engine


def test_service_register_success(in_memory_db, mock_engine):
    service = FaceGateService(db=in_memory_db, engine=mock_engine)
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    stream = MockCaptureStream(single_frame=dummy_frame)

    record = service.register(
        name="Hossein",
        stream=stream,
        samples_needed=1,
        show_preview=False,
    )

    assert record is not None
    assert record.name == "Hossein"
    assert record.id is not None
    assert in_memory_db.count() == 1

    saved = in_memory_db.get_identity(record.id)
    assert saved is not None
    assert saved.name == "Hossein"


def test_service_recognize_match(in_memory_db, mock_engine):
    service = FaceGateService(db=in_memory_db, engine=mock_engine)

    # First register user
    fixed_embedding = np.ones(512, dtype=np.float32)
    fixed_embedding /= np.linalg.norm(fixed_embedding)
    saved_record = in_memory_db.save_identity("Hossein", fixed_embedding)

    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    stream = MockCaptureStream(single_frame=dummy_frame)

    matches_found = []

    def on_match(match: MatchResult):
        matches_found.append(match)

    count = service.recognize(
        stream=stream,
        threshold=0.363,
        show_preview=False,
        once=True,
        on_match_callback=on_match,
        max_frames=5,
        tracking_delay=0.0,  # detection from the first frame
        presence_tracker=ScriptedPresence(default=True),
    )

    assert count == 1
    assert len(matches_found) == 1
    assert matches_found[0].identity.name == "Hossein"
    assert matches_found[0].identity.id == saved_record.id
    assert pytest.approx(matches_found[0].score, abs=1e-4) == 1.0


def test_service_recognize_empty_db(in_memory_db, mock_engine):
    service = FaceGateService(db=in_memory_db, engine=mock_engine)
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    stream = MockCaptureStream(single_frame=dummy_frame)

    count = service.recognize(
        stream=stream,
        threshold=0.363,
        show_preview=False,
        once=True,
        max_frames=5,
    )

    assert count == 0


def test_service_live_mirror_toggle(in_memory_db, mock_engine, monkeypatch):
    service = FaceGateService(db=in_memory_db, engine=mock_engine)
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    stream = MockCaptureStream(frames=[dummy_frame, dummy_frame])

    # Simulate pressing 'm' on frame 1, then 'q' on frame 2
    keys = iter([ord("m"), ord("q")])
    monkeypatch.setattr("cv2.imshow", lambda *args, **kwargs: None)
    monkeypatch.setattr("cv2.destroyWindow", lambda *args, **kwargs: None)
    monkeypatch.setattr("cv2.waitKey", lambda *args, **kwargs: next(keys))

    assert stream.flip_mode is None
    with pytest.raises(KeyboardInterrupt):
        service.register(
            name="Hossein",
            stream=stream,
            samples_needed=5,
            show_preview=True,
        )

    # Key 'm' was handled and toggled flip_mode to 1
    assert stream.flip_mode == 1


class SteppingClock:
    """Clock that only moves when the stream hands out a frame."""

    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        return self.now

    def advance(self) -> None:
        self.now += self.step


class SteppingStream(MockCaptureStream):
    """MockCaptureStream that advances a fake clock once per consumed frame."""

    def __init__(self, frames, clock: SteppingClock) -> None:
        super().__init__(frames=frames)
        self.clock = clock

    def stream_frames(self, max_frames=None):
        for frame in super().stream_frames(max_frames=max_frames):
            yield frame
            self.clock.advance()


def _seed_identity(db):
    embedding = np.ones(512, dtype=np.float32)
    embedding /= np.linalg.norm(embedding)
    return db.save_identity("Tracked", embedding)


class ScriptedPresence:
    """Presence tracker stand-in: one scripted signal per frame."""

    def __init__(self, script=None, default: bool = True) -> None:
        self.script = list(script or [])
        self.default = default
        self.boxes = []
        self.calls = 0

    def detect(self, frame) -> bool:
        self.calls += 1
        if self.script:
            return self.script.pop(0)
        return self.default


def test_service_tracks_before_enabling_detection(in_memory_db, mock_engine):
    _seed_identity(in_memory_db)
    clock = SteppingClock(step=0.5)
    gate = DetectionGate(delay_s=3.0, clock=clock)
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(10)]

    detect_times = []

    def detect(frame):
        detect_times.append(clock.now)
        return []

    mock_engine.detect_faces.side_effect = detect
    service = FaceGateService(db=in_memory_db, engine=mock_engine)

    service.recognize(
        stream=SteppingStream(frames, clock),
        show_preview=False,
        tracking_gate=gate,
        presence_tracker=ScriptedPresence(default=True),
    )

    # Frames arrive at t = 0, 0.5, ... 4.5; the first 3 s must stay detection-free.
    assert detect_times, "detection never started after the tracking warm-up"
    assert min(detect_times) >= 3.0
    assert gate.detection_active is True


def test_service_detects_immediately_when_tracking_delay_is_zero(in_memory_db, mock_engine):
    _seed_identity(in_memory_db)
    clock = SteppingClock(step=0.5)
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]
    detect_times = []

    def detect(frame):
        detect_times.append(clock.now)
        return []

    mock_engine.detect_faces.side_effect = detect
    service = FaceGateService(db=in_memory_db, engine=mock_engine)

    service.recognize(
        stream=SteppingStream(frames, clock),
        show_preview=False,
        tracking_delay=0.0,
        presence_tracker=ScriptedPresence(default=True),
    )

    assert detect_times == [0.0, 0.5, 1.0, 1.5]


def test_service_waits_again_for_the_next_subject(in_memory_db, mock_engine):
    """Presence for 3.5 s, then gone, then a new subject: the warm-up restarts."""
    _seed_identity(in_memory_db)
    clock = SteppingClock(step=0.5)
    gate = DetectionGate(delay_s=3.0, clock=clock)

    # 8 present frames (t=0..3.5), 9 absent (t=4.0..8.0), 8 present (t=8.5..12.0)
    script = [True] * 8 + [False] * 9 + [True] * 8
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in script]

    detect_times = []

    def detect(frame):
        detect_times.append(clock.now)
        return []

    mock_engine.detect_faces.side_effect = detect
    service = FaceGateService(db=in_memory_db, engine=mock_engine)

    service.recognize(
        stream=SteppingStream(frames, clock),
        show_preview=False,
        tracking_gate=gate,
        presence_tracker=ScriptedPresence(script),
    )

    first_run = [t for t in detect_times if t < 6.0]
    second_run = [t for t in detect_times if t >= 6.0]

    assert first_run and min(first_run) >= 3.0
    assert second_run and min(second_run) >= 11.5, (
        f"second subject was detected without the 3 s warm-up: {second_run}"
    )

import numpy as np
import pytest
from unittest.mock import MagicMock

from facegate.capture import MockCaptureStream
from facegate.database import FaceDatabase
from facegate.engine import DetectedFace, FaceEngine, MatchResult
from facegate.service import FaceGateService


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

import tempfile
import numpy as np
import pytest

from facegate.capture import MockCaptureStream
from facegate.database import FaceDatabase
from facegate.engine import DetectedFace, FaceEngine, MatchResult
from facegate.service import FaceGateService


class AlwaysPresent:
    """Presence tracker stand-in for tests that are not about the warm-up."""

    boxes: list = []

    def detect(self, frame) -> bool:
        return True


def test_end_to_end_enrollment_and_matching(tmp_path):
    """Verify complete enrollment and recognition lifecycle end-to-end."""
    db_file = tmp_path / "e2e.db"
    db = FaceDatabase(db_file)

    # Initialize real FaceEngine
    engine = FaceEngine()

    # Generate synthetic image and mock face detection
    h, w = 320, 320
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # Synthetic face with realistic landmarks
    raw_face_alice = np.array(
        [50, 50, 100, 100, 70, 75, 110, 75, 90, 100, 75, 125, 105, 125, 0.98],
        dtype=np.float32,
    )
    face_alice = DetectedFace.from_raw(raw_face_alice)

    # Mock engine's detect_faces to return our synthetic face for this frame
    engine.detect_faces = lambda frame: [face_alice]

    service = FaceGateService(db=db, engine=engine)

    # 1. Enroll Alice
    stream_alice = MockCaptureStream(frames=[frame.copy() for _ in range(3)])
    record_alice = service.register(
        name="Alice Lovelace",
        stream=stream_alice,
        samples_needed=3,
        show_preview=False,
    )

    assert record_alice is not None
    assert record_alice.name == "Alice Lovelace"
    assert db.count() == 1

    # 2. Recognize Alice with recognition stream
    stream_rec = MockCaptureStream(frames=[frame.copy()])
    matches = []
    service.recognize(
        stream=stream_rec,
        threshold=0.45,
        show_preview=False,
        once=True,
        on_match_callback=lambda m: matches.append(m),
        # This test covers the enrollment -> match path; the 3 s tracking
        # warm-up is exercised in test_tracking.py and test_dashboard.py.
        tracking_delay=0.0,
        presence_tracker=AlwaysPresent(),
    )

    assert len(matches) == 1
    assert matches[0].identity.id == record_alice.id
    assert matches[0].identity.name == "Alice Lovelace"
    assert matches[0].score > 0.95

    db.close()

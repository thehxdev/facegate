import numpy as np
import pytest

from facegate.database import IdentityRecord
from facegate.engine import DetectedFace, FaceEngine, MatchResult, MultiCropFeatures


@pytest.fixture(scope="module")
def insight_engine():
    return FaceEngine(backend="insightface", model_name="buffalo_l", min_confidence=0.5)


def test_face_engine_initialization(insight_engine):
    assert insight_engine is not None
    assert insight_engine.backend == "insightface"
    assert insight_engine.app is not None
    assert insight_engine.recognizer is not None
    assert insight_engine.detector is not None


def test_face_engine_default_model_is_strongest():
    engine = FaceEngine()
    assert engine.model_name == "antelopev2_34g"
    assert "det_34g" in getattr(engine.detector, "model_file", "")
    assert "glintr100" in getattr(engine.recognizer, "model_file", "")


def test_face_engine_heavy_models_initialization():
    from pathlib import Path
    models_dir = Path.home() / ".insightface" / "models"
    if (models_dir / "buffalo_34g").exists():
        engine_34g = FaceEngine(backend="insightface", model_name="buffalo_34g")
        assert engine_34g.detector is not None
        assert engine_34g.recognizer is not None
        assert engine_34g.embedding_dim == 512

    if (models_dir / "antelopev2").exists():
        engine_antelope = FaceEngine(backend="insightface", model_name="antelopev2")
        assert engine_antelope.detector is not None
        assert engine_antelope.recognizer is not None
        assert engine_antelope.embedding_dim == 512


def test_compute_similarity(insight_engine):
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v4 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

    assert pytest.approx(insight_engine.compute_similarity(v1, v2), abs=1e-5) == 1.0
    assert pytest.approx(insight_engine.compute_similarity(v1, v3), abs=1e-5) == 0.0
    assert pytest.approx(insight_engine.compute_similarity(v1, v4), abs=1e-5) == -1.0


def test_extract_multi_crops(insight_engine):
    aligned = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
    crops = insight_engine.extract_multi_crops(aligned)

    assert isinstance(crops, list)
    assert len(crops) == 5  # full, flip, upper, core, lower
    for c in crops:
        assert c.shape == (112, 112, 3)
        assert c.dtype == np.uint8


def test_extract_multi_crop_features(insight_engine):
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    raw_face = np.array(
        [50, 50, 100, 100, 70, 75, 110, 75, 90, 100, 75, 125, 105, 125, 0.95],
        dtype=np.float32,
    )
    face = DetectedFace.from_raw(raw_face)

    features = insight_engine.extract_multi_crop_features(frame, face)
    assert isinstance(features, MultiCropFeatures)
    assert features.fused.shape == (512,)
    assert features.fused.dtype == np.float32
    assert pytest.approx(np.linalg.norm(features.fused), abs=1e-3) == 1.0
    assert len(features.crops) == 5
    assert "full" in features.regional_embeddings
    assert "upper" in features.regional_embeddings
    assert "core" in features.regional_embeddings
    assert "lower" in features.regional_embeddings
    assert "flip" in features.regional_embeddings


def test_extract_embedding_shape_and_normalization(insight_engine):
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    raw_face = np.array(
        [50, 50, 100, 100, 70, 75, 110, 75, 90, 100, 75, 125, 105, 125, 0.95],
        dtype=np.float32,
    )
    face = DetectedFace.from_raw(raw_face)

    emb = insight_engine.extract_embedding(frame, face)
    assert emb.shape == (512,)
    assert emb.dtype == np.float32
    norm = np.linalg.norm(emb)
    assert pytest.approx(norm, abs=1e-3) == 1.0


def test_match_candidates_512d(insight_engine):
    emb_alice = np.random.randn(512).astype(np.float32)
    emb_alice /= np.linalg.norm(emb_alice)

    emb_bob = np.random.randn(512).astype(np.float32)
    emb_bob /= np.linalg.norm(emb_bob)

    candidates = [
        IdentityRecord(id="id-alice", name="Alice", embedding=emb_alice, created_at="2026-01-01"),
        IdentityRecord(id="id-bob", name="Bob", embedding=emb_bob, created_at="2026-01-01"),
    ]

    noise = np.random.randn(512).astype(np.float32)
    noise /= np.linalg.norm(noise)
    query = emb_alice * 0.95 + noise * 0.05
    query /= np.linalg.norm(query)

    result = insight_engine.match(query, candidates, threshold=0.5)
    assert result is not None
    assert result.identity.id == "id-alice"
    assert result.identity.name == "Alice"
    assert result.score > 0.8


def test_match_no_candidates(insight_engine):
    query = np.random.randn(512).astype(np.float32)
    assert insight_engine.match(query, [], threshold=0.5) is None


def test_match_below_threshold_rejects_false_positive(insight_engine):
    emb1 = np.zeros(512, dtype=np.float32)
    emb1[0] = 1.0

    emb2 = np.zeros(512, dtype=np.float32)
    emb2[1] = 1.0

    candidates = [
        IdentityRecord(id="id-1", name="Candidate 1", embedding=emb2, created_at="2026-01-01")
    ]

    result = insight_engine.match(emb1, candidates, threshold=0.45)
    assert result is None


def test_detect_faces_on_blank_frame(insight_engine):
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    faces = insight_engine.detect_faces(frame)
    assert isinstance(faces, list)
    assert len(faces) == 0


def test_opencv_fallback_backend():
    opencv_engine = FaceEngine(backend="opencv", min_confidence=0.8)
    assert opencv_engine.backend == "opencv"
    assert opencv_engine.detector is not None
    assert opencv_engine.recognizer is not None

    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    raw_face = np.array(
        [50, 50, 100, 100, 70, 75, 110, 75, 90, 100, 75, 125, 105, 125, 0.95],
        dtype=np.float32,
    )
    face = DetectedFace.from_raw(raw_face)
    emb = opencv_engine.extract_embedding(frame, face)
    assert emb.shape == (128,)
    assert emb.dtype == np.float32


def test_face_engine_device_selection_cpu():
    engine = FaceEngine(backend="insightface", device="cpu", min_confidence=0.5)
    assert engine.providers == ["CPUExecutionProvider"]
    assert "CPU" in engine.active_device


def test_face_engine_device_selection_auto():
    engine = FaceEngine(backend="insightface", device="auto", min_confidence=0.5)
    assert len(engine.providers) > 0
    assert engine.active_device != "Unknown"

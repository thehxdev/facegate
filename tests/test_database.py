import os
import tempfile
import numpy as np
import pytest

from facegate.database import FaceDatabase, IdentityRecord


@pytest.fixture
def temp_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    db = FaceDatabase(db_path)
    yield db
    db.close()
    if os.path.exists(db_path):
        os.remove(db_path)


def test_init_database(temp_db):
    assert os.path.exists(temp_db.db_path)
    assert temp_db.count() == 0


def test_save_and_get_identity(temp_db):
    name = "Hossein"
    # 128-dimensional random unit vector
    embedding = np.random.randn(128).astype(np.float32)
    embedding /= np.linalg.norm(embedding)

    record = temp_db.save_identity(name=name, embedding=embedding, meta={"source": "test"})

    assert record.id is not None
    assert len(record.id) > 0
    assert record.name == name
    assert np.allclose(record.embedding, embedding, atol=1e-6)
    assert record.meta == {"source": "test"}

    # Retrieve by ID
    retrieved = temp_db.get_identity(record.id)
    assert retrieved is not None
    assert retrieved.id == record.id
    assert retrieved.name == name
    assert np.allclose(retrieved.embedding, embedding, atol=1e-6)
    assert retrieved.meta == {"source": "test"}


def test_list_identities(temp_db):
    emb1 = np.ones(128, dtype=np.float32)
    emb2 = np.zeros(128, dtype=np.float32)

    temp_db.save_identity("Alice", emb1)
    temp_db.save_identity("Bob", emb2)

    records = temp_db.list_identities()
    assert len(records) == 2
    names = {r.name for r in records}
    assert names == {"Alice", "Bob"}


def test_get_nonexistent_identity(temp_db):
    assert temp_db.get_identity("non-existent-uuid") is None


def test_delete_identity(temp_db):
    emb = np.ones(128, dtype=np.float32)
    record = temp_db.save_identity("Alice", emb)

    assert temp_db.count() == 1
    assert temp_db.delete_identity(record.id) is True
    assert temp_db.count() == 0
    assert temp_db.delete_identity(record.id) is False


def test_rename_identity(temp_db):
    emb = np.ones(128, dtype=np.float32)
    record = temp_db.save_identity("Alice", emb)

    assert temp_db.rename_identity(record.id, "  Alicia  ") is True
    assert temp_db.get_identity(record.id).name == "Alicia"
    assert temp_db.rename_identity("missing-id", "Nobody") is False


def test_rename_rejects_duplicate_and_empty(temp_db):
    emb = np.ones(128, dtype=np.float32)
    temp_db.save_identity("Alice", emb)
    bob = temp_db.save_identity("Bob", emb)

    with pytest.raises(ValueError, match="already uses that name"):
        temp_db.rename_identity(bob.id, "alice")
    with pytest.raises(ValueError, match="cannot be empty"):
        temp_db.rename_identity(bob.id, "   ")


def test_save_invalid_name(temp_db):
    emb = np.ones(128, dtype=np.float32)
    with pytest.raises(ValueError, match="Identity name cannot be empty"):
        temp_db.save_identity("", emb)

    with pytest.raises(ValueError, match="Identity name cannot be empty"):
        temp_db.save_identity("   ", emb)


def test_2d_embedding_flattening(temp_db):
    # If embedding is passed as (1, 128), it should be flattened to 1D (128,)
    emb = np.ones((1, 128), dtype=np.float32)
    record = temp_db.save_identity("Test User", emb)
    assert record.embedding.shape == (128,)
    retrieved = temp_db.get_identity(record.id)
    assert retrieved.embedding.shape == (128,)


def test_save_identity_from_samples_averages_and_normalizes(temp_db):
    samples = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([1.0, 0.2, 0.0], dtype=np.float32),
        np.array([1.0, -0.2, 0.0], dtype=np.float32),
    ]

    record = temp_db.save_identity_from_samples("Averaged", samples)

    assert record.meta["samples_collected"] == 3
    expected = np.mean(samples, axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(record.embedding, expected, atol=1e-6)
    assert np.linalg.norm(record.embedding) == pytest.approx(1.0, abs=1e-6)


def test_save_identity_from_samples_rejects_empty_and_mixed_dims(temp_db):
    with pytest.raises(ValueError, match="At least one"):
        temp_db.save_identity_from_samples("Nobody", [])

    with pytest.raises(ValueError, match="mixed dimensions"):
        temp_db.save_identity_from_samples(
            "Mixed",
            [np.ones(128, dtype=np.float32), np.ones(512, dtype=np.float32)],
        )

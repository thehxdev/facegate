from pathlib import Path
import pytest

from facegate.model_manager import (
    delete_model,
    get_model_catalog,
    install_model,
)


def test_list_models_empty_dir(tmp_path: Path):
    catalog = get_model_catalog(root_dir=tmp_path)
    assert isinstance(catalog, list)
    names = [m["name"] for m in catalog]
    assert "antelopev2_34g" in names
    assert "buffalo_34g" in names
    assert "antelopev2" in names
    assert "buffalo_l" in names
    # In an empty temp dir, insightface packs should not be marked installed
    insight_models = [m for m in catalog if m["name"] == "antelopev2_34g"]
    assert len(insight_models) == 1
    assert insight_models[0]["installed"] is False


def test_list_models_with_installed_pack(tmp_path: Path):
    pack_dir = tmp_path / "buffalo_34g"
    pack_dir.mkdir(parents=True)
    (pack_dir / "det_34g.onnx").write_bytes(b"dummy_detector")
    (pack_dir / "w600k_r50.onnx").write_bytes(b"dummy_recognizer")

    catalog = get_model_catalog(root_dir=tmp_path)
    target = next(m for m in catalog if m["name"] == "buffalo_34g")
    assert target["installed"] is True


def test_delete_model_success_and_missing(tmp_path: Path):
    pack_dir = tmp_path / "buffalo_34g"
    pack_dir.mkdir(parents=True)
    (pack_dir / "det_34g.onnx").write_bytes(b"dummy")

    assert pack_dir.exists()
    deleted = delete_model("buffalo_34g", root_dir=tmp_path)
    assert deleted is True
    assert not pack_dir.exists()

    # Deleting again returns False
    assert delete_model("buffalo_34g", root_dir=tmp_path) is False
    assert delete_model("nonexistent_model", root_dir=tmp_path) is False


def test_delete_model_path_traversal_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        delete_model("../../etc/passwd", root_dir=tmp_path)
    with pytest.raises(ValueError):
        delete_model("../something", root_dir=tmp_path)


def test_install_unknown_model_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown model"):
        install_model("unknown_xyz", root_dir=tmp_path)


def test_install_model_mocked_download(tmp_path: Path, monkeypatch):
    # Mock download_file to write synthetic bytes instead of hitting the real network
    def mock_download(url: str, dest: Path, label: str = ""):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"MOCK_MODEL_DATA")

    from facegate import model_manager
    monkeypatch.setattr(model_manager, "download_file_with_progress", mock_download)

    # Pre-populate base buffalo_l so buffalo_34g can copy auxiliary weights
    base_l = tmp_path / "buffalo_l"
    base_l.mkdir(parents=True)
    (base_l / "w600k_r50.onnx").write_bytes(b"mock_r50")
    (base_l / "2d106det.onnx").write_bytes(b"mock_2d")

    target = install_model("buffalo_34g", root_dir=tmp_path)
    assert target.exists()
    assert (target / "det_34g.onnx").exists()
    assert (target / "w600k_r50.onnx").exists()

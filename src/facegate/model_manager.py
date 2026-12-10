import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Optional

import requests
from tqdm import tqdm

URL_SCRFD_34G = "https://huggingface.co/immich-app/scrfd_34g_gnkps/resolve/main/detection/model.onnx"
URL_ANTELOPEV2 = "https://github.com/deepinsight/insightface/releases/download/model-zoo/antelopev2.zip"
URL_BUFFALO_L = "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip"

OPENCV_YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
OPENCV_SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"

OPENCV_YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
OPENCV_SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


def get_models_root() -> Path:
    """Return the InsightFace root directory, honoring FACE_GATE_MODELS_ROOT."""
    env_root = os.environ.get("FACE_GATE_MODELS_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path.home() / ".insightface"


def get_default_models_dir() -> Path:
    """Return the InsightFace models directory (root/models)."""
    return get_models_root() / "models"


def get_opencv_models_dir(root_dir: Optional[Path] = None) -> Path:
    """Return the directory holding the optional YuNet/SFace fallback models.

    An explicit ``root_dir`` keeps the models inside that root (used by tests
    and callers installing into a custom location). Otherwise
    ``FACE_GATE_OPENCV_MODELS`` wins, a legacy ``./models`` directory with
    either model is still honored, and the default is next to the InsightFace
    cache instead of the current working directory.
    """
    if root_dir is not None:
        return Path(root_dir) / "opencv"
    env_dir = os.environ.get("FACE_GATE_OPENCV_MODELS")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    legacy = Path("models")
    if (legacy / OPENCV_YUNET_FILENAME).exists() or (legacy / OPENCV_SFACE_FILENAME).exists():
        return legacy.resolve()
    return get_models_root() / "opencv"


def download_file_with_progress(url: str, dest_path: Path, label: str = "") -> None:
    """Download a remote URL to dest_path displaying an animated tqdm progress bar."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        display_name = label or dest_path.name
        with open(temp_path, "wb") as f, tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=display_name,
            leave=True,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

        temp_path.replace(dest_path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)


def ensure_opencv_models(
    root_dir: Optional[Path] = None, force: bool = False
) -> tuple[Path, Path]:
    """Download the optional YuNet/SFace fallback models if missing.

    Returns ``(detector_path, recognizer_path)``. This is the one downloader
    used by both ``FaceEngine(backend="opencv")`` and ``facegate models
    install opencv``.
    """
    opencv_dir = get_opencv_models_dir(root_dir)
    opencv_dir.mkdir(parents=True, exist_ok=True)
    det_path = opencv_dir / OPENCV_YUNET_FILENAME
    rec_path = opencv_dir / OPENCV_SFACE_FILENAME
    if force or not det_path.exists():
        download_file_with_progress(OPENCV_YUNET_URL, det_path, label="YuNet Detector")
    if force or not rec_path.exists():
        download_file_with_progress(OPENCV_SFACE_URL, rec_path, label="SFace Recognizer")
    return det_path, rec_path


def get_model_catalog(root_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """Return catalog of known model packs and their local installation status."""
    base_dir = root_dir if root_dir is not None else get_default_models_dir()
    opencv_dir = get_opencv_models_dir(root_dir)

    known_packs: list[dict[str, Any]] = [
        {
            "name": "antelopev2_34g",
            "backend": "insightface",
            "tier": "Ultimate Flagship Hybrid (Default)",
            "detector": "SCRFD-34G (34.1 GFLOPs)",
            "recognizer": "ResNet-100 ArcFace (512-d)",
            "path": base_dir / "antelopev2_34g",
            "installed": (base_dir / "antelopev2_34g" / "det_34g.onnx").exists()
            and (base_dir / "antelopev2_34g" / "glintr100.onnx").exists(),
        },
        {
            "name": "buffalo_34g",
            "backend": "insightface",
            "tier": "Flagship Detection",
            "detector": "SCRFD-34G (34.1 GFLOPs)",
            "recognizer": "ResNet-50 ArcFace (512-d)",
            "path": base_dir / "buffalo_34g",
            "installed": (base_dir / "buffalo_34g" / "det_34g.onnx").exists(),
        },
        {
            "name": "antelopev2",
            "backend": "insightface",
            "tier": "Flagship Recognition",
            "detector": "SCRFD-10G (9.98 GFLOPs)",
            "recognizer": "ResNet-100 ArcFace (512-d)",
            "path": base_dir / "antelopev2",
            "installed": (base_dir / "antelopev2" / "glintr100.onnx").exists(),
        },
        {
            "name": "buffalo_l",
            "backend": "insightface",
            "tier": "Standard High-Accuracy Base",
            "detector": "SCRFD-10G (9.98 GFLOPs)",
            "recognizer": "ResNet-50 ArcFace (512-d)",
            "path": base_dir / "buffalo_l",
            "installed": (base_dir / "buffalo_l" / "w600k_r50.onnx").exists(),
        },
        {
            "name": "opencv",
            "backend": "opencv",
            "tier": "Lightweight Edge",
            "detector": "YuNet (2.5 GFLOPs)",
            "recognizer": "SFace (128-d)",
            "path": opencv_dir,
            "installed": (opencv_dir / OPENCV_YUNET_FILENAME).exists()
            and (opencv_dir / OPENCV_SFACE_FILENAME).exists(),
        },
    ]

    known_names = {p["name"] for p in known_packs}
    if base_dir.is_dir():
        for item in sorted(base_dir.iterdir()):
            if item.is_dir() and item.name not in known_names:
                onnx_files = list(item.glob("*.onnx"))
                if onnx_files:
                    known_packs.append({
                        "name": item.name,
                        "backend": "insightface",
                        "tier": "Custom Pack",
                        "detector": "Auto-routed ONNX",
                        "recognizer": "Auto-routed ONNX",
                        "path": item,
                        "installed": True,
                    })

    return known_packs


def _flatten_single_pack_dir(target_dir: Path) -> None:
    """Flatten a model zip that extracts into one nested top-level folder."""
    entries = list(target_dir.iterdir())
    dirs = [p for p in entries if p.is_dir()]
    files = [p for p in entries if p.is_file()]
    if len(dirs) != 1 or files:
        return
    nested = dirs[0]
    for item in list(nested.iterdir()):
        item.rename(target_dir / item.name)
    nested.rmdir()


def _ensure_zip_pack(url: str, pack_name: str, root_dir: Path) -> Path:
    """Download and unpack a zip model package if not already present."""
    target_dir = root_dir / pack_name
    zip_dest = root_dir / f"{pack_name}.zip"

    target_dir.mkdir(parents=True, exist_ok=True)
    download_file_with_progress(url, zip_dest, label=f"{pack_name}.zip")

    with zipfile.ZipFile(zip_dest) as zf:
        zf.extractall(target_dir)

    zip_dest.unlink(missing_ok=True)
    _flatten_single_pack_dir(target_dir)
    return target_dir


def _ensure_scrfd_34g(root_dir: Path) -> Path:
    """Download standalone SCRFD-34G detector if missing."""
    scrfd_path = root_dir / "scrfd_34g_kps.onnx"
    if not scrfd_path.exists():
        download_file_with_progress(URL_SCRFD_34G, scrfd_path, label="scrfd_34g_kps.onnx")
    return scrfd_path


def install_model(name: str, root_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Download and install a model pack by name."""
    base_dir = root_dir if root_dir is not None else get_default_models_dir()
    norm_name = name.lower().strip()

    valid_targets = {"all", "antelopev2_34g", "buffalo_34g", "antelopev2", "buffalo_l", "opencv"}
    if norm_name not in valid_targets:
        raise ValueError(
            f"Unknown model '{name}'. Supported models: {', '.join(sorted(valid_targets))}"
        )

    base_dir.mkdir(parents=True, exist_ok=True)

    if norm_name == "opencv":
        det_path, _ = ensure_opencv_models(root_dir, force=force)
        return det_path.parent

    if norm_name == "buffalo_l":
        return _ensure_zip_pack(URL_BUFFALO_L, "buffalo_l", base_dir)

    if norm_name == "antelopev2":
        return _ensure_zip_pack(URL_ANTELOPEV2, "antelopev2", base_dir)

    if norm_name == "buffalo_34g":
        # Requires buffalo_l auxiliary files and SCRFD-34G
        buffalo_l_dir = base_dir / "buffalo_l"
        if not (buffalo_l_dir / "w600k_r50.onnx").exists():
            _ensure_zip_pack(URL_BUFFALO_L, "buffalo_l", base_dir)

        scrfd_path = _ensure_scrfd_34g(base_dir)

        target_dir = base_dir / "buffalo_34g"
        target_dir.mkdir(parents=True, exist_ok=True)

        for fname in ["w600k_r50.onnx", "2d106det.onnx", "1k3d68.onnx", "genderage.onnx"]:
            src = buffalo_l_dir / fname
            if src.exists():
                shutil.copy2(src, target_dir / fname)

        shutil.copy2(scrfd_path, target_dir / "det_34g.onnx")
        (target_dir / "det_10g.onnx").unlink(missing_ok=True)
        return target_dir

    if norm_name in ("antelopev2_34g", "all"):
        # Install antelopev2 and SCRFD-34G, then combine
        antelope_dir = base_dir / "antelopev2"
        if not (antelope_dir / "glintr100.onnx").exists():
            _ensure_zip_pack(URL_ANTELOPEV2, "antelopev2", base_dir)

        scrfd_path = _ensure_scrfd_34g(base_dir)

        target_dir = base_dir / "antelopev2_34g"
        target_dir.mkdir(parents=True, exist_ok=True)

        for fname in ["glintr100.onnx", "2d106det.onnx", "1k3d68.onnx", "genderage.onnx"]:
            src = antelope_dir / fname
            if src.exists():
                shutil.copy2(src, target_dir / fname)

        shutil.copy2(scrfd_path, target_dir / "det_34g.onnx")
        (target_dir / "scrfd_10g_bnkps.onnx").unlink(missing_ok=True)

        if norm_name == "all":
            # Also install buffalo_34g and buffalo_l
            install_model("buffalo_34g", root_dir=base_dir, force=force)
            install_model("buffalo_l", root_dir=base_dir, force=force)
            install_model("opencv", force=force)

        return target_dir

    raise ValueError(f"Unhandled model name: {name}")


def delete_model(name: str, root_dir: Optional[Path] = None) -> bool:
    """Delete an installed model pack or model files safely.

    Returns:
        True if the model was found and deleted, False if not found.
    Raises:
        ValueError: If name attempts path traversal.
    """
    clean_name = name.strip()
    if "/" in clean_name or "\\" in clean_name or ".." in clean_name:
        raise ValueError(f"Invalid model name '{name}' - path traversal characters are forbidden.")

    norm_name = clean_name.lower()
    base_dir = (root_dir if root_dir is not None else get_default_models_dir()).resolve()

    if norm_name == "opencv":
        opencv_dir = get_opencv_models_dir(root_dir)
        files = [
            opencv_dir / OPENCV_YUNET_FILENAME,
            opencv_dir / OPENCV_SFACE_FILENAME,
        ]
        deleted_any = False
        for f in files:
            if f.exists():
                f.unlink()
                deleted_any = True
        return deleted_any

    target_dir = (base_dir / clean_name).resolve()
    # Safety guard: guarantee target is inside base_dir
    try:
        target_dir.relative_to(base_dir)
    except ValueError:
        raise ValueError(f"Path security violation: {target_dir} is outside {base_dir}")

    if target_dir.is_dir():
        shutil.rmtree(target_dir)
        return True

    return False

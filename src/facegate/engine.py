import os
import urllib.request
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

# Suppress harmless upstream deprecation warnings from skimage in insightface
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

from insightface.app import FaceAnalysis
from insightface.utils import face_align

from facegate.cuda_utils import get_active_device_name, resolve_execution_providers
from facegate.database import IdentityRecord
from facegate.model_manager import (
    OPENCV_SFACE_URL,
    OPENCV_YUNET_URL,
    get_default_models_dir,
    get_models_root,
    get_model_catalog,
)


@dataclass
class DetectedFace:
    """Detected face metadata including bounding box, 5-point landmarks, and confidence."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    landmarks: np.ndarray  # (5, 2) facial keypoints: right eye, left eye, nose, right mouth, left mouth
    score: float
    raw: Any  # Raw detector output / Face object

    @classmethod
    def from_raw(cls, raw: np.ndarray) -> "DetectedFace":
        """Construct from raw 15-dim array [x, y, w, h, x_re, y_re, ..., score]."""
        arr = np.asarray(raw, dtype=np.float32).ravel()
        x, y, w, h = int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])
        landmarks = arr[4:14].reshape((5, 2))
        score = float(arr[14])
        return cls(bbox=(x, y, w, h), landmarks=landmarks, score=score, raw=arr)


@dataclass
class MultiCropFeatures:
    """Multi-region face scanning features and individual sub-crop embeddings."""

    fused: np.ndarray  # 512-d L2-normalized composite embedding
    crops: list[np.ndarray]  # The extracted sub-region images (112, 112, 3)
    regional_embeddings: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class MatchResult:
    """Match result returned by identification search."""

    identity: IdentityRecord
    score: float
    distance: float


DEFAULT_MODEL_NAME = "antelopev2_34g"


def resolve_model_name(requested_name: str = DEFAULT_MODEL_NAME, root_dir: Optional[Path] = None) -> str:
    """Resolve model pack name, falling back gracefully if hybrid pack is missing."""
    base_dir = root_dir if root_dir is not None else get_default_models_dir()
    if requested_name != "antelopev2_34g":
        return requested_name

    # InsightFace's FaceAnalysis(root=...) appends "models", so packs may live
    # either directly under the root or under root/models.
    roots = [base_dir]
    nested = base_dir / "models"
    if nested.is_dir():
        roots.append(nested)

    def pack_dir(name: str) -> Optional[Path]:
        for root in roots:
            candidate = root / name
            if candidate.is_dir():
                return candidate
        return None

    target_dir = pack_dir(requested_name)
    if target_dir and (target_dir / "det_34g.onnx").exists() and (target_dir / "glintr100.onnx").exists():
        return "antelopev2_34g"

    # Auto-assemble if components are available
    antelope = pack_dir("antelopev2")
    scrfd = next((root / "scrfd_34g_kps.onnx" for root in roots if (root / "scrfd_34g_kps.onnx").is_file()), None)
    if antelope is not None and scrfd is not None:
        try:
            target_dir = antelope.parent / requested_name
            target_dir.mkdir(parents=True, exist_ok=True)
            import shutil

            for fname in ["glintr100.onnx", "2d106det.onnx", "1k3d68.onnx", "genderage.onnx"]:
                src = antelope / fname
                dest = target_dir / fname
                if src.exists() and not dest.exists():
                    shutil.copy2(src, dest)
            if not (target_dir / "det_34g.onnx").exists():
                shutil.copy2(scrfd, target_dir / "det_34g.onnx")
            return "antelopev2_34g"
        except Exception:
            pass

    # Installed fallbacks
    buffalo = pack_dir("buffalo_34g")
    if buffalo and (buffalo / "det_34g.onnx").exists():
        return "buffalo_34g"
    if antelope is not None and (antelope / "glintr100.onnx").exists():
        return "antelopev2"
    return "buffalo_l"


class FaceEngine:
    """High-accuracy, multi-region facial recognition engine.

    Backends supported:
    - "insightface" (default): Flagship hybrid pack (antelopev2_34g, 512-d) combining SCRFD 34G
      detector (34.1 GFLOPs) and ResNet-100 ArcFace recognizer (Glint360K).
    - "opencv": Lightweight YuNet (detector) + SFace (128-d recognizer).
    """

    DEFAULT_COSINE_THRESHOLD: float = 0.45
    DEFAULT_MODEL_NAME: str = "antelopev2_34g"

    # Multi-crop ensemble weights: [full, flip, upper, core, lower]
    REGION_WEIGHTS = np.array([0.35, 0.25, 0.15, 0.15, 0.10], dtype=np.float32).reshape(5, 1)

    def __init__(
        self,
        backend: str = "insightface",
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        min_confidence: float = 0.80,
        det_size: tuple[int, int] = (640, 640),
        providers: Optional[Sequence[str]] = None,
        opencv_detector_path: Optional[str | Path] = None,
        opencv_recognizer_path: Optional[str | Path] = None,
    ) -> None:
        self.backend = backend.lower()
        self.device = device.lower().strip()
        self.min_confidence = min_confidence
        self.det_size = det_size

        if self.backend == "insightface":
            self.model_name = resolve_model_name(model_name)
            if providers is not None:
                self.providers = list(providers)
            else:
                self.providers = resolve_execution_providers(self.device)

            self.app = FaceAnalysis(
                name=self.model_name,
                root=str(get_models_root()),
                providers=self.providers,
                allowed_modules=["detection", "recognition"],
            )
            self.app.prepare(ctx_id=0, det_size=self.det_size)
            self.detector = self.app.models["detection"]
            self.recognizer = self.app.models["recognition"]
            self.embedding_dim = 512
            self.default_threshold = 0.48 if "antelope" in self.model_name else 0.45

        elif self.backend == "opencv":
            self.model_name = "opencv-yunet-sface"
            det_p = (
                Path(opencv_detector_path)
                if opencv_detector_path
                else Path("models/face_detection_yunet_2023mar.onnx")
            )
            rec_p = (
                Path(opencv_recognizer_path)
                if opencv_recognizer_path
                else Path("models/face_recognition_sface_2021dec.onnx")
            )
            self._ensure_opencv_models(det_p, rec_p)
            self.detector = cv2.FaceDetectorYN.create(
                str(det_p),
                "",
                (320, 320),
                score_threshold=self.min_confidence,
            )
            self.recognizer = cv2.FaceRecognizerSF.create(str(rec_p), "")
            self._current_input_size = (320, 320)
            self.embedding_dim = 128
            self.default_threshold = 0.363
        else:
            raise ValueError(f"Unsupported backend '{backend}'. Choose 'insightface' or 'opencv'.")

    def _ensure_opencv_models(self, det_p: Path, rec_p: Path) -> None:
        det_p.parent.mkdir(parents=True, exist_ok=True)
        if not det_p.exists():
            urllib.request.urlretrieve(OPENCV_YUNET_URL, det_p)
        if not rec_p.exists():
            urllib.request.urlretrieve(OPENCV_SFACE_URL, rec_p)

    @property
    def active_device(self) -> str:
        """Human-readable description of current execution hardware."""
        if self.backend == "insightface":
            rec = getattr(self, "recognizer", None)
            if rec and hasattr(rec, "session"):
                return get_active_device_name(rec.session.get_providers())
            return get_active_device_name(self.providers)
        return "CPU (OpenCV DNN)"

    def detect_faces(self, frame: np.ndarray) -> list[DetectedFace]:
        """Detect faces in a BGR frame with confidence filtering."""
        if self.backend == "insightface":
            raw_faces = self.app.get(frame)
            if not raw_faces:
                return []

            detected: list[DetectedFace] = []
            for face in raw_faces:
                score = float(face.det_score) if hasattr(face, "det_score") else 1.0
                if score < self.min_confidence:
                    continue

                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                w = max(0, x2 - x1)
                h = max(0, y2 - y1)
                kps = face.kps if hasattr(face, "kps") else np.zeros((5, 2), dtype=np.float32)

                detected.append(
                    DetectedFace(
                        bbox=(x1, y1, w, h),
                        landmarks=kps,
                        score=score,
                        raw=face,
                    )
                )
            return detected

        else:  # opencv
            h, w = frame.shape[:2]
            if (w, h) != self._current_input_size:
                self.detector.setInputSize((w, h))
                self._current_input_size = (w, h)

            _, faces = self.detector.detect(frame)
            if faces is None or len(faces) == 0:
                return []

            return [DetectedFace.from_raw(face) for face in faces]

    def align_face(self, frame: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Align face using 5 landmark keypoints to canonical 112x112 geometry."""
        landmarks = np.asarray(face.landmarks, dtype=np.float32)
        aligned = face_align.norm_crop(frame, landmark=landmarks, image_size=112)
        return aligned

    @staticmethod
    def extract_multi_crops(aligned_face: np.ndarray) -> list[np.ndarray]:
        """Generate multi-crop / multi-region representations from canonical 112x112 face.

        Regions extracted:
        1. Full canonical face (112x112)
        2. Horizontal mirror flip (112x112) - reduces side-asymmetry noise
        3. Upper / Periocular region (eyes, brows, nasal bridge) - most stable biometric cues
        4. Core / Central region - tight crop removing hair/ear/background boundary noise
        5. Lower region (nose tip, mouth, jawline) - discriminative secondary structure
        """
        h, w = aligned_face.shape[:2]

        c_full = aligned_face
        c_flip = cv2.flip(aligned_face, 1)

        y1_up, y2_up = int(h * 0.15), int(h * 0.70)
        x1_up, x2_up = int(w * 0.10), int(w * 0.90)
        c_upper = cv2.resize(
            aligned_face[y1_up:y2_up, x1_up:x2_up],
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

        y1_core, y2_core = int(h * 0.22), int(h * 0.92)
        x1_core, x2_core = int(w * 0.15), int(w * 0.85)
        c_core = cv2.resize(
            aligned_face[y1_core:y2_core, x1_core:x2_core],
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

        y1_low, y2_low = int(h * 0.48), h
        x1_low, x2_low = int(w * 0.15), int(w * 0.85)
        c_lower = cv2.resize(
            aligned_face[y1_low:y2_low, x1_low:x2_low],
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

        return [c_full, c_flip, c_upper, c_core, c_lower]

    def extract_multi_crop_features(
        self,
        frame: np.ndarray,
        face: DetectedFace,
    ) -> MultiCropFeatures:
        """Extract multi-region crops and compute batched ArcFace features."""
        aligned = self.align_face(frame, face)
        crops = self.extract_multi_crops(aligned)

        # Batched forward pass in ONNX runtime
        if not hasattr(self.recognizer, "get_feat"):
            raise RuntimeError("Multi-crop feature extraction requires the 'insightface' backend.")
        raw_feats = self.recognizer.get_feat(crops)  # (5, 512)

        # Row-wise L2 normalization
        row_norms = np.linalg.norm(raw_feats, axis=1, keepdims=True)
        row_norms[row_norms < 1e-12] = 1.0
        norm_feats = raw_feats / row_norms

        # Weighted multi-region fusion
        fused = np.sum(norm_feats * self.REGION_WEIGHTS, axis=0)
        fused_norm = np.linalg.norm(fused)
        if fused_norm > 1e-12:
            fused = fused / fused_norm

        regional_dict = {
            "full": norm_feats[0],
            "flip": norm_feats[1],
            "upper": norm_feats[2],
            "core": norm_feats[3],
            "lower": norm_feats[4],
        }

        return MultiCropFeatures(
            fused=fused.astype(np.float32),
            crops=crops,
            regional_embeddings=regional_dict,
        )

    def extract_embedding(self, frame: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Extract L2-normalized facial embedding."""
        if self.backend == "insightface":
            return self.extract_multi_crop_features(frame, face).fused
        else:  # opencv SFace fallback
            raw_face = face.raw if isinstance(face.raw, np.ndarray) else np.asarray(face.raw)
            aligned_face = self.recognizer.alignCrop(frame, raw_face)
            feature = self.recognizer.feature(aligned_face)
            emb = feature.reshape(-1).astype(np.float32)
            norm = np.linalg.norm(emb)
            if norm > 1e-12:
                emb = emb / norm
            return emb

    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two feature vectors."""
        v1 = emb1.reshape(-1)
        v2 = emb2.reshape(-1)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-12 or norm2 < 1e-12:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    def match(
        self,
        query_embedding: np.ndarray,
        candidates: list[IdentityRecord],
        threshold: float = DEFAULT_COSINE_THRESHOLD,
    ) -> Optional[MatchResult]:
        """Find best candidate match using vectorized cosine similarity."""
        if not candidates:
            return None

        q = query_embedding.reshape(-1).astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-12:
            q = q / q_norm

        compat_candidates = [c for c in candidates if c.embedding.size == q.size]
        if not compat_candidates:
            return None

        matrix = np.vstack([c.embedding.reshape(-1).astype(np.float32) for c in compat_candidates])
        row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        row_norms[row_norms < 1e-12] = 1.0
        normalized_matrix = matrix / row_norms

        scores = normalized_matrix @ q
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= threshold:
            best_identity = compat_candidates[best_idx]
            return MatchResult(
                identity=best_identity,
                score=best_score,
                distance=max(0.0, 1.0 - best_score),
            )
        return None
